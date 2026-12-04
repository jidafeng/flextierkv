"""FP16 SDPA LLM runner matching KVPress chat-template tokenization and cache reuse."""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


_DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def read_config(path: str | Path) -> dict:
    with Path(path).open() as stream:
        return yaml.safe_load(stream)


def load_tokenizer(config: dict):
    model = config["model"]
    return AutoTokenizer.from_pretrained(model["id"], revision=model.get("revision"), local_files_only=True)


def prepare_inputs(
    tokenizer,
    document: str,
    questions: list[str],
    answer_prefix: str = "",
    chat_template_kwargs: dict | None = None,
) -> dict:
    """Apply the exact chat-template split used by KVPressTextGenerationPipeline.preprocess."""
    if not questions or any(not question.strip() for question in questions):
        raise ValueError("At least one nonempty question is required.")

    if tokenizer.chat_template is None:
        bos_token = getattr(tokenizer, "bos_token", "") or ""
        context_text = bos_token + document
        question_suffix = "\n"
    else:
        separator = "#" * (len(document) + 10)
        templated = tokenizer.apply_chat_template(
            [{"role": "user", "content": document + separator}],
            add_generation_prompt=True,
            tokenize=False,
            **(chat_template_kwargs or {}),
        )
        context_text, question_suffix = templated.split(separator)

    formatted_questions = [q + question_suffix + (answer_prefix or "") for q in questions]
    context_ids = tokenizer.encode(context_text, return_tensors="pt", add_special_tokens=False)
    questions_ids = [tokenizer.encode(q, return_tensors="pt", add_special_tokens=False) for q in formatted_questions]

    longest_prompt = context_ids.shape[1] + max(q.shape[1] for q in questions_ids)
    max_len = min(int(getattr(tokenizer, "model_max_length", int(1e9))), int(1e9))
    if longest_prompt >= max_len:
        raise ValueError(f"Document + question ({longest_prompt}) exceeds model prompt length ({max_len}).")
    return {"context_ids": context_ids, "questions_ids": questions_ids}


@dataclass(frozen=True)
class AnswerTiming:
    answer: str
    question_tokens: int
    output_tokens: int
    question_first_ms: float
    decode_ms: float
    answer_ms: float


class LLMRunner:
    """Runs document prefill and cache-reusing greedy QA with synchronized CUDA timing."""

    def __init__(self, model, tokenizer, device: torch.device | str = "cuda:0"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)

    @classmethod
    def from_config(cls, config: dict, device: str = "cuda:0", *, check_gpu_name: bool = True) -> LLMRunner:
        model_cfg = config["model"]
        dtype_name = model_cfg["dtype"]
        if dtype_name not in _DTYPE_MAP or model_cfg["batch_size"] != 1 or model_cfg["do_sample"]:
            raise ValueError("Experiment runner requires float16/bfloat16, batch size 1, and greedy decoding.")
        target_dtype = _DTYPE_MAP[dtype_name]
        dev = torch.device(device)
        if dev.type == "cuda" and check_gpu_name:
            props = torch.cuda.get_device_properties(dev)
            target = config["hardware"]["target_gpu"]
            if target and props.name != target:
                raise RuntimeError(f"Configured GPU is {target}, but selected device is {props.name}.")
        tokenizer = load_tokenizer(config)
        model = AutoModelForCausalLM.from_pretrained(
            model_cfg["id"],
            revision=model_cfg.get("revision"),
            dtype=target_dtype,
            attn_implementation=model_cfg["attention_backend"],
            local_files_only=True,
        ).to(dev)
        if model.device != dev or model.dtype != target_dtype:
            raise RuntimeError(f"Expected {target_dtype} on {dev}, got {model.dtype} on {model.device}.")
        return cls(model=model.eval(), tokenizer=tokenizer, device=dev)

    def sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def elapsed_ms(self, start: float) -> float:
        self.sync()
        return (perf_counter() - start) * 1000.0

    @torch.inference_mode()
    def prefill(self, context_ids: torch.Tensor) -> tuple[DynamicCache, float]:
        """Prefill document context without lm_head and return (DynamicCache, prefill_ms)."""
        ids = context_ids.to(self.device, non_blocking=False)
        cache = DynamicCache()
        self.sync()
        t0 = perf_counter()
        self.model.model(input_ids=ids, past_key_values=cache)
        prefill_ms = self.elapsed_ms(t0)
        return cache, prefill_ms

    @torch.inference_mode()
    def generate_answer(
        self,
        question_ids: torch.Tensor,
        cache: DynamicCache,
        context_length: int,
        max_new_tokens: int,
        *,
        force_answer_length: bool = False,
    ) -> AnswerTiming:
        """Greedy-decode one question using an already-materialized DynamicCache.

        Note: `cache` is extended in-place during decoding and should be a disposable
        wrapper around immutable StoredKVCache tensors (or a freshly materialized cache).
        """
        q_ids = question_ids.to(self.device, non_blocking=False)
        q_len = int(q_ids.shape[1])
        position_ids = torch.arange(context_length, context_length + q_len, device=self.device).unsqueeze(0)

        eos_ids = self.model.generation_config.eos_token_id
        if eos_ids is None:
            stop_ids: set[int] = set()
        elif isinstance(eos_ids, int):
            stop_ids = {eos_ids}
        else:
            stop_ids = set(eos_ids)

        self.sync()
        t_start = perf_counter()
        outputs = self.model(
            input_ids=q_ids,
            past_key_values=cache,
            position_ids=position_ids,
            logits_to_keep=1,
        )
        first_token = outputs.logits[0, -1].argmax()
        first_ms = self.elapsed_ms(t_start)

        generated = [first_token]
        next_pos = position_ids[:, -1:] + 1
        t_decode = perf_counter()
        for _ in range(max_new_tokens - 1):
            if not force_answer_length and generated[-1].item() in stop_ids:
                break
            outputs = self.model(
                input_ids=generated[-1].view(1, 1),
                past_key_values=cache,
                position_ids=next_pos,
                logits_to_keep=1,
            )
            generated.append(outputs.logits[0, -1].argmax())
            next_pos = next_pos + 1
        decode_ms = self.elapsed_ms(t_decode)
        total_ms = first_ms + decode_ms

        token_tensor = torch.stack(generated)
        answer_text = self.tokenizer.decode(token_tensor, skip_special_tokens=True)
        return AnswerTiming(
            answer=answer_text,
            question_tokens=q_len,
            output_tokens=len(generated),
            question_first_ms=first_ms,
            decode_ms=decode_ms,
            answer_ms=total_ms,
        )

    def environment_fingerprint(self, config: dict) -> dict:
        props = torch.cuda.get_device_properties(self.device) if self.device.type == "cuda" else None
        deps = {}
        for pkg in ("torch", "transformers", "datasets", "rouge", "pyyaml"):
            try:
                deps[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                deps[pkg] = None
        fp = {
            "gpu": props.name if props else "cpu",
            "compute_capability": [props.major, props.minor] if props else None,
            "total_memory_bytes": int(props.total_memory) if props else 0,
            "cuda": torch.version.cuda,
            "python": platform.python_version(),
            "model": config["model"],
            "tiers": config["tiers"],
            "chat_template_sha256": hashlib.sha256((self.tokenizer.chat_template or "").encode()).hexdigest(),
            "dependency_versions": deps,
        }
        if props is not None:
            try:
                driver = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
                )
                fp["driver"] = driver.splitlines()[self.device.index or 0].strip()
            except Exception:
                fp["driver"] = None
        return fp
