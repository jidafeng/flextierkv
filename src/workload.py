"""Dataset loading, manifest helpers, and multi-document skewed QA trace generation."""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path


def stable_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read_json(path: str | Path) -> dict:
    with Path(path).open() as stream:
        return json.load(stream)


def write_json(path: str | Path, data: dict | list) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def load_loogle_documents(dataset_config: dict) -> dict[str, dict]:
    """Load LooGLE shortdep_qa grouped by stable SHA-256 document ID."""
    if parquet := os.environ.get("KV_COMPACTION_LOOGLE_PARQUET"):
        from pyarrow.parquet import read_table

        with Path(parquet).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != dataset_config["parquet_sha256"]:
                raise ValueError("Cached parquet SHA-256 does not match pinned LooGLE revision.")
        dataset = read_table(parquet).to_pylist()
    else:
        from datasets import load_dataset

        dataset = load_dataset(
            dataset_config["repository"],
            data_dir=dataset_config["data_dir"],
            split="test",
            revision=dataset_config["revision"],
            token=False,
        )

    documents: dict[str, dict] = {}
    for row in dataset:
        context = row["context"]
        doc_id = stable_id(context)
        doc = documents.setdefault(doc_id, {"context": context, "questions": {}})
        q_id = stable_id(json.dumps([doc_id, row["question"], row["answer_prefix"], row["answer"]]))
        doc["questions"][q_id] = {
            "id": q_id,
            "question": row["question"],
            "answer_prefix": row["answer_prefix"],
            "answer": row["answer"],
        }
    return documents


def select_manifest_documents(
    manifest: dict,
    *,
    split: str,
    docs_per_bin: int = 0,
    bin_ends: list[int] | None = None,
    min_questions: int = 1,
) -> list[dict]:
    """Deterministically select documents from the verified split manifest."""
    groups: dict[tuple[int, int], list[dict]] = {}
    for row in manifest["documents"]:
        if row.get("split") != split:
            continue
        bounds = row.get("context_tokens_bounds")
        if not bounds:
            continue
        if bin_ends and bounds[1] not in bin_ends:
            continue
        if len(row.get("questions", [])) < min_questions:
            continue
        groups.setdefault(tuple(bounds), []).append(row)

    rng = random.Random(manifest["dataset"]["seed"])
    selected: list[dict] = []
    for _, rows in sorted(groups.items()):
        rng.shuffle(rows)
        selected.extend(rows[:docs_per_bin] if docs_per_bin > 0 else rows)
    return selected


@dataclass(frozen=True)
class TraceItem:
    step: int
    doc_id: str
    question_id: str
    context_tokens: int
    actual_doc_requests: int
    expected_doc_requests: float
    popularity_tier: str  # "hot", "warm", or "cold"


def build_skewed_multidoc_trace(
    manifest_rows: list[dict],
    *,
    num_docs: int,
    hot_fraction: float = 0.25,
    warm_fraction: float = 0.40,
    hot_queries: int = 10,
    warm_queries: int = 4,
    cold_queries: int = 1,
    estimate_multiplier: float = 1.0,
    seed: int = 42,
) -> list[TraceItem]:
    """Generate a realistic interleaved hot/warm/cold multi-document QA request trace.

    Each document receives distinct questions from the manifest (cycling only if a doc has fewer
    questions than requested, while tagging distinctness). Requests across documents are randomly
    interleaved to create realistic multi-user concurrency and VRAM cache contention.
    """
    if num_docs < 1:
        raise ValueError("num_docs must be >= 1.")
    if len(manifest_rows) < num_docs:
        raise ValueError(f"Requested {num_docs} docs, but only {len(manifest_rows)} available.")

    rng = random.Random(seed)
    # Prefer documents with enough distinct questions for hot/warm tiers.
    ranked = sorted(manifest_rows, key=lambda r: (-len(r["questions"]), r["id"]))
    chosen_docs = ranked[:num_docs]
    rng.shuffle(chosen_docs)

    n_hot = max(1, int(round(num_docs * hot_fraction)))
    n_warm = max(0, min(num_docs - n_hot, int(round(num_docs * warm_fraction))))

    raw_requests: list[tuple[dict, dict, int, float, str]] = []
    for idx, row in enumerate(chosen_docs):
        if idx < n_hot:
            q_count, pop = hot_queries, "hot"
        elif idx < n_hot + n_warm:
            q_count, pop = warm_queries, "warm"
        else:
            q_count, pop = cold_queries, "cold"

        q_list = list(row["questions"])
        rng.shuffle(q_list)
        q_hat = max(1.0, round(q_count * estimate_multiplier, 2))
        for k in range(q_count):
            q_entry = q_list[k % len(q_list)]
            raw_requests.append((row, q_entry, q_count, q_hat, pop))

    rng.shuffle(raw_requests)
    return [
        TraceItem(
            step=step,
            doc_id=row["id"],
            question_id=q_entry["id"],
            context_tokens=int(row["context_tokens"]),
            actual_doc_requests=q_count,
            expected_doc_requests=q_hat,
            popularity_tier=pop,
        )
        for step, (row, q_entry, q_count, q_hat, pop) in enumerate(raw_requests, start=1)
    ]
