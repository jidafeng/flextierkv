"""Distributed GPU worker daemon serving local TieredKVCachePool + 10 Gbps peer KV fetches."""

from __future__ import annotations

import argparse
import gc
import socket
import threading
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from src.cache_pool import TieredKVCachePool
from src.kv_codecs import StoredKVCache, convert_stored_cache, encode_cache, materialize_cache
from src.kv_net import (
    configure_tcp_socket,
    deserialize_stored_cache,
    recv_message,
    rpc_call,
    send_message,
    serialize_stored_cache,
)
from src.llm_runner import LLMRunner, prepare_inputs, read_config
from src.policy import make_pool_policy
from src.profile_quality import rouge_l_recall
from src.workload import load_loogle_documents, read_json, select_manifest_documents


class DistributedWorker:
    """Hosts one GPU replica with a live TieredKVCachePool and 10 Gbps peer KV transfer support.

    Uses separate `pool_lock` (for dictionary lookups) and `gpu_lock` (for CUDA execution)
    so peer KV fetches occur outside `gpu_lock`, preventing distributed deadlocks when two
    workers simultaneously request caches from each other.
    """

    def __init__(
        self,
        *,
        config_path: str,
        manifest_path: Path,
        hardware_profile_path: Path,
        quality_profile_path: Path,
        device: str = "cuda:0",
        max_docs: int = 24,
        skip_gpu_check: bool = False,
    ):
        from rouge import Rouge

        self.config = read_config(config_path)
        self.manifest = read_json(manifest_path)
        self.hardware = read_json(hardware_profile_path)
        self.quality = read_json(quality_profile_path)
        self.documents = load_loogle_documents(self.config["dataset"])
        self.runner = LLMRunner.from_config(self.config, device, check_gpu_name=not skip_gpu_check)
        self.rouge = Rouge()

        rows = select_manifest_documents(self.manifest, split="held_out", bin_ends=[16384, 32768], min_questions=4)
        self.pretokenized = {}
        for row in rows[:max_docs]:
            doc_id = row["id"]
            doc = self.documents[doc_id]
            q_objs = [doc["questions"][q["id"]] for q in row["questions"]]
            prefixes = {q["answer_prefix"] for q in q_objs}
            prefix = next(iter(prefixes)) if len(prefixes) == 1 else ""
            prepared = prepare_inputs(
                self.runner.tokenizer,
                doc["context"],
                [q["question"] for q in q_objs],
                prefix,
                chat_template_kwargs=self.config["model"].get("chat_template_kwargs"),
            )
            self.pretokenized[doc_id] = {
                "context_ids": prepared["context_ids"],
                "questions_by_id": {
                    q_obj["id"]: q_ids for q_obj, q_ids in zip(q_objs, prepared["questions_ids"], strict=True)
                },
            }

        self.gpu_lock = threading.Lock()
        self.pool_lock = threading.Lock()
        self.pool: TieredKVCachePool | None = None
        self.choose_tier = None
        self.bench_caches: dict[tuple[int, str], StoredKVCache] = {}

    def _reset_pool(self, policy_name: str, vram_budget_mib: int, ram_budget_mib: int) -> dict:
        with self.gpu_lock, self.pool_lock:
            if self.pool is not None:
                self.pool.clear()
            self.bench_caches.clear()
            gc.collect()
            if self.runner.device.type == "cuda":
                torch.cuda.empty_cache()

            self.choose_tier, pool_kwargs = make_pool_policy(
                policy_name,
                hardware=self.hardware,
                quality=self.quality,
                max_quality_loss=float(self.config["policy"]["max_quality_loss"]),
                tie_tolerance=float(self.config["policy"]["relative_latency_tie_tolerance"]),
                vram_total_budget_bytes=int(vram_budget_mib) * 1024**2,
                ram_total_budget_bytes=int(ram_budget_mib) * 1024**2,
            )
            self.pool = TieredKVCachePool(
                device=self.runner.device,
                int4_group_size=int(self.config["tiers"]["int4_group_size"]),
                use_pinned=bool(self.config["tiers"]["use_pinned_memory"]),
                use_pipeline=bool(self.config["tiers"]["use_cuda_stream_pipeline"]),
                **pool_kwargs,
            )
            return {"status": "ok"}

    def _get_kv_bytes(self, doc_id: str, transfer_precision: str = "int8"):
        """Return serialized KV bytes for `doc_id` if present in this worker's pool."""
        with self.pool_lock:
            if self.pool is None or doc_id not in self.pool.entries:
                return {"status": "miss"}, []
            stored = self.pool.entries[doc_id].stored

        if stored.precision == transfer_precision and stored.location == "cpu":
            meta, buffers = serialize_stored_cache(stored)
            return {"status": "ok", "kv_meta": meta, "payload_sizes": meta["payload_sizes"]}, buffers

        if stored.precision == transfer_precision:
            # VRAM-resident with matching precision: serialize copies each tensor to CPU without altering GPU pool.
            meta, buffers = serialize_stored_cache(stored)
            return {"status": "ok", "kv_meta": meta, "payload_sizes": meta["payload_sizes"]}, buffers

        # Precision conversion needed -> briefly acquire gpu_lock.
        target_tier = {"int8": "cpu_int8", "fp16": "cpu_fp16", "int4": "vram_int4"}[transfer_precision]
        with self.gpu_lock:
            to_send = convert_stored_cache(
                stored,
                target_tier,
                device=self.runner.device,
                use_pinned=False,
                use_pipeline=bool(self.config["tiers"]["use_cuda_stream_pipeline"]),
            )
            meta, buffers = serialize_stored_cache(to_send)
            return {"status": "ok", "kv_meta": meta, "payload_sizes": meta["payload_sizes"]}, buffers

    def _bench_prepare_and_send(self, context_tokens: int, precision: str):
        """Prepare a synthetic KV cache at `context_tokens` and stream serialized bytes back."""
        key = (context_tokens, precision)
        with self.gpu_lock:
            if key not in self.bench_caches:
                self.bench_caches.clear()
                gc.collect()
                if self.runner.device.type == "cuda":
                    torch.cuda.empty_cache()
                vocab = min(getattr(self.runner.tokenizer, "vocab_size", 32000), 30000)
                gen = torch.Generator().manual_seed(42 + context_tokens)
                ctx_ids = torch.randint(100, vocab, (1, context_tokens), dtype=torch.long, generator=gen)
                live_cache, _ = self.runner.prefill(ctx_ids)
                tier = {"fp16": "cpu_fp16", "int8": "cpu_int8", "int4": "vram_int4"}[precision]
                stored = encode_cache(
                    live_cache,
                    tier,
                    int4_group_size=int(self.config["tiers"]["int4_group_size"]),
                    use_pinned=False,
                    use_pipeline=False,
                )
                del live_cache
                if self.runner.device.type == "cuda":
                    torch.cuda.empty_cache()
                self.bench_caches[key] = stored
            stored = self.bench_caches[key]
        meta, buffers = serialize_stored_cache(stored)
        return {"status": "ok", "kv_meta": meta, "payload_sizes": meta["payload_sizes"]}, buffers

    def _serve_request(self, req: dict) -> dict:
        doc_id = req["doc_id"]
        q_id = req["question_id"]
        expected_reuse = float(req["expected_doc_requests"])
        peer = req.get("peer")  # optional [host, port] for 10 Gbps peer KV fetch on miss
        transfer_precision = req.get("peer_precision", "int8")
        max_new_tokens = int(self.config["model"]["max_new_tokens"])

        tok_doc = self.pretokenized[doc_id]
        ctx_ids = tok_doc["context_ids"]
        q_ids = tok_doc["questions_by_id"][q_id]
        ctx_len = int(ctx_ids.shape[1])

        with self.pool_lock:
            local_hit = self.pool is not None and doc_id in self.pool.entries

        # Issue peer RPC *outside* gpu_lock to eliminate cross-worker deadlock.
        remote_stored = None
        remote_fetch_ms = 0.0
        remote_bytes = 0
        if not local_hit and peer is not None:
            t_net = perf_counter()
            resp_hdr, payloads = rpc_call(
                peer[0],
                int(peer[1]),
                {"cmd": "GET_KV", "doc_id": doc_id, "precision": transfer_precision},
            )
            if resp_hdr.get("status") == "ok":
                remote_bytes = sum(len(p) for p in payloads)
                cpu_tier = {"int8": "cpu_int8", "fp16": "cpu_fp16", "int4": "vram_int4"}[transfer_precision]
                remote_stored = deserialize_stored_cache(
                    resp_hdr["kv_meta"],
                    payloads,
                    target_tier=cpu_tier,
                    use_pinned=bool(self.config["tiers"]["use_pinned_memory"]),
                )
                remote_fetch_ms = (perf_counter() - t_net) * 1000.0

        with self.gpu_lock:
            assert self.pool is not None and self.choose_tier is not None
            with self.pool_lock:
                in_pool_now = doc_id in self.pool.entries

            if in_pool_now:
                with self.pool_lock:
                    ev = self.pool.serve_request(
                        runner=self.runner,
                        doc_id=doc_id,
                        context_ids=ctx_ids,
                        question_ids=q_ids,
                        max_new_tokens=max_new_tokens,
                        expected_reuse=expected_reuse,
                        choose_tier=self.choose_tier,
                    )
                ev_dict = asdict(ev)
                ev_dict["remote_fetch_ms"] = 0.0
                ev_dict["remote_hit"] = False
                ev_dict["remote_bytes"] = 0
            elif remote_stored is not None:
                with self.pool_lock:
                    self.pool.step += 1
                    step_id = self.pool.step
                    vram_free = self.pool.vram_free_bytes
                    ram_free = self.pool.ram_free_bytes
                if self.runner.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(self.runner.device)
                self.runner.sync()
                t_mat = perf_counter()
                live_cache = materialize_cache(
                    remote_stored,
                    device=self.runner.device,
                    use_pipeline=bool(self.config["tiers"]["use_cuda_stream_pipeline"]),
                )
                reload_ms = self.runner.elapsed_ms(t_mat)

                primary_tier, fallback_cpu = self.choose_tier(ctx_len, expected_reuse, vram_free, ram_free)
                with self.pool_lock:
                    admitted_tier, encode_ms, demotion_ms = self.pool.admit(
                        doc_id, live_cache, primary_tier, expected_reuse, fallback_cpu_tier=fallback_cpu
                    )
                    vram_used = self.pool.vram_used_bytes
                    ram_used = self.pool.ram_used_bytes

                ans = self.runner.generate_answer(
                    q_ids, live_cache, context_length=ctx_len, max_new_tokens=max_new_tokens
                )
                del live_cache, remote_stored
                peak_alloc = (
                    int(torch.cuda.max_memory_allocated(self.runner.device))
                    if self.runner.device.type == "cuda"
                    else 0
                )
                ttft_ms = remote_fetch_ms + reload_ms + encode_ms + demotion_ms + ans.question_first_ms
                total_ms = remote_fetch_ms + reload_ms + encode_ms + demotion_ms + ans.answer_ms
                ev_dict = {
                    "step": step_id,
                    "doc_id": doc_id,
                    "context_tokens": ctx_len,
                    "hit": True,
                    "remote_hit": True,
                    "tier_used": f"peer_{transfer_precision}",
                    "admitted_tier": admitted_tier,
                    "prefill_ms": 0.0,
                    "encode_ms": encode_ms,
                    "reload_ms": reload_ms,
                    "demotion_ms": demotion_ms,
                    "remote_fetch_ms": remote_fetch_ms,
                    "remote_bytes": remote_bytes,
                    "question_first_ms": ans.question_first_ms,
                    "decode_ms": ans.decode_ms,
                    "answer_ms": ans.answer_ms,
                    "ttft_ms": ttft_ms,
                    "total_ms": total_ms,
                    "vram_pool_bytes": vram_used,
                    "ram_pool_bytes": ram_used,
                    "peak_gpu_allocated_bytes": peak_alloc,
                    "output_tokens": ans.output_tokens,
                    "answer": ans.answer,
                }
            else:
                with self.pool_lock:
                    ev = self.pool.serve_request(
                        runner=self.runner,
                        doc_id=doc_id,
                        context_ids=ctx_ids,
                        question_ids=q_ids,
                        max_new_tokens=max_new_tokens,
                        expected_reuse=expected_reuse,
                        choose_tier=self.choose_tier,
                    )
                ev_dict = asdict(ev)
                ev_dict["remote_fetch_ms"] = remote_fetch_ms
                ev_dict["remote_hit"] = False
                ev_dict["remote_bytes"] = 0

        ref = self.documents[doc_id]["questions"][q_id]["answer"]
        ev_dict["rouge_l"] = rouge_l_recall(self.rouge, ref, ev_dict["answer"])
        return {"status": "ok", "event": ev_dict}

    def handle_client(self, conn: socket.socket) -> None:
        configure_tcp_socket(conn)
        try:
            hdr, _ = recv_message(conn)
            cmd = hdr.get("cmd")
            if cmd == "PING":
                gpu_name = (
                    torch.cuda.get_device_name(self.runner.device)
                    if self.runner.device.type == "cuda"
                    else "cpu"
                )
                send_message(conn, {"status": "ok", "host": socket.gethostname(), "gpu": gpu_name})
            elif cmd == "RESET_POOL":
                res = self._reset_pool(hdr["policy"], hdr["vram_budget_mib"], hdr["ram_budget_mib"])
                send_message(conn, res)
            elif cmd == "GET_KV":
                res_hdr, bufs = self._get_kv_bytes(hdr["doc_id"], hdr.get("precision", "int8"))
                send_message(conn, res_hdr, bufs)
            elif cmd == "BENCH_FETCH":
                res_hdr, bufs = self._bench_prepare_and_send(int(hdr["context_tokens"]), hdr["precision"])
                send_message(conn, res_hdr, bufs)
            elif cmd == "SERVE":
                res = self._serve_request(hdr)
                send_message(conn, res)
            elif cmd == "POOL_STATS":
                with self.pool_lock:
                    stats = {
                        "status": "ok",
                        "vram_used_bytes": self.pool.vram_used_bytes if self.pool else 0,
                        "ram_used_bytes": self.pool.ram_used_bytes if self.pool else 0,
                        "evictions": self.pool.total_evictions if self.pool else 0,
                        "demotions": self.pool.total_demotions if self.pool else 0,
                        "docs_cached": list(self.pool.entries.keys()) if self.pool else [],
                    }
                send_message(conn, stats)
            else:
                send_message(conn, {"status": "error", "reason": f"Unknown command: {cmd}"})
        except Exception as err:
            try:
                send_message(conn, {"status": "error", "reason": str(err)})
            except Exception:
                pass
        finally:
            conn.close()

    def serve_forever(self, host: str, port: int) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(32)
        print(f"DistributedWorker ready on {socket.gethostname()} ({host}:{port})", flush=True)
        try:
            while True:
                conn, _addr = srv.accept()
                t = threading.Thread(target=self.handle_client, args=(conn,), daemon=True)
                t.start()
        finally:
            srv.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=29510)
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--manifest", type=Path, default=Path("data_manifests/loogle_shortdep_qa.json"))
    parser.add_argument("--hardware-profile", type=Path, default=Path("profiles/hardware_profile_rtx3070.json"))
    parser.add_argument("--quality-profile", type=Path, default=Path("profiles/quality_profile.json"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-docs", type=int, default=24)
    parser.add_argument("--skip-gpu-check", action="store_true")
    args = parser.parse_args()

    worker = DistributedWorker(
        config_path=args.config,
        manifest_path=args.manifest,
        hardware_profile_path=args.hardware_profile,
        quality_profile_path=args.quality_profile,
        device=args.device,
        max_docs=args.max_docs,
        skip_gpu_check=args.skip_gpu_check,
    )
    worker.serve_forever(args.host, args.port)


if __name__ == "__main__":
    main()
