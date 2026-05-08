# vllm_ascend/debug/kv_cache_snapshot.py
import os
import torch
from vllm.logger import logger
from vllm_ascend import envs

def _iter_kv_tensors(kv_caches):
    for layer_name, cache in kv_caches.items():
        if isinstance(cache, torch.Tensor):
            yield layer_name, "cache", cache
        else:
            for i, tensor in enumerate(cache):
                yield layer_name, str(i), tensor

def maybe_dump_kv_cache(kv_caches, seq_lens_cpu, tag="target"):
    dump_dir = envs.VLLM_ASCEND_KVCACHE_DEBUG_DIR
    threshold = envs.VLLM_ASCEND_KVCACHE_SAVE_AFTER_LEN
    if not dump_dir or threshold <= 0:
        return

    max_len = int(seq_lens_cpu.max()) if len(seq_lens_cpu) else 0
    if max_len < threshold:
        return

    os.makedirs(dump_dir, exist_ok=True)
    payload = {
        "seq_lens_cpu": list(map(int, seq_lens_cpu)),
        "kv_caches": {
            f"{layer_name}:{part}": tensor.detach().cpu()
            for layer_name, part, tensor in _iter_kv_tensors(kv_caches)
        },
    }
    path = os.path.join(dump_dir, f"kv_cache_{tag}_len{max_len}.pt")
    torch.save(payload, path)
    logger.warning("Dumped KV cache snapshot to %s", path)

def maybe_load_kv_cache(kv_caches):
    dump_dir = envs.VLLM_ASCEND_KVCACHE_DEBUG_DIR
    if not dump_dir or not envs.VLLM_ASCEND_KVCACHE_LOAD:
        return

    path = os.path.join(dump_dir, "kv_cache.pt")
    payload = torch.load(path, map_location="cpu")

    saved = payload["kv_caches"]
    for layer_name, part, tensor in _iter_kv_tensors(kv_caches):
        key = f"{layer_name}:{part}"
        if key not in saved:
            continue
        tensor.copy_(saved[key].to(device=tensor.device, dtype=tensor.dtype))
    logger.warning("Loaded KV cache snapshot from %s", path)





"""
vLLM Ascend KV cache and scheduler state snapshot guide.

This file collects the previous discussion into one Python reference file.
It is intended as a debugging scaffold, not production code.

Goal
----
When a precision issue appears after generated sequence length exceeds a
threshold, save KV cache and scheduler state, then load them later for stable
reproduction.

Important concepts
------------------
KV cache alone is not enough for exact replay. vLLM uses paged KV cache:

* seq_lens: current valid sequence length for each request.
* block_tables: logical block -> physical KV block ids for each request.
* kv_caches: physical KV cache tensors.
* scheduler / kv_cache_manager: owns the request state and block allocation.

For a complete restore, scheduler-side state and worker-side KV cache state
must be restored together. Restoring only one side will make block_tables,
seq_lens, slot_mapping, and physical KV cache contents inconsistent.

Recommended snapshot point
--------------------------
Save after a forward + sample/postprocess step has completed. At this point,
the scheduler's num_computed_tokens and the worker's KV cache are aligned.

Recommended first restrictions
------------------------------
For stable debugging, start with:

* single request or fixed batch;
* same prompt;
* same model, tokenizer, sampling params;
* same TP/PP/DP and same block_size;
* speculative decoding disabled;
* prefix cache / KV transfer / async scheduling disabled if possible;
* eager mode preferred before debugging ACLGraph replay.

Suggested environment variables
-------------------------------
Add these to vllm_ascend/envs.py if you want env-controlled debugging:

    "VLLM_ASCEND_KVCACHE_DEBUG_DIR": lambda: os.getenv(
        "VLLM_ASCEND_KVCACHE_DEBUG_DIR", None),
    "VLLM_ASCEND_KVCACHE_SAVE_AFTER_LEN": lambda: int(os.getenv(
        "VLLM_ASCEND_KVCACHE_SAVE_AFTER_LEN", "0")),
    "VLLM_ASCEND_KVCACHE_LOAD": lambda: bool(int(os.getenv(
        "VLLM_ASCEND_KVCACHE_LOAD", "0"))),

Suggested file layout
---------------------

snapshot_000123/
  scheduler.pkl
  worker_rank0.pt
  worker_rank1.pt
  worker_rank2.pt
  worker_rank3.pt

Restore order
-------------

1. Stop accepting new requests.
2. Load scheduler state in the scheduler process.
3. Load worker state on each rank.
4. Run distributed barrier and device synchronize.
5. Continue from the next schedule + forward.
"""

from __future__ import annotations

import math
import os
import pickle
from typing import Any

import torch


def _rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def _barrier_and_sync() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
    if hasattr(torch, "npu"):
        torch.npu.synchronize()


def _iter_kv_tensors(kv_caches: dict[str, Any]):
    """Yield normalized KV tensors from vLLM-style kv_caches."""
    for layer_name, cache in kv_caches.items():
        if isinstance(cache, torch.Tensor):
            yield layer_name, "cache", cache
        else:
            for part_idx, tensor in enumerate(cache):
                yield layer_name, str(part_idx), tensor


def dump_kv_with_layout(
    path: str,
    kv_caches: dict[str, Any],
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
) -> None:
    """Save KV cache plus current block_tables and seq_lens.

    This is useful when you do not want to restore the whole scheduler, but
    still want to remap saved physical KV blocks into the current allocation.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "block_size": block_size,
        "block_tables": block_tables.detach().cpu(),
        "seq_lens": seq_lens.detach().cpu(),
        "kv_caches": {
            f"{layer_name}:{part}": tensor.detach().cpu()
            for layer_name, part, tensor in _iter_kv_tensors(kv_caches)
        },
    }
    torch.save(payload, path)


def load_kv_remap_to_current(
    path: str,
    kv_caches: dict[str, Any],
    current_block_tables: torch.Tensor,
    current_seq_lens: torch.Tensor,
    block_size: int,
) -> None:
    """Load KV cache by remapping saved physical blocks to current blocks.

    This keeps the current scheduler/block manager state intact:

        saved logical block 0   -> saved physical block 7
        current logical block 0 -> current physical block 13
        copy saved_cache[:, 7] into current_cache[:, 13]
    """
    payload = torch.load(path, map_location="cpu")
    saved_block_size = payload["block_size"]
    saved_block_tables = payload["block_tables"]
    saved_seq_lens = payload["seq_lens"]
    saved_kv_caches = payload["kv_caches"]

    if saved_block_size != block_size:
        raise ValueError(f"block_size mismatch: saved={saved_block_size}, current={block_size}")

    current_seq_lens_cpu = current_seq_lens.detach().cpu()
    if saved_seq_lens.tolist() != current_seq_lens_cpu.tolist():
        raise ValueError(
            "seq_lens mismatch: "
            f"saved={saved_seq_lens.tolist()}, current={current_seq_lens_cpu.tolist()}"
        )

    current_block_tables_cpu = current_block_tables.detach().cpu()

    for layer_name, part, current_cache in _iter_kv_tensors(kv_caches):
        saved_cache = saved_kv_caches[f"{layer_name}:{part}"]

        for req_idx, seq_len in enumerate(saved_seq_lens.tolist()):
            num_blocks = math.ceil(seq_len / block_size)
            saved_blocks = saved_block_tables[req_idx, :num_blocks]
            current_blocks = current_block_tables_cpu[req_idx, :num_blocks]

            for saved_block, current_block in zip(saved_blocks.tolist(), current_blocks.tolist()):
                current_cache[:, current_block].copy_(
                    saved_cache[:, saved_block].to(
                        device=current_cache.device,
                        dtype=current_cache.dtype,
                    )
                )


def dump_scheduler_state(scheduler: Any, path: str) -> None:
    """Save scheduler-side state.

    Suggested insertion point:
    patch vllm.v1.core.scheduler.Scheduler.schedule(), or the active Ascend
    scheduler implementation, and call this after a completed scheduling step
    once the target request length has passed the threshold.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {
        "requests": scheduler.requests,
        "waiting": scheduler.waiting,
        "running": scheduler.running,
        "kv_cache_manager": scheduler.kv_cache_manager,
        "finished_req_ids": getattr(scheduler, "finished_req_ids", None),
        "encoder_cache_manager": getattr(scheduler, "encoder_cache_manager", None),
        "structured_output_manager": getattr(scheduler, "structured_output_manager", None),
    }
    with open(path, "wb") as f:
        pickle.dump(state, f)


def load_scheduler_state(scheduler: Any, path: str) -> None:
    """Restore scheduler-side state."""
    with open(path, "rb") as f:
        state = pickle.load(f)

    scheduler.requests = state["requests"]
    scheduler.waiting = state["waiting"]
    scheduler.running = state["running"]
    scheduler.kv_cache_manager = state["kv_cache_manager"]

    if state["finished_req_ids"] is not None:
        scheduler.finished_req_ids = state["finished_req_ids"]
    if state["encoder_cache_manager"] is not None:
        scheduler.encoder_cache_manager = state["encoder_cache_manager"]
    if state["structured_output_manager"] is not None:
        scheduler.structured_output_manager = state["structured_output_manager"]


def dump_worker_state(runner: Any, snapshot_dir: str) -> str:
    """Save worker/rank-side state from NPUModelRunner.

    Suggested insertion point:
    vllm_ascend/worker/model_runner_v1.py, after sample/postprocess or after
    forward when you know the scheduler and worker are aligned.
    """
    rank = _rank()
    os.makedirs(snapshot_dir, exist_ok=True)
    path = os.path.join(snapshot_dir, f"worker_rank{rank}.pt")

    input_batch = runner.input_batch
    block_tables = [
        block_table.get_cpu_tensor().clone()
        for block_table in input_batch.block_table.block_tables
    ]
    state = {
        "rank": rank,
        "req_ids": list(input_batch.req_ids),
        "req_id_to_index": input_batch.req_id_to_index.copy(),
        "num_computed_tokens_cpu": input_batch.num_computed_tokens_cpu.copy(),
        "block_tables": block_tables,
        "kv_caches": {
            f"{layer_name}:{part}": tensor.detach().cpu()
            for layer_name, part, tensor in _iter_kv_tensors(runner.kv_caches)
        },
    }
    torch.save(state, path)
    return path


def restore_worker_state(runner: Any, snapshot_dir: str) -> None:
    """Restore worker/rank-side state into NPUModelRunner."""
    rank = _rank()
    path = os.path.join(snapshot_dir, f"worker_rank{rank}.pt")
    state = torch.load(path, map_location="cpu")

    input_batch = runner.input_batch
    input_batch.req_ids = state["req_ids"]
    input_batch.req_id_to_index = state["req_id_to_index"]

    num_reqs = len(state["req_ids"])
    num_computed_tokens_cpu = state["num_computed_tokens_cpu"]
    input_batch.num_computed_tokens_cpu[:num_reqs] = num_computed_tokens_cpu[:num_reqs]
    input_batch.num_computed_tokens_cpu_tensor[:num_reqs].copy_(
        torch.from_numpy(num_computed_tokens_cpu[:num_reqs])
    )

    for saved_block_table, current_block_table in zip(
        state["block_tables"],
        input_batch.block_table.block_tables,
    ):
        current_block_table.get_cpu_tensor().copy_(saved_block_table)

    input_batch.block_table.commit_block_table(num_reqs)

    saved_kv_caches = state["kv_caches"]
    for layer_name, part, tensor in _iter_kv_tensors(runner.kv_caches):
        key = f"{layer_name}:{part}"
        tensor.copy_(
            saved_kv_caches[key].to(
                device=tensor.device,
                dtype=tensor.dtype,
            )
        )


def dump_full_snapshot(scheduler: Any, runner: Any, snapshot_dir: str) -> None:
    """Convenience helper when scheduler and worker are in the same process.

    In normal vLLM deployments scheduler and worker may live in different
    processes. In that case call dump_scheduler_state in the scheduler process
    and dump_worker_state in each worker process with the same snapshot_dir.
    """
    dump_scheduler_state(scheduler, os.path.join(snapshot_dir, "scheduler.pkl"))
    dump_worker_state(runner, snapshot_dir)
    _barrier_and_sync()


def restore_full_snapshot(scheduler: Any, runner: Any, snapshot_dir: str) -> None:
    """Convenience helper when scheduler and worker are in the same process."""
    load_scheduler_state(scheduler, os.path.join(snapshot_dir, "scheduler.pkl"))
    restore_worker_state(runner, snapshot_dir)
    _barrier_and_sync()


def should_dump_by_scheduler_running_requests(scheduler: Any, threshold: int) -> bool:
    """Check whether any running request has reached the dump threshold."""
    if threshold <= 0:
        return False
    return any(req.num_computed_tokens >= threshold for req in scheduler.running)


"""
Example usage
-------------

First run, dump after length threshold:

    export VLLM_ASCEND_KVCACHE_DEBUG_DIR=/tmp/kv_debug/snapshot_000123
    export VLLM_ASCEND_KVCACHE_SAVE_AFTER_LEN=2048

Second run, restore:

    export VLLM_ASCEND_KVCACHE_DEBUG_DIR=/tmp/kv_debug/snapshot_000123
    export VLLM_ASCEND_KVCACHE_LOAD=1

Pseudo insertion in scheduler:

    from kv_cache_restore_guide import (
        dump_scheduler_state,
        load_scheduler_state,
        should_dump_by_scheduler_running_requests,
    )

    if load_enabled:
        load_scheduler_state(self, f"{snapshot_dir}/scheduler.pkl")

    scheduler_output = original_schedule(...)

    if should_dump_by_scheduler_running_requests(self, threshold):
        dump_scheduler_state(self, f"{snapshot_dir}/scheduler.pkl")

Pseudo insertion in worker:

    from kv_cache_restore_guide import dump_worker_state, restore_worker_state

    if load_enabled:
        restore_worker_state(self, snapshot_dir)

    # after forward + sample/postprocess at an aligned snapshot point
    if dump_enabled:
        dump_worker_state(self, snapshot_dir)
"""



def maybe_write_snapshot_control(scheduler, snapshot_root, threshold):
    os.makedirs(snapshot_root, exist_ok=True)

    should_dump = any(
        req.num_computed_tokens >= threshold
        for req in scheduler.running
    )

    control = {
        "enabled": should_dump,
        "action": "dump" if should_dump else "none",
        "snapshot_id": "snapshot_000123",
        "step": getattr(scheduler, "num_scheduler_steps", 0),
    }

    torch.save(control, os.path.join(snapshot_root, "control.pt"))

    if should_dump:
        dump_scheduler_state(
            scheduler,
            os.path.join(snapshot_root, control["snapshot_id"], "scheduler.pkl"),
        )



def read_snapshot_control(snapshot_root):
    path = os.path.join(snapshot_root, "control.pt")
    if not os.path.exists(path):
        return {"enabled": False, "action": "none"}
    return torch.load(path, map_location="cpu")


control = read_snapshot_control(snapshot_root)

if control["action"] == "dump":
    dump_worker_state(
        self,
        os.path.join(snapshot_root, control["snapshot_id"]),
    )
