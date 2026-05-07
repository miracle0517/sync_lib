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
