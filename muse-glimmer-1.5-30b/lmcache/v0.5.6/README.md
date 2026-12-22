# LMCache 0.5.6 for Muse Glimmer 1.5 30B

Upstream: `LMCache/LMCache` tag `v0.5.6`. Apply order: [`series`](series), 11 patches: the nine of
the [Qwen4-35B-A3B set](../../../qwen4-35b-a3b/lmcache/v0.5.6/README.md) by relative path (five of
them live in the [Qwen3.8-27B folder](../../../qwen3.8-27b/lmcache/v0.5.6/README.md)), then the two
here. `apply.sh` and `check-upstream.sh` read those paths as written; keep the model folders together.

In our production from 2026-12-19 13:33 to 2026-12-20 06:30 and from 2026-12-20 12:10 to
2026-12-22 01:11 with [vLLM PR #71659](../../vllm/pr71659-23ead69/README.md), as one LMCache server
for both cards. Rig, flags and results: [model README](../../README.md).

| Patch | Switch | In production |
|---|---|---|
| E014, E030, E033, E034, E062 | as on their cards | yes |
| E041, E078 | none | yes |
| E084 | LMCACHE_MEOW_EVICT_STORED=1 | no, it is about Qwen4's state blocks |
| E085 | LMCACHE_MEOW_RETRIEVE_RELOCK=1 | yes |
| [E112-window-checkpoints](E112-window-checkpoints.patch) | with E014's LMCACHE_MEOW_CKPT_K | yes |
| [E112-subpaged-attention-views](E112-subpaged-attention-views.patch) | none | yes |

<details>
<summary><strong>Files of each patch, with defaults and conditions</strong></summary>

Files are under `lmcache/`.

- **E014, E030, E033, E034, E062**: in production: yes (`LMCACHE_MEOW_CKPT_K=16`, `L2_SYNC`, `LOCAL_SKIP`, `LOOKUP_WAIT_MS=5`, `RESERVE_FALLBACK`, `SYNC_EVICT`); files: see the Qwen3.8-27B folder
- **E041, E078**: files: see the Qwen4-35B-A3B folder
- **E084**: switch: `LMCACHE_MEOW_EVICT_STORED=1` (vLLM process); files: see the Qwen4-35B-A3B folder
- **E085**: switch: `LMCACHE_MEOW_RETRIEVE_RELOCK=1` (server); files: see the Qwen4-35B-A3B folder
- **[E112-window-checkpoints](E112-window-checkpoints.patch)**: switch: with E014's `LMCACHE_MEOW_CKPT_K` (vLLM process); files: `integration/vllm/meow_checkpoint.py`
- **[E112-subpaged-attention-views](E112-subpaged-attention-views.patch)**: files: `integration/vllm/kv_cache_group_edits.py`

</details>

## Settings we run

Server:

```
LMCACHE_MEOW_RETRIEVE_RELOCK=1 LMCACHE_MEOW_L2_SYNC=1 LMCACHE_MEOW_LOCAL_SKIP=1
LMCACHE_MEOW_RESERVE_FALLBACK=1 LMCACHE_MEOW_SYNC_EVICT=1

lmcache server --chunk-size 1024 --separate-object-groups --supported-transfer-mode auto
  --max-gpu-workers 2 --max-cpu-workers 4 --worker-registration-grace-seconds 604800
  --l1-size-gb 24 --l1-init-size-gb 8
  --eviction-policy LRU --eviction-trigger-watermark 0.68 --eviction-ratio 0.3
  --l2-store-policy default --l2-prefetch-policy retain --l2-prefetch-max-in-flight 24
  --l2-adapter '{"type": "nixl_store_dynamic", "backend": "POSIX", "backend_params": {"file_path": "<folder on an NVMe disk>", "use_direct_io": "true", "max_capacity_gb": "250"}, "eviction": {"eviction_policy": "LRU", "trigger_watermark": 0.8, "eviction_ratio": 0.15}}'
```

vLLM process:

```
LMCACHE_MEOW_CKPT_K=16 LMCACHE_MEOW_LOCAL_SKIP=1 LMCACHE_MEOW_LOOKUP_WAIT_MS=5

--kv-transfer-config '{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both","kv_load_failure_policy":"recompute","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":<server port>}}'
```

- Give every model a store folder of its own, and a new one when the KV layout or the chunk size changes.
- LMCache opens vLLM's KV cache through CUDA IPC. With `expandable_segments:True` that needs
  [patch 12](../../vllm/pr71659-23ead69/README.md) of the vLLM set.
- If the engine ever ran prefix caching with `--enable-dbo` but without patch 14 of the vLLM set, empty
  the store: it can hold keys and values computed from blocks that were not written yet.

## Cards

### E112 Window groups keep only the windows at a checkpoint
- Switch: with E014's `LMCACHE_MEOW_CKPT_K=<chunks>`; 16 chunks of 1,024 tokens in production.
- Problem: of the 52 target layers 39, and the drafter, see 2,048 tokens. A hit needs only the window
  behind its end, and the server looks it up that way, but the store wrote every chunk of these layers.
- Change: these groups are stored where a window ends at every 16th chunk and at the prompt's last one.
  Global layers are stored in full.
- Measured on one card (12.7K prompt, checkpoints every 4 chunks): 18 objects for 12 chunks, 12,288
  tokens back after the GPU cache was emptied, log-probabilities equal to the cold run's.
- Written by: Claude.

### E112 Attention groups paged below their block size
- Switch: none.
- Problem: FlashInfer pages at 64 tokens, and where groups of different size per token share one pool a
  block holds 256 or 512 tokens. E078 re-views such groups to whole blocks, but only for models with
  Mamba layers. For Glimmer the server took them for compressed groups and copied one page of each
  block: answers after a load were garbage, without an error.
- Change: the re-view also runs when an attention group is paged below its block size.
- Signs it is missing: garbage after a hit from LMCache while the same prompt, computed fresh, is right.
- Written by: Claude.

## Measured on two cards (2026-12-19, with the drafter and pictures)

- After the GPU cache was emptied, 19,456 of 19,595 prompt tokens came back: first answer after 0.63 s,
  7.17 s cold, 64 of 64 tokens equal.
- Eight conversations loading at once: 16 of 16 loads agreed with a fresh run.
- After 350 turns, with the memory tier evicting on the way: 185,000 tokens of eight conversations back
  in 2.0 s.
- 195,584 tokens of 48 pictures back in 1.1 s; sets of the same size with other pictures did not hit
  each other.
- A decode step took as long with the store as without: 15.2 / 18.2 / 18.2 ms at 1 / 4 / 8 requests of
  3.2K tokens, 16.4 / 20.3 / 21.3 ms at 60.7K.
- Written to disk: 53 KiB per new token in short turns (31 for Qwen4-35B-A3B).

## How the series was made and checked (2026-12-20)

- Both patches are the changes we run, with reworded messages. `apply.sh` on the v0.5.6 package files:
  11 patches, zero fuzz.
- Against the package production runs, three files differ: our copy there holds two more changes for
  Qwen4's state groups, which are switched off for this model.
- Python 3.12.3; the series is untested on later LMCache versions.
