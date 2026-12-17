# NPU patches (26.2.0 / core_r0.18.0)

Target versions and commit pins are the `ARG *_COMMIT` values in `Dockerfile.npu`.

| Patch                              | Target repository                                  | Applied at image build                                                                                                                                                                                                                                                                                                                                                                                           |
| ---------------------------------- | -------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `megatron.patch`                   | Megatron-LM core_v0.18.0                           | 5 required items: torch_memory_saver, Adam-step restore, local l2norm, training args fallback, MTP `mtp_kwargs` routing into core_v0.18 `process_mtp_loss`; plus `nvrx.py` compatibility for nvidia-resiliency-ext 0.4.1 (no `__version__`); GDN THD headwise-CP fused all-to-all backport (upstream #4913) with per-microbatch cu_seqlens/permutation caches and a precomputed inverse-permutation head reorder |
| `megatron-bridge.patch`            | Megatron-Bridge v0.5.0                             | OmegaConf/remove_non_pickleables fix + qwen3_asr registration compatibility with transformers 5.16.1 + Qwen3VL `mtp_kwargs` pass-through to `_postprocess`                                                                                                                                                                                                                                                       |
| `megatron-adaptor.patch`           | MegatronAdaptor 26.2.0_core_r0.18.0                | profile argparse duplicate-registration guard                                                                                                                                                                                                                                                                                                                                                                    |
| `transformer-engine-npu.patch`     | TransformerEngineNPU 26.2.0_release_v2.17          | ring-attention write-back fast path and THD Ulysses a2a shape/order handling                                                                                                                                                                                                                                                                                                                                     |
| `mindspeed-ops.patch`              | MindSpeed-Ops 26.2.0                               | GDN chunk-index cache and NT de-specialization                                                                                                                                                                                                                                                                                                                                                                   |
| `sglang-npu.patch`                 | sglang `9b4f4d02`                                  | Relax runtime compatibility: admin-auth legacy behavior, `torch_memory_saver` `cuda_graph` API compatibility, health-check sampling parameters, and NPU unquant MoE weights kept ND-contiguous instead of FRACTAL_NZ                                                                                                                                                                                             |
| `sgl-kernel-npu.patch`             | sgl-kernel-npu 2026.11.0.post4                     | unchanged from the 920 image                                                                                                                                                                                                                                                                                                                                                                                     |
| `hyper-multicore-ready-init.patch` | hyper-multicore 530be72 (`moonep` branch snapshot) | ready-state initialization race fix                                                                                                                                                                                                                                                                                                                                                                              |

The NPU image applies `sglang-npu-kv-offload.patch` after `sglang-npu.patch`.
It clears and synchronizes KV caches before offload, skips redundant flushes
while offloaded, and allows 1800 seconds for unbalanced model loading.
The kernel build applies `sgl-kernel-npu-deepep-9392.patch` after
`sgl-kernel-npu.patch` to build DeepEP for Ascend910_9392.

The Qwen3.5 9B/35B SGLang optimization series from the v0.5.15 image is not
carried to SGLang `9b4f4d02`: that release includes native
Qwen3.8-Flash-Next NPU support, while the old Qwen3.5 model code was
refactored upstream. `sglang-npu.patch` keeps only model-independent Relax
runtime compatibility changes.

MindSpeed-Bridge's Qwen4Exp feature series lives on the `qwen4_exp_lazy` branch
of https://gitcode.com/hw-pbclouds/MindSpeed-Bridge (push the local branch
before building the image) and `Dockerfile.npu` pins the branch head through
`MINDSPEED_BRIDGE_COMMIT`. That branch provides MTP forwarding. After checkout,
`mindspeed-bridge-qwen3-vl-gdn-backend.patch` selects the Qwen3-VL GDN backend from
`MINDSPEED_BRIDGE_GDN_BACKEND` when set, and otherwise uses the Bridge configuration.

`mindspeed-bridge.patch`, `mindspeed-bridge-qwen4-exp.patch`, `mindspeed.patch` and
`torch-memory-saver.patch` are intentionally not present in this NPU stack.

Qwen4 custom operators are built from `ops-transformer feature/qwen4_exp`
(`380a837b`): QSA (`qwen38_qsa`) and mHC (`mhc_tgr`) are separate vendor run
packages; see `Dockerfile.npu`.

The final image pins `transformers==5.16.1` and `tokenizers==0.23.3`
(transformers 5.16.1 requires `tokenizers>=0.23.1,<0.24.0`).

## DeepSeek V4.1 Flash GenRM on Ascend 910C

Build `docker/Dockerfile.npu` from the repository root and use the matching Relax checkout
on all nodes. The build applies both patches after `sglang-npu-fix-acc-9b4f4d02.patch`.
Each optimization is opt-in at runtime.

| Patch                       | Engine settings                                                                                                                                                                                                       |
| --------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sglang-npu-dsv41-a3.patch` | `SGLANG_NPU_DSV41_FASTPATH` enables supported A3 model kernels. `SGLANG_NPU_DECODE_FASTPATH` handles decode metadata. `SGLANG_NPU_OFFLOAD_STATIC_BUFFERS` moves static buffers to host memory during offload.         |
| `sglang-runtime-io.patch`   | `SGLANG_PROMETHEUS_USE_PWRITE` selects positional writes. `SGLANG_NPU_PROCESS_CACHE_DIR` separates compilation caches by node and process. `SGLANG_TRITON_CACHE_SEED` optionally points to a trusted read-only cache. |

Pass engine settings in `RELAX_GENRM_EXTRA_ENV_VARS` as a JSON object with string
values. Only the GenRM manager unpacks this object for its engine actors. The
policy and rollout keep their own settings. Set each desired switch to `"1"`.

Set `GENRM_ADMISSION_CONFIG` on the Serve replica to enable per-engine admission.
For an engine with eight routable attention DP ranks, a starting point is
`{"lanes":8,"limit":256,"refill":183}`. The limits apply per endpoint and replica.
The scheduler estimates reuse from 128-token page fingerprints and clears idle
history on offload. With no admission config, requests follow the existing routing.

`GENRM_HTTP_MAX_KEEPALIVE_CONNECTIONS` controls the idle socket limit independently
of active connections. `GENRM_OFFLOAD_RELEASE_TIMEOUT_S` sets the release deadline
in seconds. The defaults remain 2048 idle sockets and 120 seconds.
