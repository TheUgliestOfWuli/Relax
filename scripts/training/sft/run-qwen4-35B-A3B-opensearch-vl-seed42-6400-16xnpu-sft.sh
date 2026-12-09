#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen4 OpenSearch-VL SFT on the seed-42 split (6400 training rows), single node with 16 NPUs.

set -e
set -o pipefail

now=$(date "+%Y-%m-%d-%H:%M:%S")

export ASCEND_COREDUMP_SIGNAL=none
export ASCEND_RT_VISIBLE_DEVICES="${NPU_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-63000-63150}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-64000-64150}"
export TMS_HOOK_MODE=preload
export HYDRA_FULL_ERROR=1
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF-expandable_segments:True}"
export RELAX_SFT_PREFETCH_RETRY="${RELAX_SFT_PREFETCH_RETRY:-1}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
cd "${SCRIPT_DIR}/../../.."
HF_CHECKPOINT="${HF_CHECKPOINT:-${MODEL_DIR:-/mnt/sfs_turbo/xhs_relax/models}/${CKPT_NAME:-Qwen4-35B-A3B}}"
TRAIN_JSONL="${TRAIN_JSONL:-${DATA_PATH:-/mnt/sfs_turbo/ljx/datasets/opensearch_vl/seed42-train6400/train.jsonl}}"
[[ -r "${HF_CHECKPOINT}/config.json" ]] || { echo "Missing checkpoint config at ${HF_CHECKPOINT}/config.json" >&2; exit 1; }
[[ -f "${TRAIN_JSONL}" && -r "${TRAIN_JSONL}" ]] || { echo "Cannot read OpenSearch-VL training file at ${TRAIN_JSONL}" >&2; exit 1; }

if [ -z "${RELAX_ENTRYPOINT_MODE:-}" ]; then
    source "${SCRIPT_DIR}/../../entrypoint/local-npu.sh"
fi
source "${SCRIPT_DIR}/../../models/qwen4-35B-A3B.sh"
MODEL_ARGS+=(--attention-output-gate --moe-shared-expert-gate)

EXP_NAME=qwen4-35B-A3B-opensearch-vl-seed42-6400-16xnpu
RUN_NAME="${EXP_NAME}-${now}-$$"
OUT="${OUT:-/mnt/sfs_turbo/ljx/checkpoints/${RUN_NAME}}"
NUM_STEPS="${NUM_STEPS:-50}"
SEQ_LENGTH="${SEQ_LENGTH:-40960}"

TRAIN_ENV_JSON="$(printf '%s' \
    "{\"QWEN38_MEGA_MOE\":\"${QWEN38_MEGA_MOE:-1}\",\"QWEN38_HC_IMPL\":\"${QWEN38_HC_IMPL:-npu}\"," \
    "\"QWEN38_QSA_GROUP\":\"${QWEN38_QSA_GROUP:-1}\",\"QWEN38_QSA_INDEXER_IMPL\":\"${QWEN38_QSA_INDEXER_IMPL:-auto}\"," \
    '"QWEN4_EXP_PLE_TABLE_IN_DCP":"1"}')"

CKPT_ARGS=(
   --hf-checkpoint "${HF_CHECKPOINT}"
   --trust-remote-code
   --megatron-to-hf-mode bridge
   --num-rollout "${NUM_STEPS}"
   --save "${OUT}/native"
   --save-interval "${SAVE_INTERVAL:-${NUM_STEPS}}"
   --save-hf "${OUT}/hf-{rollout_id}"
)

SFT_ARGS=(
   --loss-type sft
   --prompt-data "${TRAIN_JSONL}"
   --input-key messages
   --tool-key tools
   --multimodal-keys '{"image":"images"}'
   --apply-chat-template
   --apply-chat-template-kwargs '{"preserve_thinking":true}'
   --image-max-token-num "${IMAGE_MAX_TOKEN_NUM:-1024}"
   --sft-invalid-multimodal-strategy error
   --sft-oversize-strategy keep
   --rollout-max-context-len "${SEQ_LENGTH}"
   --seq-length "${SEQ_LENGTH}"
   --global-batch-size "${GLOBAL_BATCH_SIZE:-128}"
   --micro-batch-size 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu "${SEQ_LENGTH}"
   --calculate-per-token-loss
   --per-rank-fetch
   --sft-prefetch-num-workers 2
   --sft-tq-timeout-minutes 90
)

MTP_ARGS=(
   --mtp-num-layers 0
)

PERF_ARGS=(
   --tensor-model-parallel-size 4
   --pipeline-model-parallel-size 2
   --context-parallel-size 1
   --expert-model-parallel-size 8
   --expert-tensor-parallel-size 1
   --moe-grouped-gemm
   --moe-router-score-function softmax
   --moe-token-dispatcher-type alltoall
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --recompute-loss-function
   --no-gradient-accumulation-fusion
   --sft-chunked-logits
   --sft-logits-chunk-size 1024
   --no-rope-fusion
   --colocate
   --no-offload-train
   --sequence-parallel
   --qkv-format thd
   --bf16
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr "${LR:-1e-5}"
   --lr-decay-style constant
   --weight-decay 0.01
   --adam-beta1 0.9
   --adam-beta2 0.999
   --clip-grad 1.0
   --use-distributed-optimizer
   --optimizer-cpu-offload
   --optimizer-offload-fraction 1.0
   --use-precision-aware-optimizer
)

WANDB_ARGS=()

MISC_ARGS=(
   --freeze-vision-model
   --freeze-vision-projection
   --freeze-params-name-list "'(^|\.)vision_model\.'" "'self_attention\.indexer\.'" "'\.ple\.ple_embedding\.weight$'"
   --seed 1234
   --attention-dropout 0
   --hidden-dropout 0
   --attention-backend flash
   --use-flash-attn
   --train-env-vars "${TRAIN_ENV_JSON}"
)

echo "OpenSearch-VL input: ${TRAIN_JSONL}"
echo "Checkpoint output: ${OUT}"
ray job submit ${RAY_NO_WAIT:+--no-wait} --address="${RAY_JOBS_ADDRESS:-http://${MASTER_ADDR:-127.0.0.1}:8265}" \
   --submission-id "${RUN_NAME}" \
   ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
   --runtime-env-json="${RUNTIME_ENV_JSON:-"{}"}" \
   -- python3 -m relax.entrypoints.train \
   --resource '{"sft":[1,0],"actor":[1,16]}' \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 16 \
   --sft-max-in-flight-steps 1 \
   --num-data-storage-units 2 \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${SFT_ARGS[@]}" \
   "${MTP_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${WANDB_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${MISC_ARGS[@]}" \
   "$@"
