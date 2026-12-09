#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# Qwen4-35B-A3B image/text SFT with one MTP layer on 16 Ascend dies.
# Usage: bash run-qwen4-35B-A3B-mtp-16xnpu-sft.sh [DATA_FILE_OR_DIR] [Relax options]
# No data path: run the original Pokémon recipe (TRAIN_PARQUET can override its file).
# Relax selects native Qwen4 labels from the checkpoint tokenizer.
# Defaults: OpenAI messages in "messages", top-level image list in "images".
# Flat VQA: pass --input-key question --label-key answer --multimodal-keys '{"image":"image_id"}'.
set -eo pipefail

export ASCEND_COREDUMP_SIGNAL=none
export ASCEND_RT_VISIBLE_DEVICES="${NPU_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-63000-63150}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-64000-64150}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF-expandable_segments:True}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
HF_CHECKPOINT="${HF_CHECKPOINT:-/mnt/sfs_turbo/xhs_relax/models/Qwen4-35B-A3B}"
if [[ $# -gt 0 && "$1" != --* ]]; then
    TRAIN_DATA="$1"
    shift
    DATA_ARGS=(--input-key messages --sft-invalid-multimodal-strategy error)
    PROJECT_NAME="${PROJECT_NAME:-Relax/sft/qwen4}"
    EXP_NAME="${EXP_NAME:-qwen4-35B-A3B-mtp-sft-16xnpu}"
else
    TRAIN_DATA="${TRAIN_PARQUET:-/mnt/sfs_turbo/xhs_relax/datasets/sft/data/pokemon-gpt4o-captions/pokemon_gpt4o_en.parquet}"
    DATA_ARGS=(--input-key conversations --sft-invalid-multimodal-strategy skip
               --conversation-key-map '{"from":"role","value":"content","human":"user","gpt":"assistant"}')
    PROJECT_NAME="${PROJECT_NAME:-Relax/sft/pokemon}"
    EXP_NAME="${EXP_NAME:-qwen4-35B-A3B-pokemon-mtp-sft-16xnpu}"
fi
TRAIN_DATA="$(realpath -e -- "${TRAIN_DATA}")"
# Resolve relative checkpoint overrides before submitting them to Ray.
EXTRA_ARGS=()
while (( $# )); do
    case "$1" in
        --hf-checkpoint) HF_CHECKPOINT="${2:?--hf-checkpoint requires a directory}"; shift 2 ;;
        --hf-checkpoint=*) HF_CHECKPOINT="${1#*=}"; shift ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done
HF_CHECKPOINT="$(realpath -e -- "${HF_CHECKPOINT}")"
[[ -r "${HF_CHECKPOINT}/config.json" ]] || { echo "Missing model config: ${HF_CHECKPOINT}/config.json" >&2; exit 1; }
[[ -r "${TRAIN_DATA}" ]] || { echo "Cannot read dataset: ${TRAIN_DATA}" >&2; exit 1; }

cd "${SCRIPT_DIR}/../../.."
if [ -z "${RELAX_ENTRYPOINT_MODE:-}" ]; then
    source "${SCRIPT_DIR}/../../entrypoint/local-npu.sh"
fi
source "${SCRIPT_DIR}/../../models/qwen4-35B-A3B.sh"
MODEL_ARGS+=(--attention-output-gate --moe-shared-expert-gate --moe-grouped-gemm
             --moe-router-score-function softmax --moe-token-dispatcher-type alltoall --moe-token-drop-policy probs)

LOG_DIR="${EXP_DIR:-${SCRIPT_DIR}/../../../../exps}/qwen4-35B-A3B-sft/log"

TRAIN_ENV_JSON="$(printf '%s' \
    "{\"QWEN38_MEGA_MOE\":\"${QWEN38_MEGA_MOE:-1}\",\"QWEN38_HC_IMPL\":\"${QWEN38_HC_IMPL:-npu}\"," \
    "\"QWEN38_QSA_GROUP\":\"${QWEN38_QSA_GROUP:-1}\",\"QWEN38_QSA_INDEXER_IMPL\":\"${QWEN38_QSA_INDEXER_IMPL:-auto}\"," \
    '"QWEN4_EXP_PLE_TABLE_IN_DCP":"1","QWEN4_EXP_MTP_INPUT_MASK":"0"}')"

SFT_ARGS=(
   --hf-checkpoint "${HF_CHECKPOINT}"
   --megatron-to-hf-mode bridge
   --loss-type sft
   --num-rollout "${NUM_ROLLOUT:-200}"
   --prompt-data "${TRAIN_DATA}"
   "${DATA_ARGS[@]}"
   --multimodal-keys '{"image":"images"}'
   --image-max-token-num 128
   --sft-oversize-strategy skip
   --seq-length 32768
   --global-batch-size 32
   --micro-batch-size 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu 32768
   --data-pad-size-multiplier 128
   --calculate-per-token-loss
   --per-rank-fetch
   --sft-prefetch-num-workers 16
   --sft-train-data-prefetch
   --sft-prefetch-buffer-size 2048
)

MTP_ARGS=(
   --mtp-num-layers 1
   --enable-mtp-training
   --mtp-loss-scaling-factor 0.1
   --mtp-detach-paths none
)

PERF_ARGS=(
   --tensor-model-parallel-size 4
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 16
   --expert-tensor-parallel-size 1
   --pipeline-model-parallel-layout 'Et*40mL'
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --no-store-param-remainders
   --no-gradient-accumulation-fusion
   --sft-chunked-logits
   --sft-logits-chunk-size 2048
   --no-rope-fusion
   --no-offload-train
   --sequence-parallel
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-5
   --lr-decay-style cosine
   --min-lr 1e-6
   --lr-warmup-fraction 0.05
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
   --clip-grad 1.0
   --use-distributed-optimizer
   --moe-aux-loss-coeff 1e-6
   --optimizer-cpu-offload
   --overlap-cpu-optimizer-d2h-h2d
   --use-precision-aware-optimizer
   --overlap-grad-reduce
   --overlap-param-gather
)

mkdir -p "${LOG_DIR}"
RUN_NAME="${EXP_NAME}-$(date "+%Y-%m-%d-%H:%M:%S")"

ray job submit ${RAY_NO_WAIT:+--no-wait} --address="http://${MASTER_ADDR:-127.0.0.1}:8265" \
   ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
   --runtime-env-json="${RUNTIME_ENV_JSON:-"{}"}" \
   -- python3 -m relax.entrypoints.train \
   --resource '{"sft":[1,0],"actor":[1,16]}' \
   --sft-max-in-flight-steps 2 \
   --num-data-storage-units 16 \
   "${MODEL_ARGS[@]}" \
   "${SFT_ARGS[@]}" \
   "${MTP_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   --freeze-params-name-list vision_model indexer ple \
   --seed 1234 \
   --attention-dropout 0.0 \
   --hidden-dropout 0.0 \
   --accumulate-allreduce-grads-in-fp32 \
   --attention-softmax-in-fp32 \
   --attention-backend flash \
   --no-check-for-nan-in-loss-and-grad \
   --use-health-check \
   --use-flash-attn \
   --train-env-vars "${TRAIN_ENV_JSON}" \
   --use-metrics-service --use-tensorboard \
   --tb-project-name "${PROJECT_NAME}" --tb-experiment-name "${RUN_NAME}" \
   "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_DIR}/${RUN_NAME}.log"
