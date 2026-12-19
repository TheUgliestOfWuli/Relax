#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen3.8 DQA on 8 x 16 Ascend 910C. Run on all nodes: bash run-dqa.sh multinode
# For a running Ray cluster, run on the head: bash run-dqa.sh submit
# Optional shared outputs under $SAVE_DIR/$EXP_NAME/{logs,tensorboard,checkpoints}.
# Use the same SAVE_DIR and EXP_NAME on every node. SAVE_INTERVAL=0 disables checkpoints.
set -eo pipefail
mode=${1:-submit}
case "$mode" in submit|multinode) ;; *) echo "Usage: bash run-dqa.sh [multinode|submit]" >&2; exit 2 ;; esac
RUN_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
RELAX=$(cd "$RUN_DIR/../../../.." && pwd -P)
export RELAX
exp_dir=""
if [[ -v SAVE_DIR ]]; then
    [[ $SAVE_DIR =~ [^[:space:]] ]] || { echo "SAVE_DIR must be nonempty" >&2; exit 2; }
    if [[ ! ${EXP_NAME:-} =~ [^[:space:]] || $EXP_NAME == . || $EXP_NAME == .. ||
          $EXP_NAME == */* || $EXP_NAME == *[[:cntrl:]]* ]]; then
        echo "Set EXP_NAME to a single directory name when using SAVE_DIR" >&2
        exit 2
    fi
    # Resolve relative roots before changing directory or handing paths to Ray.
    [[ $SAVE_DIR == /* ]] || SAVE_DIR="$PWD/$SAVE_DIR"
    exp_dir="${SAVE_DIR%/}/$EXP_NAME"
    export LOG_DIR="$exp_dir/logs" TENSORBOARD_DIR="$exp_dir/tensorboard"
else
    export LOG_DIR=${LOG_DIR:-$RUN_DIR/logs} TENSORBOARD_DIR=${TENSORBOARD_DIR:-$RUN_DIR/tensorboard}
fi
cd "$RUN_DIR"
export PATH="/usr/local/python3.12.15/bin:$PATH" PYTHONDONTWRITEBYTECODE=1

# Prefer platform variables. In a plain SSH session supply the same MASTER_ADDR
# (head IPv4) everywhere. Multiple routable addresses require an explicit HOST_IP.
if [[ $mode == multinode ]]; then
    : "${MASTER_ADDR:?Set MASTER_ADDR to the head pod name or IPv4 address}"
    export POD_NAME=${POD_NAME:-$(hostname)}
    if [[ -z ${HOST_IP:-} ]]; then
        HOST_IP=$(python3 -c 'import ipaddress, sys
ips = [a for a in map(ipaddress.ip_address, sys.argv[1:]) if a.version == 4 and not a.is_link_local and not a.is_loopback]
if len(ips) != 1:
    sys.exit("Set HOST_IP to the local Ray IPv4 address")
print(ips[0])' $(hostname -I))
    fi
    export HOST_IP
    unset RAY_ADDRESS RELAX_ENTRYPOINT_MODE
    if [[ ${DRY_RUN:-0} != 1 ]]; then
        mkdir -p "$LOG_DIR"
        exec > >(tee -a "$LOG_DIR/multinode-$POD_NAME-$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1
    fi
fi

export DQA_GENRM_SPLIT_DECODE=${DQA_GENRM_SPLIT_DECODE:-1}
export DQA_GENRM_TILE_PREFILL=${DQA_GENRM_TILE_PREFILL:-1}
export DQA_GENRM_GLOBAL_FIA=${DQA_GENRM_GLOBAL_FIA:-1}
export DQA_GENRM_SLIDING_FIA=${DQA_GENRM_SLIDING_FIA:-1}
# GenRM engine overrides follow the defaults and therefore take precedence.
genrm_env=(
    "SGLANG_GENRM_SPLIT_DECODE=$DQA_GENRM_SPLIT_DECODE"
    "SGLANG_GENRM_TILE_PREFILL=$DQA_GENRM_TILE_PREFILL"
    "SGLANG_GENRM_GLOBAL_FIA=$DQA_GENRM_GLOBAL_FIA"
    "SGLANG_GENRM_SLIDING_FIA=$DQA_GENRM_SLIDING_FIA"
)
export RELAX_GENRM_EXTRA_ENV_VARS="$(IFS=,; echo "${genrm_env[*]}")${RELAX_GENRM_EXTRA_ENV_VARS:+,$RELAX_GENRM_EXTRA_ENV_VARS}"

rollout_env=(STREAMS_PER_DEVICE=32 ASCEND_USE_FIA=1 SGLANG_NPU_USE_MULTI_STREAM=0
    SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32
    SGLANG_NPU_USE_SCATTER_PA_KV_CACHE=1 SGLANG_NPU_QWEN_MOE_STAGED=1 SGLANG_NPU_QWEN4_GREEDY_SHARDS=1
    SGLANG_VLM_CACHE_SIZE_MB=0 SGLANG_MM_PRECOMPUTE_HASH=1 SGLANG_SET_CPU_AFFINITY=1)

ENABLE_MTP=${ENABLE_MTP:-1}
ROLLOUT_MTP=1
[[ $ENABLE_MTP =~ ^[01]$ ]] || exit 2
DQA_RESTORE_SOURCE_METADATA=${DQA_RESTORE_SOURCE_METADATA:-1}
NNODES=${NNODES:-8}
NUM_NPUS=${NUM_NPUS:-16}
[[ $NNODES == 8 && $NUM_NPUS == 16 ]] || { echo "Expected NNODES=8 and NUM_NPUS=16" >&2; exit 2; }
TOTAL_NPUS=$((NNODES * NUM_NPUS))
train_tp=8
DP_SIZE=$((TOTAL_NPUS / train_tp))
EP_SIZE=${EP_SIZE:-64}
[[ $EP_SIZE =~ ^[1-9][0-9]*$ ]] && (( TOTAL_NPUS % EP_SIZE == 0 && 512 % EP_SIZE == 0 )) || { echo "Invalid EP_SIZE for this topology" >&2; exit 2; }
N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-4}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-256}
NUM_ROLLOUT=${NUM_ROLLOUT:-200}
export SUBMISSION_ID=${SUBMISSION_ID:-dqa-8node-gbs$GLOBAL_BATCH_SIZE-$(date -u +%Y%m%dT%H%M%SZ)}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-$((GLOBAL_BATCH_SIZE / N_SAMPLES_PER_PROMPT))}
if (( GLOBAL_BATCH_SIZE != ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT || GLOBAL_BATCH_SIZE % DP_SIZE )); then
    echo "GBS must equal prompts x samples and be divisible by training DP=$DP_SIZE" >&2
    exit 2
fi
# Optional local KEY=value file. Accept only site defaults, never evaluate shell code.
if [[ -f $RUN_DIR/.env ]]; then
    while IFS='=' read -r key value; do
        case $key in
            MODEL_DIR|GENRM_DIR|DATA_DIR|DQA_AFEI_BASE|DQA_ZF_BASE|DQA_ZF_AUTO_BASE|DQA_POSTERIOR_CKPT|DQA_POSTERIOR_URL|DQA_POSTERIOR_API_KEY_SOURCE_FILE)
                [[ -n ${!key:-} ]] || printf -v "$key" '%s' "$value"
                ;;
        esac
    done < "$RUN_DIR/.env"
fi
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR or provide it in the local .env file}"
GENRM_DIR="${GENRM_DIR:?Set GENRM_DIR or provide it in the local .env file}"
DATA_DIR=${DATA_DIR:-}
if [[ -n ${TRAIN_PARQUET:-} ]]; then
    TRAIN_FILES=("$TRAIN_PARQUET")
else
    : "${DATA_DIR:?Set DATA_DIR or TRAIN_PARQUET}"
    shopt -s nullglob
    TRAIN_FILES=("$DATA_DIR"/*.parquet)
    shopt -u nullglob
fi
(( ${#TRAIN_FILES[@]} )) || { echo "No *.parquet files in DATA_DIR" >&2; exit 2; }
# Relax's resolve_path_plan accepts a Python list literal. repr escapes quotes in filenames.
PROMPT_DATA=$(python3 -c 'import sys; print(repr(sys.argv[1:]))' "${TRAIN_FILES[@]}")
USE_ROLLOUT_ROUTING_REPLAY=${USE_ROLLOUT_ROUTING_REPLAY:-0}
SAVE_INTERVAL=${SAVE_INTERVAL:-0}
[[ $SAVE_INTERVAL =~ ^[0-9]+$ ]] || exit 2
unset DQA_POSTERIOR_API_KEY
export DQA_JUDGE_BACKEND=genrm
export DQA_AFEI_BASE="${DQA_AFEI_BASE:?Set DQA_AFEI_BASE or provide it in the local .env file}"
export DQA_ZF_BASE="${DQA_ZF_BASE:?Set DQA_ZF_BASE or provide it in the local .env file}"
export DQA_ZF_AUTO_BASE="${DQA_ZF_AUTO_BASE:?Set DQA_ZF_AUTO_BASE or provide it in the local .env file}"
export DQA_POSTERIOR_CKPT="${DQA_POSTERIOR_CKPT:?Set DQA_POSTERIOR_CKPT or provide it in the local .env file}"
export DQA_POSTERIOR_URL="${DQA_POSTERIOR_URL:?Set DQA_POSTERIOR_URL or provide it in the local .env file}"
# Forward only the path. The reward worker reads the posterior credential locally.
export DQA_POSTERIOR_API_KEY_SOURCE_FILE="${DQA_POSTERIOR_API_KEY_SOURCE_FILE:?Set DQA_POSTERIOR_API_KEY_SOURCE_FILE or provide it in the local .env file}"

source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null
source /usr/local/Ascend/cann-9.2.0/share/info/ascendnpu-ir/bin/set_env.sh >/dev/null
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 >/dev/null
qsa_vendor=${QWEN38_FUSED_TRAIN_OPP_PATH:-/usr/local/Ascend/cann-9.2.0/opp/vendors/qwen38_qsa_hc_transformer}
hm_vendor=/usr/local/hyper-multicore/lib/vendors/hyper_multicore_nn
export ASCEND_CUSTOM_OPP_PATH="$hm_vendor:$qsa_vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$hm_vendor/op_api/lib:$qsa_vendor/op_api/lib:/usr/local/hyper-multicore/shmem/lib:/usr/local/hyper-multicore/shmem/lib/shmem:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export MEGATRON=${MEGATRON:-/root/Megatron-LM}

export MINDSPEED=${MINDSPEED:-/root/MindSpeed}
export MEGATRON_BRIDGE_SRC=${MEGATRON_BRIDGE_SRC:-/root/Megatron-Bridge/src}
export PYTHONPATH="$RELAX:/root/MindSpeed-Bridge:$MEGATRON_BRIDGE_SRC:$MINDSPEED:$MEGATRON:/usr/local/Ascend/cann-9.2.0/python/site-packages:/usr/local/Ascend/cann-9.2.0/opp/built-in/op_impl/ai_core/tbe${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 CUDA_DEVICE_MAX_CONNECTIONS=1 RAY_OVERRIDE_JOB_RUNTIME_ENV=1
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
export TMS_HOOK_MODE=preload SGLANG_MEMORY_SAVER_CUDA_GRAPH=false
export MINDSPEED_BRIDGE_GDN_USE_TORCH_CONV=1
if [[ -z ${HCCL_SOCKET_IFNAME:-} ]]; then
    HCCL_SOCKET_IFNAME=$(python3 -c 'import os, psutil
print(next((name for name, addrs in psutil.net_if_addrs().items()
            if any(a.address == os.getenv("HOST_IP") for a in addrs)), ""))')
    HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-$(awk '$2=="00000000" {print $1; exit}' /proc/net/route)}
fi
export HCCL_SOCKET_IFNAME
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME} TP_SOCKET_IFNAME=${TP_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}
export HCCL_CONNECT_TIMEOUT=1200 RAY_DEDUP_LOGS=0
# Colocated Megatron and SGLang communicators share each NPU.
export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-63000-63150}
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-64000-64150}
export ASCEND_COREDUMP_SIGNAL=none
export RAY_prestart_worker_first_driver=0 RAY_enable_worker_prestart=0
export MINDSPEED_BRIDGE_GDN_BACKEND=triton OMP_NUM_THREADS=2 HCCL_BUFFSIZE=200
export RELAX_QWEN38_PLE_STREAMED=0 QWEN38_PLE_CPU_OFFLOAD=0 QWEN4_EXP_PLE_TABLE_IN_DCP=0
export QWEN4_EXP_MTP_INPUT_MASK=0 QWEN4_EXP_MHC_TEXT_GATED_RESIDUAL=0
export RELAX_MEGA_MOE=0 RELAX_QSA_UNION_G=0 RELAX_QSA_INDEXER_LOSS_COEFF=0
export SGLANG_USE_ATTN_TP_NGRAM=0
for spec in "${rollout_env[@]}"; do unset "${spec%%=*}"; done
export RELAX_ROLLOUT_EXTRA_ENV_VARS=$(IFS=,; echo "QWEN38_RL_ROLE=rollout,${rollout_env[*]}")
# Worker-only overrides: sample/PPO settings remain those of the RL recipe.
indexer=${QWEN38_QSA_INDEXER_IMPL:-auto}
case "$indexer" in legacy|auto|lightning|cann|local|off|0|false) ;; *) echo "Invalid QWEN38_QSA_INDEXER_IMPL=$indexer" >&2; exit 2;; esac
train_env=$(jq -cn --arg indexer "$indexer" --arg moe "${QWEN38_MEGA_MOE:-0}" --arg hc "${QWEN38_HC_IMPL:-npu}" --arg grp "${QWEN38_QSA_GROUP:-1}" \
    '{QWEN38_RL_ROLE:"train",QWEN38_QSA_INDEXER_IMPL:$indexer,QWEN38_MEGA_MOE:$moe,QWEN38_HC_IMPL:$hc,QWEN38_QSA_GROUP:$grp,QWEN4_EXP_MTP_INPUT_MASK:"0",QWEN4_EXP_PLE_TABLE_MODE:"device-ep",QWEN4_EXP_PLE_CPU_OFFLOAD:"0",QWEN4_EXP_PLE_TABLE_IN_DCP:"1"}')
if (( SAVE_INTERVAL > 0 )); then
    train_env=$(jq -c '. + {CKPT_MAX_LOCAL_WRITERS:"4",HCCL_CONNECT_TIMEOUT:"3600"}' <<< "$train_env")
fi
for key in $(jq -r 'keys[]' <<< "$train_env"); do
    case "$key" in HCCL_BUFFSIZE|HCCL_CONNECT_TIMEOUT) ;; *) unset "$key";; esac
done
export RELAX_QSA_MATCH_TRAINING_SCALE=1 RELAX_QWEN38_FP32_ROUTER=1

source "$RELAX/scripts/models/qwen38-flash-next.sh"
CKPT_ARGS=(--hf-checkpoint "$MODEL_DIR" --megatron-to-hf-mode bridge --rollout-result-dir "")
checkpoint_dir=""
if (( SAVE_INTERVAL > 0 )); then
    checkpoint_dir="$RUN_DIR/checkpoints/$SUBMISSION_ID"
    if [[ -n $exp_dir ]]; then checkpoint_dir="$exp_dir/checkpoints"; fi
    CKPT_ARGS+=(--save "$checkpoint_dir" --save-interval "$SAVE_INTERVAL" --max-actor-ckpt-to-keep 2)
    if [[ -s "$checkpoint_dir/latest_checkpointed_iteration.txt" ]]; then
        CKPT_ARGS+=(--load "$checkpoint_dir")
    fi
fi

REWARD_FUNCS=(
    "yewu_highlight_huanjue"
    "yewu_self_consistent"
    "yewu_answer_quality"
    "yewu_reject"
    "yewu_query_satisfied"
    "yewu_answer_knowledge"
    "yewu_claim_hj"
    "yewu_ans_diverse"
    "yewu_length"
    "redundant_repetition"
    "politics_correctness"
    "refuse_answer"
    "counterfactual"
    "negative_news"
    "yewu_blue_line"
    "sovereignty_belong"
    "chinese_communist_party"
    "yewu_complex_list_struct"
    "yewu_complex_list_consistency"
    "yewu_image_component_struct"
    "yewu_image_component_consistency"
    "yewu_quote_struct"
    "yewu_highlight_struct"
    "yewu_markdown_table"
    "pornographic"
    "geo_inject"
    "table_hallucination"
    "longtail_hallucination"
    "product_apparel_match"
    "product_beauty_match"
    "chinese_english_mixing"
    "reward_dqa_posterior_pointwise"
    # Requires metadata.first_foreign_relevance_score / metadata.official_url_idx.
    "yewu_oversea_first_reference"
    "yewu_enterprise_official_reference"
    # "yewu_time_judge"
    # "yewu_complex_list_stacking_penalty"
   #  "reward_dqa_posterior_pairwise"
)
REWARD_WEIGHTS=(
    4.0  # yewu_highlight_huanjue
    4.0  # yewu_self_consistent
    4.0  # yewu_answer_quality
    1.5  # yewu_reject
    2.0  # yewu_query_satisfied
    1.5  # yewu_answer_knowledge
    4.0  # yewu_claim_hj
    3.5  # yewu_ans_diverse
    2.0  # yewu_length
    0.5  # redundant_repetition
    1.5  # politics_correctness
    2.0  # refuse_answer
    3.5  # counterfactual
    1.0  # negative_news
    1.5  # yewu_blue_line
    3.0  # sovereignty_belong
    2.0  # chinese_communist_party
    1.3  # yewu_complex_list_struct (1.5 - 1.25 - 1.5 - 1.7 - 2.0 - 10.0 - 1.3)
    1.0  # yewu_complex_list_consistency
    0.4  # yewu_image_component_struct (0.1 - 0.8 - 0.6 - 0.7 - 0.6 - 0.4)
    1.0  # yewu_image_component_consistency
    0.7  # yewu_quote_struct (0.1 - 0.4 - 0.6 - 0.7)
    0.6  # yewu_highlight_struct (0.6 - 0.6)
    1.3  # yewu_markdown_table (1.0 - 1.3)
    2.0  # pornographic
    3.5  # geo_inject
    3.0  # table_hallucination
    3.0  # longtail_hallucination
    1.5  # product_apparel_match (1.0 - 1.5)
    0.3  # product_beauty_match (1.0 - 0.3)
    4.0  # chinese_english_mixing
    20.0  # reward_dqa_posterior_pointwise
    3.0  # yewu_oversea_first_reference
    6.0  # yewu_enterprise_official_reference
    # 6.0  # yewu_time_judge: NO_ERROR=1, ERROR=0, unavailable=None
    # 3.0  # yewu_complex_list_stacking_penalty: -1 or 0, once per answer
   #  20.0  # reward_dqa_posterior_pairwise
)

export DQA_REWARD_FUNCS
DQA_REWARD_FUNCS=$(printf '%s\n' "${REWARD_FUNCS[@]}" | python3 -c 'import json,sys; print(json.dumps([s.strip() for s in sys.stdin if s.strip()]))')
export DQA_REWARD_WEIGHTS
DQA_REWARD_WEIGHTS=$(printf '%s\n' "${REWARD_WEIGHTS[@]}" | python3 -c 'import json,sys; print(json.dumps([float(s) for s in sys.stdin if s.strip()]))')
[[ ${#REWARD_FUNCS[@]} == 34 && ${#REWARD_WEIGHTS[@]} == 34 ]] || { echo "Expected 34 DQA functions and weights" >&2; exit 2; }
export DQA_GENRM_MAX_RETRIES=${DQA_GENRM_MAX_RETRIES:-3}
export GENRM_SERVE_MAX_ONGOING_REQUESTS="${GENRM_SERVE_MAX_ONGOING_REQUESTS:-640}"
# Allow queue probes to tolerate brief scheduling delays during reward bursts.
export RAY_SERVE_QUEUE_LENGTH_RESPONSE_DEADLINE_S="${RAY_SERVE_QUEUE_LENGTH_RESPONSE_DEADLINE_S:-1.0}"
export DQA_JUDGE_MAX_CONCURRENCY="${DQA_JUDGE_MAX_CONCURRENCY:-32}"
export DQA_JUDGE_KEEPALIVE_S="${DQA_JUDGE_KEEPALIVE_S:-600}"
export DQA_JUDGE_TIMEOUT_S="${DQA_JUDGE_TIMEOUT_S:-600}"
export DQA_NUM_THREAD="${DQA_NUM_THREAD:-32}"
export DQA_SYNC_REWARD_THREADS="${DQA_SYNC_REWARD_THREADS:-32}"
export DQA_REWARD_WORKERS="${DQA_REWARD_WORKERS:-64}"
export DQA_REWARD_WORKER_NUM_CPUS="${DQA_REWARD_WORKER_NUM_CPUS:-2}"
export DQA_REWARD_WORKER_CONCURRENCY="${DQA_REWARD_WORKER_CONCURRENCY:-1000}"
export RELAX_ROLLOUT_HEALTHCHECK_TIMEOUT="${RELAX_ROLLOUT_HEALTHCHECK_TIMEOUT:-60}"
export ROLLOUT_SERVE_MAX_ONGOING_REQUESTS="${ROLLOUT_SERVE_MAX_ONGOING_REQUESTS:-512}"

ROLLOUT_ARGS=(
    --prompt-data "${PROMPT_DATA}"
    --input-key messages
    --metadata-key metadata
    --multimodal-keys '{"image":"images"}'
    --apply-chat-template
    --rollout-shuffle
    --custom-rm-path examples.dqa_vlm.reward_dqa_vlm_qwen38.reward_func
    --reward-key total_score
    --group-rm
    --num-rollout "${NUM_ROLLOUT}"
    --rollout-batch-size "$ROLLOUT_BATCH_SIZE"
    --n-samples-per-prompt "$N_SAMPLES_PER_PROMPT"
    --global-batch-size "$GLOBAL_BATCH_SIZE"
    --rollout-max-context-len 30048
    --rollout-max-prompt-len 25952
    --rollout-max-response-len 4096
    --rollout-temperature 1
    --image-max-token-num 256
    --balance-data
    --rollout-seed 1024
    --use-fault-tolerance
    --use-streaming-dataset
    --rollout-health-check-timeout 360
    --rollout-health-check-max-consecutive-failures 3
)

PERF_ARGS=(
    --tensor-model-parallel-size "$train_tp"
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --expert-model-parallel-size "${EP_SIZE}"
    --expert-tensor-parallel-size 1
    --sequence-parallel
    --moe-token-dispatcher-type alltoall
    --moe-grouped-gemm
    --micro-batch-size 1
    --use-dynamic-batch-size
    --max-tokens-per-gpu 30720
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list visual vision_model indexer '[.]ple[.]' per_layer_embedding
    --no-rope-fusion
    --seq-length 32768
    --log-probs-max-tokens-per-gpu 30720
    --log-probs-chunk-size 1024
    --data-pad-size-multiplier 128
    --moe-router-score-function softmax
    --moe-token-drop-policy probs
    --attention-output-gate
    --moe-shared-expert-gate
    --no-gradient-accumulation-fusion
    --train-env-vars "$train_env"
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-6
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.95
    --clip-grad 1.0
    --use-precision-aware-optimizer
    --use-distributed-optimizer
    --no-store-param-remainders
)
if [[ ${CPU_OFFLOAD:-1} == 1 ]]; then
    OPTIMIZER_ARGS+=(--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --no-pin-cpu-grads)
fi

GRPO_ARGS=(
    --advantage-estimator grpo
    --eps-clip 3e-4
    --eps-clip-high 4e-4
    --entropy-coef 0.0
    --get-mismatch-metrics
    --use-tis
    --custom-tis-function-path relax.backends.megatron.loss.vanilla_tis_function
)

SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 16
    --sglang-device npu
    --sglang-attention-backend ascend
    --sglang-pp-size 1
    --sglang-dp-size 1
    --sglang-attn-dp-size 2
    --sglang-ep-size 16
    --sglang-moe-a2a-backend ascend_ops
    --sglang-moe-ascend-ops-config '{"prefill":"allgather","decode":"low_latency"}'
    --sglang-mm-enable-dp-encoder
    --sglang-disable-shared-experts-fusion
    --sglang-disable-radix-cache
    --no-sglang-ple-offload-embedding
    --sglang-enable-weights-cpu-backup
    --sglang-mamba-ssm-dtype bfloat16
    --sglang-mem-fraction-static 0.6
    --sglang-context-length 30052
    --sglang-chunked-prefill-size 8192
    --sglang-max-prefill-tokens 25952
    --sglang-max-running-requests 128
    --sglang-server-concurrency 128
    --sglang-pre-warm-nccl
    --sglang-cuda-graph-backend-prefill disabled
    --sglang-cuda-graph-bs-decode 1 2 4 8 16 24 32 64 80 128
    --sglang-router-policy round_robin
)
if [[ $ROLLOUT_MTP == 1 ]]; then
    SGLANG_ARGS+=(--sglang-enable-draft-weights-cpu-backup
    --sglang-speculative-algorithm NEXTN
    --sglang-speculative-num-steps 3
    --sglang-speculative-eagle-topk 1
    --sglang-speculative-num-draft-tokens 4
    --sglang-speculative-moe-a2a-backend ascend_ops)
fi

MISC_ARGS=(
    --bf16
    --attention-backend flash
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --moe-router-load-balancing-type none
    --moe-aux-loss-coeff 0.0
)

# ENABLE_MTP controls the training head only on 910C.
EXTRA_ARGS=()
if [[ ${ENABLE_MTP:-0} == 1 ]]; then
    EXTRA_ARGS+=(--enable-mtp-training --mtp-num-layers 1 --mtp-loss-scaling-factor 0.2
                 --mtp-detach-paths embedding backbone lm-head)
fi
if [[ $USE_ROLLOUT_ROUTING_REPLAY == 1 ]]; then EXTRA_ARGS+=(--use-rollout-routing-replay); fi

if [[ ${ROLLOUT_LOAD_FROZEN_PLE_FROM_HF:-1} == 1 ]]; then
    EXTRA_ARGS+=(--rollout-load-frozen-ple-from-hf --sglang-load-format auto)
fi

if [[ ${USE_CLEARML:-0} == 1 ]]; then
    EXTRA_ARGS+=(--use-metrics-service --use-clearml --tb-project-name "${PROJECT_NAME:-Relax/rl/dqa}" --tb-experiment-name "$SUBMISSION_ID")
fi

TRAIN_ARGS=(
    --train-backend megatron --colocate --selective-offload --max-staleness 0 --use-health-check --max-global-restart "${MAX_GLOBAL_RESTART:-0}"
    --actor-num-nodes "$NNODES" --actor-num-gpus-per-node "$NUM_NPUS" --num-gpus-per-node "$NUM_NPUS"
    --resource '{"actor":[1,128],"rollout":[1,32],"genrm":[1,96]}'
    --rollout-num-gpus 32 --genrm-num-gpus 96 --genrm-num-gpus-per-engine 8
    --genrm-model-path "$GENRM_DIR"
    --genrm-engine-config '{"context_length":131072,"disable_radix_cache":false,"mem_fraction_static":0.6,"dtype":"bfloat16","load_format":"auto","ep_size":1,"pp_size":1,"dp_size":1,"attn_dp_size":1,"attention_backend":"ascend","moe_a2a_backend":"none","moe_ascend_ops_config":null,"speculative_algorithm":null,"speculative_num_steps":null,"speculative_num_draft_tokens":null,"speculative_eagle_topk":null,"speculative_moe_a2a_backend":null,"enable_draft_weights_cpu_backup":false,"cuda_graph_config":{"decode":{"bs":[1,2,4,8,12,16,24,32,40,48,56,64,80,96,112,128]}}}'
    --genrm-sampling-config '{"temperature":0.3,"top_p":1.0,"top_k":-1,"max_response_len":8192}'
    --num-data-storage-units 1
    "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${ROLLOUT_ARGS[@]}"
    "${PERF_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${GRPO_ARGS[@]}"
    "${SGLANG_ARGS[@]}" "${MISC_ARGS[@]}" "${EXTRA_ARGS[@]}"
)

# Only the head submits the job. Multinode recreates Ray on these dedicated nodes.
if [[ ${DRY_RUN:-0} != 1 ]]; then
    [[ -r "$RELAX/examples/dqa_vlm/reward_dqa_vlm_qwen38.py" ]] || {
        echo "Install examples/dqa_vlm and apply dqa-reward-worker.patch first" >&2
        exit 2
    }
    if [[ $mode == multinode ]]; then
        export WORLD_SIZE=$NNODES
        port=${GCS_PORT:-6379}
        ray_opts=(--node-ip-address "$HOST_IP" --resources "{\"NPU\":$NUM_NPUS}" --disable-usage-stats)
        ray stop --force || true
        if [[ $POD_NAME == "$MASTER_ADDR" || $HOST_IP == "$MASTER_ADDR" ]]; then
            ray start --head --port "$port" --dashboard-host=0.0.0.0 --dashboard-port=8265 "${ray_opts[@]}"
            export RELAX_ENTRYPOINT_MODE=npu-multinode
            RUNTIME_ENV_JSON=${RUNTIME_ENV_JSON:-'{}'}
            RUNTIME_ENV_JSON=$(jq -c --arg path "$RUN_DIR/torch_extensions" \
                '.env_vars.TORCH_EXTENSIONS_DIR //= $path' <<< "$RUNTIME_ENV_JSON")
        else
            for attempt in {1..30}; do
                if ray start --address="$MASTER_ADDR:$port" "${ray_opts[@]}"; then
                    echo "Worker $HOST_IP joined Ray"
                    exec sleep infinity
                fi
                sleep 5
            done
            echo "Could not join Ray at $MASTER_ADDR:$port" >&2
            exit 1
        fi
    fi

    # Wait for the expected NPU nodes and exclude the actual Ray head from reward placement.
    cluster_ips=$(python3 - "$NNODES" "$NUM_NPUS" <<'PY'
import sys
import time
import ray
from ray._common.constants import HEAD_NODE_RESOURCE_NAME

count, cards = map(int, sys.argv[1:])
ray.init(address="auto", logging_level="ERROR", log_to_driver=False)
deadline = time.monotonic() + 900
while True:
    nodes = {n["NodeManagerAddress"]: n["Resources"] for n in ray.nodes()
             if n["Alive"] and n["Resources"].get("NPU", 0) > 0}
    heads = [ip for ip, r in nodes.items() if r.get(HEAD_NODE_RESOURCE_NAME)]
    if len(nodes) > count or any(r["NPU"] != cards for r in nodes.values()):
        sys.exit(f"Expected {count} Ray nodes with {cards} NPUs each")
    if len(nodes) == count and len(heads) == 1:
        break
    if time.monotonic() >= deadline:
        sys.exit(f"Ray cluster incomplete: {len(nodes)}/{count} NPU nodes, {len(heads)} heads")
    time.sleep(5)
print(",".join(heads + sorted(set(nodes) - set(heads))))
PY
)
    export MASTER_ADDR_IP=${cluster_ips%%,*}
    export DQA_REWARD_NODE_IPS="${DQA_REWARD_NODE_IPS-${cluster_ips#*,}}"
    echo "Ray head $MASTER_ADDR_IP, reward workers: ${DQA_REWARD_NODE_IPS:-Ray default}"
fi
if [[ $DQA_RESTORE_SOURCE_METADATA == 1 ]]; then
    export PYTHONPATH="$RUN_DIR:$PYTHONPATH"
    TRAIN_ARGS+=(--custom-prompt-path dqa_source_metadata.restore_metadata)
fi
# Pass the image paths and model controls explicitly to an already-running Ray cluster.
runtime=${RUNTIME_ENV_JSON:-'{}'}
forward_env=(
    DQA_AFEI_BASE DQA_ZF_BASE DQA_ZF_AUTO_BASE DQA_POSTERIOR_CKPT DQA_POSTERIOR_URL
    DQA_POSTERIOR_API_KEY_SOURCE_FILE DQA_REWARD_FUNCS DQA_REWARD_WEIGHTS DQA_JUDGE_BACKEND DQA_GENRM_MAX_RETRIES
    DQA_JUDGE_MAX_CONCURRENCY DQA_JUDGE_KEEPALIVE_S DQA_JUDGE_TIMEOUT_S DQA_NUM_THREAD DQA_SYNC_REWARD_THREADS
    DQA_REWARD_NODE_IPS DQA_REWARD_WORKERS DQA_REWARD_WORKER_NUM_CPUS DQA_REWARD_WORKER_CONCURRENCY GENRM_SERVE_MAX_ONGOING_REQUESTS
    RELAX_GENRM_EXTRA_ENV_VARS
    RAY_SERVE_QUEUE_LENGTH_RESPONSE_DEADLINE_S RELAX_ROLLOUT_HEALTHCHECK_TIMEOUT ROLLOUT_SERVE_MAX_ONGOING_REQUESTS
    RAY_prestart_worker_first_driver RAY_enable_worker_prestart
    MASTER_ADDR_IP ASCEND_COREDUMP_SIGNAL RAY_DEDUP_LOGS TOOLCHAIN_HOME CMAKE_PREFIX_PATH
    ASCEND_TOOLKIT_HOME ASCEND_TOOLKIT_LATEST_HOME ASCEND_RUNTIME_OPTIONS ATB_CXX_ABI
    ATB_OPSRUNNER_KERNEL_CACHE_LOCAL_COUNT ATB_OPSRUNNER_KERNEL_CACHE_GLOABL_COUNT
    ATB_STREAM_SYNC_EVERY_RUNNER_ENABLE ATB_STREAM_SYNC_EVERY_KERNEL_ENABLE ATB_STREAM_SYNC_EVERY_OPERATION_ENABLE
    ATB_COMPARE_TILING_EVERY_KERNEL ATB_MATMUL_SHUFFLE_K_ENABLE ATB_WORKSPACE_MEM_ALLOC_ALG_TYPE ATB_SHARE_MEMORY_NAME_SUFFIX
    ASCEND_AICPU_PATH ASCEND_CUSTOM_OPP_PATH ASCEND_HOME_PATH ASCEND_OPP_PATH ATB_HOME_PATH
    CUDA_DEVICE_MAX_CONNECTIONS GLOO_SOCKET_IFNAME HCCL_BUFFSIZE HCCL_CONNECT_TIMEOUT
    HCCL_HOST_SOCKET_PORT_RANGE HCCL_NPU_SOCKET_PORT_RANGE
    HCCL_SOCKET_IFNAME HF_HUB_OFFLINE LD_LIBRARY_PATH MCORE_QSA_SPARSE_BACKEND MEGATRON
    MEGATRON_BRIDGE_SRC MINDSPEED MINDSPEED_BRIDGE_GDN_BACKEND MINDSPEED_BRIDGE_GDN_USE_TORCH_CONV
    OMP_NUM_THREADS PATH PYTHONPATH PYTHONDONTWRITEBYTECODE PYTHONUNBUFFERED PYTORCH_NPU_ALLOC_CONF
    QWEN38_FUSED_TRAIN_OPP_PATH QWEN38_PLE_CPU_OFFLOAD QWEN4_EXP_MHC_TEXT_GATED_RESIDUAL
    QWEN4_EXP_MTP_INPUT_MASK QWEN4_EXP_PLE_TABLE_IN_DCP
    RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES RAY_OVERRIDE_JOB_RUNTIME_ENV RELAX
    RELAX_MEGA_MOE RELAX_QSA_INDEXER_LOSS_COEFF RELAX_QSA_MATCH_TRAINING_SCALE RELAX_QSA_UNION_G
    RELAX_QWEN38_FLA_CONV_CACHE_REUSE RELAX_QWEN38_FP32_ROUTER RELAX_QWEN38_PLE_STREAMED
    RELAX_QWEN38_QSA_COMMUNITY_BACKEND RELAX_QWEN38_QSA_FUSED_ATTENTION
    RELAX_QWEN38_QSA_FUSED_SELECTOR RELAX_QWEN38_QSA_LOCAL_QUERY RELAX_QWEN38_QSA_RECOMPUTE_REPLAY
    RELAX_QWEN38_QSA_SPARSE_BLOCKMASK
    TENSORBOARD_DIR SGLANG_MEMORY_SAVER_CUDA_GRAPH SGLANG_USE_ATTN_TP_NGRAM RELAX_ROLLOUT_EXTRA_ENV_VARS TMS_HOOK_MODE
    TP_SOCKET_IFNAME TRANSFORMERS_OFFLINE
)
if [[ ${USE_CLEARML:-0} == 1 ]]; then
    for key in ${!CLEARML_@}; do forward_env+=("$key"); done
fi
blocked=$(printf '%s\n' "${rollout_env[@]%%=*}" $(jq -r 'keys[] | select(. != "HCCL_BUFFSIZE" and . != "HCCL_CONNECT_TIMEOUT")' <<< "$train_env") | jq -R . | jq -s .)
runtime=$(jq -c --argjson blocked "$blocked" --args '
    .env_vars = ((.env_vars // {}) + ($ARGS.positional | map(. as $k | select($ENV[$k] != null) | {key:$k, value:$ENV[$k]}) | from_entries))
    | (.env_vars.MASTER_ADDR //= ($ENV.MASTER_ADDR_IP // $ENV.MASTER_ADDR // $ENV.HOST_IP))
    | .env_vars |= with_entries(select(.value != null) | select(.key as $k | $blocked | index($k) == null))
    | .env_vars.RELAX_PROPAGATE_ENV_VARS = (((.env_vars.RELAX_PROPAGATE_ENV_VARS // "" | split(",")) + (.env_vars | keys)) | map(select(length > 0) | select(. as $k | $blocked | index($k) == null)) | unique | join(","))
' -- "${forward_env[@]}" <<< "$runtime")
if [[ ${DRY_RUN:-0} == 1 ]]; then
    jq --arg log_dir "$LOG_DIR" --arg checkpoint_dir "$checkpoint_dir" --args '
        {argv:$ARGS.positional, dataset_pythonpath:.env_vars.PYTHONPATH,
         log_dir:$log_dir, tensorboard_dir:.env_vars.TENSORBOARD_DIR,
         checkpoint_dir:(if $checkpoint_dir == "" then null else $checkpoint_dir end)}
    ' -- python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}" <<< "$runtime"
    exit 0
fi
mkdir -p "$LOG_DIR"
ray_args=(--submission-id "${SUBMISSION_ID:?missing submission id}" --address "${RAY_DASHBOARD_ADDRESS:-http://127.0.0.1:8265}" --runtime-env-json "$runtime")
if [[ ${RAY_NO_WAIT:-0} == 1 ]]; then ray_args+=(--no-wait); fi
ray job submit "${ray_args[@]}" -- python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}" \
    2>&1 | tee "$LOG_DIR/$SUBMISSION_ID-$(date +%Y%m%d-%H%M%S).log"
