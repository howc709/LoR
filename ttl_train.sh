#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

GPU=${GPU:-0}
SEED=${SEED:-0}
COLDREC_DIR=${COLDREC_DIR:-./ColdRec}
INDEX_FILE=${INDEX_FILE:-./Data/Session/index.csv}
SAVE_DIR=${SAVE_DIR:-./saved_models}
LOG_DIR=${LOG_DIR:-./logs}

T1_EPOCHS=${T1_EPOCHS:-10}
IBC_EPOCHS=${IBC_EPOCHS:-3}
SUB_EPOCHS=${SUB_EPOCHS:-100}
T1_LR=${T1_LR:-0.001}
IBC_LR=${IBC_LR:-0.001}
SUB_LR=${SUB_LR:-0.0001}
T1_TRAIN_BATCH_SIZE=${T1_TRAIN_BATCH_SIZE:-32}
IBC_TRAIN_BATCH_SIZE=${IBC_TRAIN_BATCH_SIZE:-16}
SUB_TRAIN_BATCH_SIZE=${SUB_TRAIN_BATCH_SIZE:-1024}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-}
T1_EVAL_BATCH_SIZE=${T1_EVAL_BATCH_SIZE:-${EVAL_BATCH_SIZE:-512}}
IBC_EVAL_BATCH_SIZE=${IBC_EVAL_BATCH_SIZE:-${EVAL_BATCH_SIZE:-512}}
SUB_EVAL_BATCH_SIZE=${SUB_EVAL_BATCH_SIZE:-${EVAL_BATCH_SIZE:-1024}}
SPLIT_PERCENTAGE=${SPLIT_PERCENTAGE:-0.2}
MAX_TRAIN_BATCHES=${MAX_TRAIN_BATCHES:-0}
MAX_EVAL_BATCHES=${MAX_EVAL_BATCHES:-0}

EMBEDDING_SIZE=${EMBEDDING_SIZE:-256}
BLOCK_NUM=${BLOCK_NUM:-4}
DILATIONS=${DILATIONS:-"1 4"}
KERNEL_SIZE=${KERNEL_SIZE:-3}
TOP_K=${TOP_K:-5}
GATE_TASK_DELTA_RANK=${GATE_TASK_DELTA_RANK:-8}
GATE_TASK_CONDITION_LAMBDA=${GATE_TASK_CONDITION_LAMBDA:-0.25}
GATE_LR_MULT_INITIAL=${GATE_LR_MULT_INITIAL:-1.0}
GATE_LR_MULT_SUB=${GATE_LR_MULT_SUB:-0.1}
GATE_CONDITION_LR_MULT=${GATE_CONDITION_LR_MULT:-1.0}
GATE_OLD_CONDITION_LR_MULT=${GATE_OLD_CONDITION_LR_MULT:-1.0}

IBC_TOPK=${IBC_TOPK:-50}
IBC_TEMPERATURE=${IBC_TEMPERATURE:-2.0}
IBC_LAMBDA_TOPK=${IBC_LAMBDA_TOPK:-0.5}

FR_ALPHA=${FR_ALPHA:-1.6}
FR_RATIO=${FR_RATIO:-0.5}
FR_MIN_SAMPLES=${FR_MIN_SAMPLES:-1}
FR_TEMPERATURE=${FR_TEMPERATURE:-2.0}
STREAMING_FR=${STREAMING_FR:-1}

TASK1_DATA=${TASK1_DATA:-$COLDREC_DIR/original_desen_pretrain.csv}
TASK2_DATA=${TASK2_DATA:-$COLDREC_DIR/original_desen_finetune_click_nouserID.csv}
TASK3_DATA=${TASK3_DATA:-$COLDREC_DIR/original_desen_finetune_like_nouserID.csv}
TASK4_DATA=${TASK4_DATA:-$COLDREC_DIR/original_desen_age.csv}
TASK5_DATA=${TASK5_DATA:-$COLDREC_DIR/original_desen_gender.csv}
TASK6_DATA=${TASK6_DATA:-$COLDREC_DIR/original_desen_lifestatus.csv}

mkdir -p "$LOG_DIR" "$SAVE_DIR" "$(dirname "$INDEX_FILE")"

require_file() {
  if [ ! -f "$1" ]; then
    echo "Missing required file: $1" >&2
    exit 1
  fi
}

require_file "$TASK1_DATA"
require_file "$TASK2_DATA"
require_file "$TASK3_DATA"
require_file "$TASK4_DATA"
require_file "$TASK5_DATA"
require_file "$TASK6_DATA"

require_checkpoint() {
  if [ ! -f "$1" ]; then
    echo "Missing checkpoint after stage: $1" >&2
    exit 1
  fi
}

read -r -a DILATION_LIST <<< "$DILATIONS"
MODEL_ARGS=(
  --embedding_size "$EMBEDDING_SIZE"
  --block_num "$BLOCK_NUM"
  --dilations "${DILATION_LIST[@]}"
  --kernel_size "$KERNEL_SIZE"
  --top_k "$TOP_K"
  --gate_task_delta_rank "$GATE_TASK_DELTA_RANK"
  --gate_task_condition_lambda "$GATE_TASK_CONDITION_LAMBDA"
  --gate_condition_lr_mult "$GATE_CONDITION_LR_MULT"
  --split_percentage "$SPLIT_PERCENTAGE"
  --max_train_batches "$MAX_TRAIN_BATCHES"
  --max_eval_batches "$MAX_EVAL_BATCHES"
  --seed "$SEED"
  --gpu_num "$GPU"
)

echo ">>> train task1 $(date)"
python -u train_initial.py \
  "${MODEL_ARGS[@]}" \
  --epochs "$T1_EPOCHS" \
  --lr "$T1_LR" \
  --gate_lr_mult "$GATE_LR_MULT_INITIAL" \
  --train_batch_size "$T1_TRAIN_BATCH_SIZE" \
  --val_batch_size "$T1_EVAL_BATCH_SIZE" \
  --test_batch_size "$T1_EVAL_BATCH_SIZE" \
  --datapath "$TASK1_DATA" \
  --datapath_index "$INDEX_FILE" \
  --savepath "$SAVE_DIR/task1" \
  --n_tasks 1 \
  > "$LOG_DIR/task1.log" 2>&1
require_checkpoint "$SAVE_DIR/task1.t7"
echo ">>> train task1 done $(date)"

echo ">>> train IBC $(date)"
python -u train_ibc.py \
  "${MODEL_ARGS[@]}" \
  --epochs "$IBC_EPOCHS" \
  --ibc_epochs "$IBC_EPOCHS" \
  --ibc_lr "$IBC_LR" \
  --ibc_topk "$IBC_TOPK" \
  --ibc_temperature "$IBC_TEMPERATURE" \
  --ibc_lambda_topk "$IBC_LAMBDA_TOPK" \
  --gate_lr_mult "$GATE_LR_MULT_INITIAL" \
  --train_batch_size "$IBC_TRAIN_BATCH_SIZE" \
  --val_batch_size "$IBC_EVAL_BATCH_SIZE" \
  --test_batch_size "$IBC_EVAL_BATCH_SIZE" \
  --datapath "$TASK1_DATA" \
  --datapath_index "$INDEX_FILE" \
  --paths "$SAVE_DIR/task1.t7" \
  --savepath "$SAVE_DIR/task1_ibc" \
  --n_tasks 1 \
  --ibc_enable 1 \
  > "$LOG_DIR/task1_ibc.log" 2>&1
require_checkpoint "$SAVE_DIR/task1_ibc.t7"
echo ">>> train IBC done $(date)"

TASK_DATA=(
  ""
  "$TASK1_DATA"
  "$TASK2_DATA"
  "$TASK3_DATA"
  "$TASK4_DATA"
  "$TASK5_DATA"
  "$TASK6_DATA"
)

for TASK_ID in 2 3 4 5 6; do
  if [ "$TASK_ID" -eq 2 ]; then
    PREV_CKPT="$SAVE_DIR/task1_ibc.t7"
  else
    PREV_CKPT="$SAVE_DIR/task$((TASK_ID - 1)).t7"
  fi

  echo ">>> train task${TASK_ID} $(date)"
  python -u train_continual.py \
    "${MODEL_ARGS[@]}" \
    --epochs "$SUB_EPOCHS" \
    --lr "$SUB_LR" \
    --gate_lr_mult "$GATE_LR_MULT_SUB" \
    --gate_old_condition_lr_mult "$GATE_OLD_CONDITION_LR_MULT" \
    --train_batch_size "$SUB_TRAIN_BATCH_SIZE" \
    --val_batch_size "$SUB_EVAL_BATCH_SIZE" \
    --test_batch_size "$SUB_EVAL_BATCH_SIZE" \
    --datapath "${TASK_DATA[$TASK_ID]}" \
    --datapath_index "$INDEX_FILE" \
    --paths "$PREV_CKPT" \
    --savepath "$SAVE_DIR/task${TASK_ID}" \
    --n_tasks "$TASK_ID" \
    --ibc_enable 1 \
    --use_fr 1 \
    --fr_alpha "$FR_ALPHA" \
    --fr_ratio "$FR_RATIO" \
    --fr_min_samples "$FR_MIN_SAMPLES" \
    --fr_temperature "$FR_TEMPERATURE" \
    --streaming_fr "$STREAMING_FR" \
    > "$LOG_DIR/task${TASK_ID}.log" 2>&1
  require_checkpoint "$SAVE_DIR/task${TASK_ID}.t7"
  echo ">>> train task${TASK_ID} done $(date)"
done

echo ">>> all training done $(date)"
