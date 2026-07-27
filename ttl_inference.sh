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
FINAL_CKPT=${FINAL_CKPT:-$SAVE_DIR/task6.t7}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-1024}
SPLIT_PERCENTAGE=${SPLIT_PERCENTAGE:-0.2}
MAX_EVAL_BATCHES=${MAX_EVAL_BATCHES:-0}

EMBEDDING_SIZE=${EMBEDDING_SIZE:-256}
BLOCK_NUM=${BLOCK_NUM:-4}
DILATIONS=${DILATIONS:-"1 4"}
KERNEL_SIZE=${KERNEL_SIZE:-3}
TOP_K=${TOP_K:-5}
GATE_TASK_DELTA_RANK=${GATE_TASK_DELTA_RANK:-8}

TASK1_DATA=${TASK1_DATA:-$COLDREC_DIR/original_desen_pretrain.csv}
TASK2_DATA=${TASK2_DATA:-$COLDREC_DIR/original_desen_finetune_click_nouserID.csv}
TASK3_DATA=${TASK3_DATA:-$COLDREC_DIR/original_desen_finetune_like_nouserID.csv}
TASK4_DATA=${TASK4_DATA:-$COLDREC_DIR/original_desen_age.csv}
TASK5_DATA=${TASK5_DATA:-$COLDREC_DIR/original_desen_gender.csv}
TASK6_DATA=${TASK6_DATA:-$COLDREC_DIR/original_desen_lifestatus.csv}

mkdir -p "$LOG_DIR" "$SAVE_DIR"

require_file() {
  if [ ! -f "$1" ]; then
    echo "Missing required file: $1" >&2
    exit 1
  fi
}

require_file "$FINAL_CKPT"
require_file "$INDEX_FILE"
require_file "$TASK1_DATA"
require_file "$TASK2_DATA"
require_file "$TASK3_DATA"
require_file "$TASK4_DATA"
require_file "$TASK5_DATA"
require_file "$TASK6_DATA"

read -r -a DILATION_LIST <<< "$DILATIONS"
MODEL_ARGS=(
  --embedding_size "$EMBEDDING_SIZE"
  --block_num "$BLOCK_NUM"
  --dilations "${DILATION_LIST[@]}"
  --kernel_size "$KERNEL_SIZE"
  --top_k "$TOP_K"
  --gate_task_delta_rank "$GATE_TASK_DELTA_RANK"
  --split_percentage "$SPLIT_PERCENTAGE"
  --max_eval_batches "$MAX_EVAL_BATCHES"
  --test_batch_size "$EVAL_BATCH_SIZE"
  --seed "$SEED"
  --gpu_num "$GPU"
  --ibc_enable 1
  --save_inference_checkpoint 0
)

TASK_DATA=(
  ""
  "$TASK1_DATA"
  "$TASK2_DATA"
  "$TASK3_DATA"
  "$TASK4_DATA"
  "$TASK5_DATA"
  "$TASK6_DATA"
)

for TASK_ID in 1 2 3 4 5 6; do
  echo ">>> inference task${TASK_ID} $(date)"
  python -u inference.py \
    "${MODEL_ARGS[@]}" \
    --datapath "${TASK_DATA[$TASK_ID]}" \
    --datapath_index "$INDEX_FILE" \
    --paths "$FINAL_CKPT" \
    --savepath "$SAVE_DIR/inference_task${TASK_ID}" \
    --n_tasks 6 \
    --inference_task "$TASK_ID" \
    > "$LOG_DIR/infer_task${TASK_ID}.log" 2>&1
  echo ">>> inference task${TASK_ID} done $(date)"
done

echo ">>> all inference done $(date)"
