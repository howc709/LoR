# Logical Subnet Reallocation for Continual User Representation Learning

This repository provides the TTL implementation of LoR for continual user representation learning.

## Dataset

Download the TTL dataset from the following link:

- TTL: https://drive.google.com/file/d/1imhHUsivh6oMEtEW-RwVc4OsDqn-xOaP/view

Create the required directories and place the extracted data files under `ColdRec/`:

```bash
mkdir -p ColdRec Data/Session saved_models logs
```

The training scripts expect the following files:

```text
ColdRec/original_desen_pretrain.csv
ColdRec/original_desen_finetune_click_nouserID.csv
ColdRec/original_desen_finetune_like_nouserID.csv
ColdRec/original_desen_age.csv
ColdRec/original_desen_gender.csv
ColdRec/original_desen_lifestatus.csv
```

The item index file `Data/Session/index.csv` is generated automatically during Task 1 training.

## Requirements

The code was tested with:

- Python 3.12
- PyTorch 2.7.0
- CUDA 12.8
- One 48 GB CUDA GPU for the full TTL task stream

Install the dependencies with:

```bash
pip install -r requirements.txt
```

## How to Run

Run the complete TTL task stream with:

```bash
GPU=0 SEED=0 bash ttl_train.sh
```

The script trains Task 1, performs Initial-Boundary Head Calibration, and then trains Tasks 2--6 sequentially. The task order is:

```text
T1: next-item prediction
T2: click prediction
T3: like prediction
T4: age prediction
T5: gender prediction
T6: life-status prediction
```

Checkpoints are saved in `saved_models/`, and training logs are saved in `logs/`. The final checkpoint is `saved_models/task6.t7`.

Run inference on all six tasks from the final checkpoint with:

```bash
GPU=0 SEED=0 FINAL_CKPT=./saved_models/task6.t7 bash ttl_inference.sh
```

Inference results are saved as `saved_models/inference_task*.txt`, with logs in `logs/infer_task*.log`.

## Arguments

The data and output paths can be changed through environment variables:

```bash
GPU=0 \
SEED=0 \
COLDREC_DIR=./ColdRec \
INDEX_FILE=./Data/Session/index.csv \
SAVE_DIR=./saved_models \
LOG_DIR=./logs \
bash ttl_train.sh
```

Other training settings are defined at the beginning of `ttl_train.sh` and can be overridden in the same way.
