#!/bin/bash
# ========================================================================
# JMIR 12-11 revision: corrected weighted-loss retrain (config 1)
#   LLaVA-Med-LoRA5778  (base 001-LLaVA-Med, official clip-336 tower)
# Identical hyperparameters to the previous finetune_weighted.sh run.
# The ONLY change is the corrected llava_trainer_weighted.py, which has
# been installed at /root/autodl-tmp/LLaVA/llava/train/llava_trainer.py
# ========================================================================

source ~/miniconda3/etc/profile.d/conda.sh
conda activate llava

CUDA_DEVICES='0'
CUDA='0'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH=/root/autodl-tmp/LLaVA:$PYTHONPATH

export WANDB_MODE=offline
export WANDB_DIR="/root/autodl-fs/LLaVA-Med-LoRA5778-loss-v2/wandb"
export WANDB_CACHE_DIR="/root/autodl-fs/LLaVA-Med-LoRA5778-loss-v2/wandb_cache"
export WANDB_CONFIG_DIR="/root/autodl-fs/LLaVA-Med-LoRA5778-loss-v2/wandb_config"

MODEL_PATH="/root/autodl-fs/001-LLaVA-Med"
VISION_TOWER="/root/autodl-fs/models/clip-vit-large-patch14-336"
DATA_PATH="/root/autodl-tmp/JMIR-12-11/LLaVA-OA/5-dataset/grading_dataset5778.json"
IMAGE_FOLDER="/root/autodl-tmp/kneeKL299/train"
OUTPUT_DIR="/root/autodl-fs/LLaVA-Med-LoRA5778-loss-v2"

echo "=========================================="
echo "Corrected weighted-loss training (v2)"
echo "model:  $MODEL_PATH"
echo "tower:  $VISION_TOWER"
echo "output: $OUTPUT_DIR"
echo "=========================================="

CUDA_VISIBLE_DEVICES=$CUDA_DEVICES WANDB_MODE=offline deepspeed --include localhost:$CUDA \
    "$SCRIPT_DIR/train_weighted.py" \
    --lora_enable True \
    --lora_r 128 \
    --lora_alpha 256 \
    --mm_projector_lr 2e-5 \
    --deepspeed "$SCRIPT_DIR/zero3.json" \
    --model_name_or_path "$MODEL_PATH" \
    --version v1 \
    --data_path "$DATA_PATH" \
    --image_folder "$IMAGE_FOLDER" \
    --vision_tower "$VISION_TOWER" \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --group_by_modality_length True \
    --bf16 True \
    --output_dir "$OUTPUT_DIR" \
    --num_train_epochs 3 \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 50000 \
    --save_total_limit 1 \
    --learning_rate 2e-4 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to wandb

echo "=========================================="
echo "Training finished. Output: $OUTPUT_DIR"
echo "=========================================="
