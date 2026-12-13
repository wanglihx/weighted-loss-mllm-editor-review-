# Weighted-Loss Try for MLLM — Materials for Editor Review

This repository documents the correction, verification, and retraining of
the per-sample class-weighted loss for a generative MLLM classifier
(LLaVA-Med), carried out in response to Round 3, Comment 1 of the JMIR
revision. **It is provided for editor review only and is not part of the
published article.**

## 1. Background

In Round 2 we reported that a per-sample class-weighted loss, applied to
fine-tune a generative medical MLLM (LLaVA-Med) for Kellgren–Lawrence (KL)
grading of knee radiographs, caused training instability and invalid
outputs. In Round 3 the editor identified two implementation errors in our
weighted trainer (`a11-MLLM-weighted/llava_trainer_weighted.py` of the
original repository) and noted that the training script supplying class
labels was missing. We acknowledge both points; this repository contains
the corrected implementation and the retraining results.

## 2. What was wrong

1. **Scatter lacked the batch-row offset.** Expanded labels were scattered
   into a flat `[B*T]` buffer using indices without the `b*T` row offset,
   so the labels of all samples in a batch were written into the first
   row, leaving the other rows unsupervised.
2. **Image tokens were searched in the labels.** LLaVA preprocessing masks
   the `<image>` position in the labels to `IGNORE_INDEX`, so searching
   `labels == IMAGE_TOKEN_INDEX` always failed and no 576-patch expansion
   was applied, misaligning the answer labels with the logits.
3. **The class-label pipeline was missing.** No script in the repository
   supplied per-image KL grades to the trainer.

## 3. Corrections

`code/llava_trainer_weighted.py` fixes both errors:

- image-token positions are located in `input_ids` (where
  `IMAGE_TOKEN_INDEX` is preserved), and the one image position in the
  labels is expanded into 576 `IGNORE_INDEX` positions;
- expanded labels are scattered per batch row on a `[B, T]` tensor;
- the loss uses weighted token-mean reduction,
  `sum(w_b * CE_t * mask_t) / sum(w_b * mask_t)`, which reproduces the
  model's built-in loss exactly when all class weights equal 1;
- `code/train_weighted.py` reads the ground-truth KL grade from each image
  path (`<grade>/<file>.png`) and feeds it to the trainer as
  `class_labels`, raising an error if it is missing.

The previous (buggy) trainer is archived as
`code/llava_trainer_weighted_buggy.py` for comparison.

## 4. Verification

`code/verify_loss.py` provides two checks. It must be run in the same
conda environment used for all LLaVA-OA trainings, i.e.
`conda activate llava`, with `PYTHONPATH` pointing to the LLaVA
checkout whose `llava/train/llava_trainer.py` has been replaced by the
corrected trainer:

- **Part 1** (unit test, no model/GPU): the label expansion restores the
  KL-1 and KL-4 answers into their own rows after the 575-token shift,
  keeps all patch positions masked, and shows no cross-row mixing.
  8/8 checks passed (output archived in
  `verification/part1_unit_test.txt`).
- **Part 2** (regression check requested by the editor): on a real
  two-image batch (KL-1 + KL-4) with all class weights set to 1, the
  corrected trainer reproduces the model's built-in loss with relative
  error **0.000e+00**, and the paper's weight table demonstrably changes
  the loss (0.14920 → 0.15491). Output archived in
  `verification/part2_regression.txt`.

## 5. Retraining results

The four weighted-loss configurations were retrained with the corrected
trainer using exactly the previous hyperparameters. Full results are in
`retrain_results/` (`metrics_summary.md`, per-config loss traces, raw
evaluation outputs, and representative output samples; `training_curves.png`
shows the four loss curves).

In brief: three of the four configurations still collapse or produce
garbled output, and the only configuration with valid multi-class output
(config 3, macro-F1 59.6% on parseable outputs) shows truncated sentence
prefixes in 36.3% of outputs. Correct implementation therefore does not
resolve the instability, and the approach lacks a widely accepted standard
in the literature. For these reasons the weighted-loss experiment was
withdrawn from the manuscript (see the response letter, Comment 1).

## 6. Reproduction notes

- **Environment**: identical to the environment used for all LLaVA-OA
  trainings — the conda environment `llava` (`conda activate llava`);
  the trainer, the training script, and the verification script are all
  run in the LLaVA environment (`PYTHONPATH` pointing to the LLaVA
  checkout).
- The trainer is a drop-in replacement for `llava/train/llava_trainer.py`
  in a LLaVA (haotian-liu/LLaVA) checkout; `train_weighted.py` is a patched
  `train.py` supplying `class_labels`.
- Training data, images, and model weights are not included in this
  repository (size and licensing); they reside on the training platform
  used for this study. With the paths in `code/run_weighted.sh` pointed to
  those assets, the runs can be reproduced.
