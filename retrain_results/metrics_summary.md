# Retrain Results — Corrected Weighted Loss (JMIR revision, Round 3)

All four weighted-loss LoRA configurations were retrained with the corrected
trainer using the exact hyperparameters of the previous (buggy) runs
(3 epochs, batch size 16, learning rate 2e-4, LoRA r=128 / alpha=256,
DeepSpeed ZeRO-3, bf16, max length 2048). The only change is the corrected
`llava_trainer_weighted.py`. Evaluation used the same pipeline as the
manuscript (test set of 1656 images, greedy decoding at temperature 0.01).

## Summary

| Config | Base model | Vision tower | Training loss (start → end) | Parseable output | Behavior on test set |
|---|---|---|---|---|---|
| 1. LLaVA-Med-LoRA5778 | 001 (official tower, official MLP) | clip-vit-large-patch14-336 | 0.176 → 0.033 | 1656/1656 (100%) | collapses: predicts Grade 0 for every image |
| 2. LLaVA-Med-CLIPOA-LoRA5778 | 002 (CLIP-OA tower, official MLP) | origin3/epoch_6 (CLIP-OA) | 0.188 → 2.860 | 0/1656 (0%) | garbled, repetitive generation |
| 3. LLaVA-Med-CLIPOA-MLP5778-LoRA5778 | 008 (CLIP-OA tower, MLP trained on 5778 images) | origin3/epoch_6 (CLIP-OA) | 0.001 → 0.009 | 1055/1656 (63.7%) | valid multi-class output; 36.3% of outputs have truncated prefixes |
| 4. LLaVA-Med-MLP5778-LoRA5778 | 15 (official tower, MLP trained on 5778 images) | clip-vit-large-patch14-336 | 0.026 → 2.042 | 0/1656 (0%) | garbled, repetitive generation |

For config 3 (the only configuration with valid output): macro-F1 59.6%
on parseable outputs; KL-4 recall 100%, F1 92.0%; the remaining 36.3% of
outputs lose the sentence prefix (e.g. starting directly from
"a radiographic features of ..." without "The most likely ... Grade N"),
which shows that weighting also destabilizes the answer format even where
classification itself succeeds.

## Conclusion drawn from these runs

Even with a verified-correct implementation, per-sample class-weighted
loss on a generative MLLM classifier is highly sensitive to the quality
of vision–language alignment in the base model: three of four
configurations collapse or produce garbled output, and the only
successful configuration still shows unstable output formatting. Because
no widely accepted standard for this approach exists in the literature,
the experiment was withdrawn from the manuscript.

## Files

- `training_curves.png` — training loss curves of the four corrected runs
  (one panel per configuration).
- `configN_*/loss_trace.csv` — full per-step (epoch, loss) trace.
- `configN_*/eval_output.json` — raw evaluation output on the 1656-image
  test set (fields: true_grade, predicted_output).
- `configN_*/output_samples.txt` — summarized behavior and representative
  outputs.
