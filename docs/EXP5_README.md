# EXP-5: Reconstruction-Aware Receiver Segmentation

## Goal

The original Image DeepJSCC (M1) reconstructs RGB from channel symbols, and a segmentation
network trained on *clean* RGB predicts pipeline pixels. The original AWGN k=1024, 10-dB
pipeline IoU is only about 0.0607 (three-seed mean), compared with Semantic JSCC 0.6644.

This experiment tests a specific alternative explanation: **a domain mismatch between
reconstructed RGB and the clean-RGB-trained receiver segmenter**. It does not make a priori
claims that the adapted model will improve, or that Semantic JSCC will remain superior.

## Run from Windows PyCharm / PowerShell

From the repository root, with the existing project virtual environment:

~~~powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_semantic_protocol.py
.\.venv\Scripts\python.exe scripts/run_exp5.py --out results/exp5_adapted/run01
~~~

If \`run01\` already exists, choose \`run02\`. Output directories are intentionally not
overwritten. The script executes **new receiver-segmenter training**; do not confuse
this with the frozen-checkpoint evaluation in EXP-4.

The working tree must contain the original images/masks and audit manifest, Stage-4/5/6
checkpoints and per-seed evaluation CSVs, and the \`results/channel_audit/surrogate_*.npz\`
CIR banks. The script checks checkpoint hashes, dataset identities, original channel
profiles, train/test window separation, and uses the original fixed evaluation noise seed.

## Protocol

- Original M1 image encoder and decoder: **frozen**, no gradient updates.
- Receiver segmenter: initialized from the same-seed Clean U-Net M0, then **fine-tuned
  on reconstructed training RGB** with pipeline-label weighted CE + Dice loss.
- Same original split: 71 train, 23 validation, 24 held-out test frames.
- Seeds: 42, 43, 44; 24 epochs; batch 8; AdamW; LR 1e-4; weight decay 1e-4;
  foreground class weight 2.
- Train channel SNR: 10 dB, with new deterministic channel noise for each epoch.
- Checkpoint selection: maximum validation Pipeline IoU, earliest epoch on exact tie.
- Test SNRs: 0, 5, 10, 15, 20 dB; complex channel uses k=1024; test noise seed 29437.
- AWGN M1 receiver adaptation; separately Black-trained M1 receiver adaptation;
  test the latter on both Black nominal and Black late held-out channel windows.
- The adapted M1 uses **exactly the same Image DeepJSCC checkpoint** as the original
  M1. Only the downstream receiver-segmenter checkpoint differs.
- Original M1 and Semantic JSCC figures come from the previously completed,
  hashed Stage-5/6 evaluations under matching image IDs, channel profiles,
  SNR, k, and noise seed. The newly trained M1-Adapted is evaluated using the
  same \`PairedChannel\` implementation.

The test set is evaluated **only after** the validation-selected adapted checkpoint
is reloaded. Do not tune learning rate, epochs or model selection based on test results.

## Outputs

\`results/exp5_adapted/run01/\` contains:

- \`stage5/seed42..44/best.pt\`: AWGN-adapted receiver checkpoints.
- \`stage6/seed42..44/best.pt\`: Black-adapted receiver checkpoints.
- \`training_history.csv\`: per-epoch train loss and validation Pipeline IoU.
- \`comparison_by_seed.csv\`: original M1 / adapted M1 / P for matched per-seed conditions.
- \`comparison_seed_summary.csv\`: mean and sample SD over three training seeds.
- \`adapted_per_frame.csv\`: adapted receiver test metrics by held-out frame.
- \`iou_comparison.png\` and \`iou_comparison.pdf\`: SNR plots.
- \`EXP5_REPORT_KO.md\`: automatically generated Korean numerical summary.
- \`run.json\`: observed execution status.

The original EXP-0 through EXP-4 results are not modified.

## Interpretation

If M1-Adapted improves, the previous comparison was at least partly affected by
the receiver's exposure to clean-versus-reconstructed images. The gain does *not*
prove the entire difference was caused by domain shift. If Semantic JSCC remains
stronger against the adapted baseline, that is a stronger **pipeline-level**
comparison, but not an isolated causal effect of the Semantic Encoder. If the
adapted baseline equals or surpasses Semantic JSCC, report that result unchanged.

This is one SubPipe mission/24 held-out frames and a measured-CIR-derived baseband
surrogate, not a generalization or field-modem claim.
