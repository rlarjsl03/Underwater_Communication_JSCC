# EXP-4 manuscript text

## Methods

We evaluated additional optical degradation on the 24 held-out RGB frames and corresponding binary pipeline masks from SubPipeMini Chunk2. The reference images were captured underwater. We applied a spatially uniform blend to the normalized 128 × 128 RGB input, $I' = \mathrm{clip}(tI + (1-t)A, 0, 1)$, with fixed $A=(0.15, 0.45, 0.55)$ and dimensionless transmittance $t\in\{1.00,0.85,0.70,0.55\}$ (L0–L3). The blend was the sole optical perturbation, and L0 preserved the input tensor exactly. All levels used the same frames and masks.

We reused the checkpoints trained with seeds 42–44 for the direct segmentation reference (M0), the reconstruction-oriented Image DeepJSCC with a frozen segmenter (M1), and the task-oriented Semantic JSCC (P). M1 and P transmitted 1,024 complex symbols per frame with unit mean transmit symbol power and 10 dB receive-side SNR. We evaluated the AWGN-trained checkpoints under AWGN and the Black-surrogate-trained checkpoints on the nominal and late holdouts of the same Black channel-impulse-response recording. The evaluator used a common seed of 29437 and matched the per-frame channel draw and standardized noise across transmission models and optical levels within each channel. M0 bypassed the acoustic link. We pooled pixel confusion counts across the 24 frames for each training seed before calculating pipeline IoU and two-class mIoU. Reported variation is the sample standard deviation over the three training seeds. The original-image condition reproduced the archived per-seed metrics and frame-level confusion counts.

## Results

The untransmitted M0 reference reached a pipeline IoU of 0.6731 at L0 and 0.6336 at L3. P maintained higher pipeline IoU than M1 in all 36 paired seed–channel–level comparisons. Under AWGN, P decreased from 0.6644 to 0.5464 as degradation increased from L0 to L3. Under the Black nominal holdout it decreased from 0.4589 to 0.3749. At L3, the paired advantages of P over M1 were $0.4695\pm0.0543$ under AWGN and $0.3091\pm0.0342$ under Black nominal. M1's mean L3 drop was smaller in each channel, with original-image IoUs of 0.0471–0.0768. Under AWGN its mean rose from 0.0607 to 0.0768. Small drops and retention ratios for these low starting scores should be read alongside the absolute IoU.

Applying the same Black-trained checkpoints to the late holdout reduced P's mean absolute IoU at every optical level. The nominal-to-late gap was 0.1658 at L0 and 0.0894 at L3. Within the late holdout, P scored 0.2931 at L0, 0.3021 at L1, 0.3001 at L2, and 0.2854 at L3. The optical response within this channel holdout was nonmonotonic, and the gap between holdouts varied with the degradation level. M1's late mean was lower than nominal at L0–L2 and 0.0023 higher at L3. The AWGN and Black nominal results combine different training and evaluation conditions. Isolating the effect of the evaluation channel would require applying the same checkpoints across those conditions.

## Limitations

The optical stress is an uncalibrated RGB blend with spatially uniform transmittance and a fixed backscatter color. Its levels have no correspondence to measured NTU or suspended-particle concentration. The acoustic scope is a complex-baseband surrogate derived from a separate Black CIR recording. Field generalization and end-to-end passband performance require additional validation. All 24 frames come from one mission. The standard deviations describe variability across the three checkpoints, and quantifying uncertainty across missions would require independent missions.

## Figure captions

**Figure 1. Pipeline segmentation under synthetic optical degradation.** Pipeline IoU versus optical level and dimensionless transmittance for the AWGN, Black nominal, and Black late conditions. M0 is the untransmitted RGB reference in the AWGN panel. M1 and P use 1,024 complex channel uses per frame and 10 dB receive-side SNR. Markers and error bars show the mean and sample standard deviation over three training seeds, respectively. Each seed uses the same 24 held-out SubPipeMini frames. [Figure 1 PDF](figure_turbidity_vs_iou.pdf)

**Figure 2. Pipeline IoU drop relative to the original underwater image.** Each drop is calculated per seed as $\operatorname{IoU}(\mathrm{L0})-\operatorname{IoU}(\mathrm{Ln})$. Negative drops denote increases in IoU. Error bars show the sample standard deviation of the paired drops over three training seeds. Read the drops alongside the original and degraded IoUs in Figure 1, especially for M1 with low original-image scores. [Figure 2 PDF](figure_turbidity_robustness.pdf)

**Supplementary example. Original and optically degraded test images.** Each row shows a held-out SubPipeMini frame at L0–L3 and its common pipeline mask. The first, 13th, and last frame in the test order are displayed. [Example PNG](turbidity_visual_examples.png)

## Supporting results

The seed summary contains pipeline IoU, mIoU, paired IoU drops, retention ratios and P−M1 differences. Retention is averaged over the seed-level ratios with nonzero L0 denominators. [Seed summary CSV](turbidity_seed_summary.csv) · [L0 check CSV](l0_reproduction.csv)
