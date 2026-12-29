import pytest
import torch

from analysis.synthetic_turbidity import LEVELS, TurbidityDataset, degrade_rgb
from analysis.turbidity_results import CONTEXT_FIELDS, paired_comparisons, seed_summary


def test_original_turbidity_level_is_exact_identity():
    image = torch.linspace(0.0, 1.0, 18).reshape(3, 2, 3)
    assert degrade_rgb(image, "L0") is image


@pytest.mark.parametrize("level, transmittance", [("L1", 0.85), ("L2", 0.70), ("L3", 0.55)])
def test_fixed_rgb_blend_and_contrast(level, transmittance):
    image = torch.tensor([[[0.0, 1.0]]] * 3, dtype=torch.float64)
    backscatter = torch.tensor([0.15, 0.45, 0.55], dtype=image.dtype)
    result = degrade_rgb(image, level)
    torch.testing.assert_close(result[:, 0, 0], (1 - transmittance) * backscatter)
    torch.testing.assert_close(result[:, 0, 1] - result[:, 0, 0], torch.full_like(backscatter, transmittance))
    assert result.dtype == image.dtype and bool(((0 <= result) & (result <= 1)).all())


def test_wrapper_preserves_ids_and_masks_and_is_deterministic():
    mask = torch.tensor([[0, 1, 255]])
    samples = [{"image": torch.full((3, 1, 3), 0.8), "mask": mask, "sample_id": f"Chunk2/{i}"}
               for i in range(2)]
    for level in LEVELS:
        wrapped = TurbidityDataset(samples, level)
        assert len(wrapped) == 2
        for i in range(len(wrapped)):
            assert wrapped[i]["sample_id"] == samples[i]["sample_id"]
            assert wrapped[i]["mask"] is mask
            assert torch.equal(wrapped[i]["image"], wrapped[i]["image"])
            assert torch.equal(samples[i]["image"], torch.full((3, 1, 3), 0.8))


def test_reject_invalid_level_and_augmented_dataset():
    with pytest.raises(ValueError, match="unknown synthetic turbidity level"):
        degrade_rgb(torch.zeros(3, 2, 2), "L4")
    with pytest.raises(ValueError, match="augmentation disabled"):
        TurbidityDataset(type("AugmentedDataset", (), {"augment": True})(), "L1")


def test_paired_drops_retention_and_sample_sd():
    values = {"image": [(0, 0.125), (0.25, 0.125)], "semantic": [(0.5, 0.375), (0.75, 0.875)]}
    rows = []
    for kind, seed_values in values.items():
        for seed, (original, degraded) in zip([42, 43], seed_values):
            for level, iou in [("L0", original), ("L1", degraded)]:
                rows.append({**dict.fromkeys(CONTEXT_FIELDS), "experiment": "EXP-4A", "model": kind,
                             "level": level, "train_seed": seed, "pipeline_iou": iou, "miou": 0.5})
    comparisons = list(paired_comparisons(rows))
    assert comparisons[1]["pipeline_iou_retention"] is None
    assert comparisons[1]["near_zero_baseline"]
    assert comparisons[1]["pipeline_iou_drop"] == -0.125
    summary = {(r["model"], r["level"]): r for r in seed_summary(comparisons)}
    assert summary["image", "L1"]["pipeline_iou_retention_seed_count"] == 1
    semantic = summary["semantic", "L1"]
    assert semantic["pipeline_iou_drop_mean"] == 0
    assert semantic["pipeline_iou_drop_std"] == pytest.approx(0.125 * 2**0.5)
    assert semantic["semantic_minus_image_iou_mean"] == 0.5
