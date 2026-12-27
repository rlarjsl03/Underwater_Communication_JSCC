"""Reproducibility and integrity tests for the SubPipe task path."""

import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
from scipy.io import savemat
import torch

from analysis.channel_profile import partition_recording, quantize_taps, time_metrics
from analysis.cir_metrics import calculate_delay_metrics, representative_taps
from analysis.task_results import build_results
from data_adapters.subpipe_segmentation import SubPipeSegmentation, audit_subpipe, read_mask_image, remap_mask
from data_adapters.splits import assign_splits
from data_adapters.uwa_channels import inspect_channel
from experiment.measured_replay import replay_passband
from experiment.task_runs import dataset_identity, digest, load_clean, read_yaml, train, write_yaml
from recommend.parameter_profiles import export_profiles, link_checks
from src.channels.surrogate import CIRBank, PairedChannel, sample_seed
from src.metrics import psnr_per_image, ssim_per_image
from src.models.task import CleanSegmentation, SemanticJSCC
from src.model import ConvDeepJSCC
from src.task_metrics import confusion_matrix, iou_summary, segmentation_loss


@pytest.fixture
def subpipe_fixture(tmp_path):
    root, out = tmp_path / "synthetic", tmp_path / "audit"
    rng = np.random.default_rng(8)
    for sequence in range(3):
        group = root / f"Chunk{sequence}"
        (group / "Cam0_images").mkdir(parents=True)
        (group / "Segmentation").mkdir()
        for index in range(2):
            stamp = str(100 * sequence + 10 + index)
            mask = np.zeros((32, 32), dtype=np.uint8)
            mask[5:22, 3 + index:14 + index] = 1
            mask[0, 0] = 255
            rgb = rng.integers(0, 50, size=(32, 32, 3), dtype=np.uint8)
            rgb[mask == 1] = [200, 140, 120]
            Image.fromarray(rgb).save(group / "Cam0_images" / f"{stamp}.png")
            Image.fromarray(mask).save(group / "Segmentation" / f"{stamp}_label.png")
        (group / "Depth.csv").write_text(f"image,timestamp, value (m)\nunused,{100 * sequence + 10},12.1\n",
                                         encoding="utf-8")
        (group / "Temperature.csv").write_text(f"timestamp,value (°C)\n{100 * sequence + 10},14.0\n",
                                               encoding="utf-8")
    result = audit_subpipe(root, out, background=[0], pipeline=[1, 0x800000], ignore_codes=[255], synthetic=True)
    return root, out, result


def test_subpipe_pair_labels_split_augmentation_and_provenance(subpipe_fixture, monkeypatch):
    root, audit, result = subpipe_fixture
    assert result["labelled"] == 6
    assert result["split"]["counts"] == {"train": 2, "val": 2, "test": 2}
    assert not (audit / "sample_rgb_mask_overlay.png").exists()
    spec = (root, audit / "split_manifest.csv", audit / "label_mapping.json")
    train_set = SubPipeSegmentation(*spec, "train", augment=True)
    val_set = SubPipeSegmentation(*spec, "val", augment=True)
    reference_train = SubPipeSegmentation(*spec, "train", augment=False)
    reference_val = SubPipeSegmentation(*spec, "val", augment=False)
    monkeypatch.setattr(torch, "rand", lambda _: torch.tensor(0.))
    assert torch.equal(train_set[0]["mask"], reference_train[0]["mask"].flip(-1))
    assert torch.equal(val_set[0]["image"], reference_val[0]["image"])
    assert set(train_set[0]["mask"].unique().tolist()) == {0, 1, 255}
    with (audit / "environment_profile.csv").open(encoding="utf-8") as handle:
        env = {row["name"]: row for row in csv.DictReader(handle)}
    for name in ("turbidity", "salinity", "water_temperature"):
        assert env[name]["provenance"] == "UNAVAILABLE"
        assert env[name]["missing_rate"] == "1.0"
    assert env["turbidity"]["unit"] == "NTU"
    assert env["auv_depth"]["source_provenance"] == "SYNTHETIC"
    assert env["Temperature.value"]["unit"] == "°C"
    assert env["Temperature.value"]["provenance"] == "SYNTHETIC"


def test_actual_rgb_mask_color_code_and_invalid_label():
    mask = Image.fromarray(np.array([[[0, 0, 0], [128, 0, 0]]], dtype=np.uint8))
    mapped = remap_mask(read_mask_image(mask), {0: 0, 0x800000: 1})
    assert mapped.tolist() == [[0, 1]]
    with pytest.raises(ValueError, match="unmapped"):
        remap_mask(read_mask_image(mask), {0: 0, 1: 1})


def test_split_excludes_boundary_and_duplicate_images():
    def frame(group, time, key):
        return {"group": group, "label": "present", "timestamp_s": time,
                "image_sha256": key, "image_pixels_sha256": f"pixel-{key}"}
    rows = [frame("Chunk0", 0, "same"), frame("Chunk0", 40, "unique"),
            frame("Chunk1", 99, "near"), frame("Chunk1", 90, "val"),
            frame("Chunk2", 100, "same")]
    split = assign_splits(rows, gap_s=5)
    assert split["status"] == "READY"
    assert rows[0]["exclude_reason"] == "cross_split_duplicate_image"
    assert rows[2]["exclude_reason"] == "cross_split_time_boundary"


def test_two_tap_rms_delay_and_empty_noise_floor():
    h = np.zeros((16, 1, 16), dtype=np.complex64)
    h[:, 0, [2, 6]] = 1.
    result = calculate_delay_metrics(h, 1000.)
    assert result.delay_s[6] == pytest.approx(.006)
    assert result.rms_delay_spread_s[0, 0] == pytest.approx(.002)
    assert result.maximum_significant_delay_s[0, 0] == pytest.approx(.004)
    _, delays, diagnostic = quantize_taps(h, 1000., 1000.)
    assert delays.tolist() == [0, 4]
    assert diagnostic["pdp_rms_delay_s"] == pytest.approx(.002)
    for uniform_power in (0., .1):
        empty = np.full_like(h, uniform_power)
        null = calculate_delay_metrics(empty, 1000.)
        assert not null.valid.any() and not null.significant_tap_count.any()
        assert np.isnan(null.rms_delay_spread_s).all()
    assert representative_taps(np.zeros_like(h), 1000.) == []


def test_doppler_sampling_and_disjoint_windows():
    fs = 100
    t = np.arange(1000) / fs
    tone = np.exp(2j * np.pi * 7 * t)[:, None, None]
    result, spectrum, _ = time_metrics(tone, fs)
    assert result["centroid_hz"] == pytest.approx(7, abs=.1)
    assert result["spread_rms_hz"] < result["frequency_resolution_hz"]
    assert result["nyquist_hz"] == 50
    assert result["coherence_censored"]
    assert time_metrics(tone[:1], fs)[0]["status"] == "NOT_AVAILABLE"
    intervals = list(partition_recording(len(t), fs).values())
    assert len(intervals) == 4
    assert all(next_start - end >= fs for (_, end), (next_start, _) in zip(intervals, intervals[1:]))


def test_mat_v5_loader_and_replay_input_guards(tmp_path):
    path = tmp_path / "synthetic_channel.mat"
    matrix = np.zeros((16, 1, 200), dtype=np.complex128)
    matrix[0] = 1.
    savemat(path, {"h_hat": matrix, "version": 1.,
                   "params": {"fs_delay": 4000., "fs_time": 50., "fc": 3000.}})
    info = inspect_channel(path)
    assert info["h_hat_shape_loaded"] == [200, 1, 16]
    with pytest.raises(ValueError, match="real passband"):
        replay_passband(np.ones(1024, dtype=complex), 12000, path, measured_bandwidth_hz=1500.)
    band = np.cos(2 * np.pi * .25 * np.arange(1200))
    with pytest.raises(ValueError, match="Nyquist"):
        replay_passband(band, 6000, path, measured_bandwidth_hz=1500.)
    with pytest.raises(ValueError, match="fit the channel record"):
        replay_passband(band, 12000, path, measured_bandwidth_hz=1500., start_index=20_000)
    with pytest.raises(ValueError, match="spectral power"):
        replay_passband(np.cos(2 * np.pi * .1 * np.arange(1200)), 12000, path, measured_bandwidth_hz=1500.)
    results = replay_passband(band, 12000, path, measured_bandwidth_hz=1500., start_index=10)
    assert results.passband_received.ndim == 2
    assert results.diagnostics["status"] == "EXPERIMENTAL / NOT VALIDATED"


def test_physical_profile_guardrail_and_missing_measured_outputs(tmp_path):
    result = link_checks(k=1024, symbol_rate=4000., carrier=18000.,
                         measured_bandwidth=3000., passband_sample_rate=37000., rolloff=.25,
                         guard_symbols=2, max_significant_delay_s=.001, coherence_s=.08, record_window_s=.1)
    assert not result["candidate_fits"]
    assert not result["band_fits"] and not result["sample_rate_fits"]
    assert not result["guard_fits"] and not result["record_window_fits"]
    target = tmp_path / "unavailable"
    result = subprocess.run([sys.executable, "scripts/analyze_channel.py", "--channel", str(tmp_path / "missing.mat"),
                             "--out", str(target)], capture_output=True, text=True, check=False)
    assert result.returncode == 2 and "UWA channel file does not exist" in result.stderr
    assert not target.exists()
    with pytest.raises(ValueError, match="Measured|measured"):
        export_profiles({"status": "NOT_AVAILABLE"}, tmp_path / "missing.json", target / "measured_nominal.yaml")
    assert not target.exists()
    assert build_results(tmp_path)["status"] == "NOT_AVAILABLE"
    assert not (tmp_path / "experiment_matrix.csv").exists()


@pytest.mark.parametrize("k,batch_count", [(512, 1), (1024, 2), (2048, 1)])
def test_cross_model_power_shapes_differentiable_codec(k, batch_count):
    torch.set_num_threads(2)
    image = torch.rand(batch_count, 3, 128, 128)
    target = torch.randint(0, 2, (batch_count, 128, 128))
    m1, proposed = ConvDeepJSCC(k), SemanticJSCC(k)
    profile = {"kind": "awgn"}
    channel = PairedChannel(profile)
    identifiers = list(map(str, range(batch_count)))
    noise_samples = []
    for model in (m1, proposed):
        z = model.encode(image)
        assert z.shape == (batch_count, k) and z.is_complex()
        assert torch.allclose(z.abs().square().mean(1), torch.ones(batch_count), atol=2e-6)
        y = channel(z, snr_db=10, identifiers=identifiers, seed=832)
        noise = (y - z).detach()
        assert torch.allclose(noise.abs().square().mean(1), torch.full((batch_count,), .1), atol=2e-6)
        noise_samples.append(noise)
        logits = model.decode(y)
        if model is proposed:
            assert logits.shape == (batch_count, 2, 128, 128)
            z.retain_grad()
            segmentation_loss(logits, target).backward()
            assert z.grad.abs().sum() > 0
            assert proposed.encoder.half_scale[0].weight.grad.abs().sum() > 0
            assert proposed.encoder.pack_half[1].weight.grad.abs().sum() > 0
            assert proposed.codec.analysis[0].weight.grad.abs().sum() > 0
            assert proposed.codec.synthesis[0].weight.grad.abs().sum() > 0
            assert proposed.head.to_quarter.weight.grad.abs().sum() > 0
            assert proposed.head.unpack_half[0].weight.grad.abs().sum() > 0
        else:
            assert logits.shape == image.shape
    assert torch.allclose(*noise_samples, atol=2e-6, rtol=0)
    with pytest.raises(ValueError):
        ConvDeepJSCC(256)


def test_measured_tap_gradient_and_noise_seeds_are_paired_by_id(tmp_path):
    main_tap = torch.complex(torch.linspace(1., 2., 100), torch.zeros(100))
    taps = torch.stack((main_tap, torch.full_like(main_tap, .25 + .1j)), dim=1)
    delays = [0, 2]
    bank = CIRBank(taps, delays, 50., 1000.)
    z = torch.ones(3, 512, dtype=torch.complex64, requires_grad=True)
    wave = bank(z, [3, 4, 5])
    starts = bank.packet_start_indices(512, [3, 4, 5])
    assert torch.equal(wave[:, 0], taps[starts, 0])
    assert starts[::-1] == bank.packet_start_indices(512, [5, 4, 3])
    assert all(start + 26 < len(taps) for start in starts)
    assert not torch.equal(wave[0], wave[2])
    wave.real.mean().backward()
    assert z.grad.abs().sum() > 0
    channel = PairedChannel({"kind": "awgn"})
    a = channel(z.detach(), snr_db=10, identifiers=["a", "b", "c"], seed=42)
    b = channel(z.detach(), snr_db=10, identifiers=["c", "b", "a"], seed=42)
    assert torch.equal(a, b.flip(0))
    with pytest.raises(ValueError, match="time window"):
        bank(torch.ones(1, 4096, dtype=torch.complex64), [1])

    fixture = tmp_path / "synthetic_taps.npz"
    np.savez(fixture, taps=taps.numpy(), delays=delays, fs_time=50., symbol_rate=1000.)
    surrogate = PairedChannel({"kind": "measured_surrogate", "provenance": "SYNTHETIC",
                               "bank_path": fixture, "bank_sha256": digest(fixture), "symbol_rate_sps": 1000.})
    identifiers = ["a", "b", "c"]
    path_seeds = [sample_seed(42, name, "propagation") for name in identifiers]
    patterns = (z.detach(), z.detach() * torch.tensor([1, 1j, -1, -1j]).repeat(128))
    normalized_noise = []
    for transmitted in patterns:
        filtered = bank(transmitted, path_seeds)
        received = surrogate(transmitted, snr_db=10, identifiers=identifiers, seed=42)
        noise = received - filtered
        signal_power = filtered.abs().square().mean(1, keepdim=True)
        noise_power = noise.abs().square().mean(1, keepdim=True)
        assert torch.allclose(signal_power / noise_power, torch.full_like(noise_power, 10.), atol=1e-5)
        normalized_noise.append(noise / noise_power.sqrt())
    assert torch.allclose(*normalized_noise, atol=2e-6, rtol=0)


def test_segmentation_and_image_metrics_ignore_and_empty_class():
    target = torch.tensor([1, 1, 0, 255])
    prediction = torch.tensor([1, 0, 0, -7])
    result = iou_summary(confusion_matrix(prediction, target))
    assert result["pipeline_iou"] == pytest.approx(.5)
    assert result["miou"] == pytest.approx(.5)
    assert iou_summary(confusion_matrix(torch.zeros(1), torch.zeros(1)))["pipeline_iou"] is None
    assert iou_summary(confusion_matrix(torch.zeros(1), torch.full((1,), 255)))["miou"] is None
    with pytest.raises(ValueError):
        confusion_matrix(torch.zeros(1), torch.full((1,), 4))
    a = torch.full((1, 3, 16, 16), .5)
    assert psnr_per_image(a, a + .1).item() == pytest.approx(20., abs=.01)
    assert ssim_per_image(a, a).item() == pytest.approx(1.)


def test_cpu_train_best_checkpoint_and_reload(subpipe_fixture, tmp_path):
    root, audit, _ = subpipe_fixture
    data = {"root": str(root), "manifest": str(audit / "split_manifest.csv"), "augment": True,
            "label_mapping": str(audit / "label_mapping.json"), "type": "SYNTHETIC_TEST"}
    config = {"dataset": data, "seed": 42, "device": "cpu", "cpu_threads": 2,
              "batch_size": 2, "epochs": 1, "learning_rate": .001, "one_batch_overfit": {"steps": 1},
              "task_architecture": "unet"}
    runs = tmp_path / "stage4"
    seed_dir = runs / "seed42"
    path = seed_dir / "clean"
    train(config, "clean", path)
    assert json.loads((path / "run.json").read_text())["exit_code"] == 0
    parent = path / "best.pt"
    restored = load_clean(parent, dataset_identity(data), torch.device("cpu"))
    assert isinstance(restored, CleanSegmentation)
    assert restored(torch.zeros(1, 3, 128, 128)).shape == (1, 2, 128, 128)
    for kind in ("image", "semantic"):
        jscc = {**config, "clean_checkpoint": str(parent), "train_snr_db": 10., "k": 512,
                "train_channel": "configs/baseline_awgn.yaml", "test_snr_db": [10.],
                "evaluation_noise_seed": 29437}
        train(jscc, kind, seed_dir / kind)
        state = torch.load(seed_dir / kind / "best.pt", weights_only=True)
        assert state["dataset"] == dataset_identity(data) and state["k"] == 512
        assert state["kind"] == kind
    with pytest.raises(FileExistsError):
        train(config, "clean", path)
    stage4 = [sys.executable, "scripts/evaluate_stage4.py", "--runs", str(runs), "--seeds", "42"]
    probe = subprocess.run(stage4, capture_output=True, text=True, check=False)
    assert probe.returncode == 0, probe.stderr
    with (runs / "evaluation/metrics.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["model"] for row in rows] == ["clean", "image"]
    assert all(row["dataset_type"] == "SYNTHETIC_TEST" and int(row["images"]) == 2 for row in rows)
    assert (runs / "evaluation/heldout_baseline_examples.png").is_file()

    pair_out = tmp_path / "paired_awgn"
    pair_config = tmp_path / "paired_awgn.yaml"
    paired = {**jscc, "evaluation_output": str(pair_out), "evaluation": {
        "checkpoints": [{"training": "awgn", "model": kind, "path": str(seed_dir / kind / "best.pt")}
                        for kind in ("image", "semantic")],
        "conditions": {"awgn": jscc["train_channel"]}}}
    write_yaml(pair_config, paired)
    evaluation = subprocess.run([sys.executable, "scripts/evaluate.py", "--config", str(pair_config)],
                                capture_output=True, text=True, check=False)
    assert evaluation.returncode == 0, evaluation.stderr
    with (pair_out / "per_frame.csv").open(encoding="utf-8", newline="") as handle:
        frames = list(csv.DictReader(handle))
    assert {row["noise_seed"] for row in frames} == {"29437"}
    assert {row["dataset_type"] for row in frames} == {"SYNTHETIC_TEST"}
    assert [row["sample_id"] for row in frames if row["model"] == "image"] == [
        row["sample_id"] for row in frames if row["model"] == "semantic"]
    assert len(frames) == 4

    saved = seed_dir / "image/config_resolved.yaml"
    wrong_parent = read_yaml(saved)
    wrong_parent["clean_checkpoint"] = str(tmp_path / "different/best.pt")
    write_yaml(saved, wrong_parent)
    rejected = subprocess.run([*stage4, "--out", str(tmp_path / "wrong_parent")],
                              capture_output=True, text=True, check=False)
    assert rejected.returncode != 0 and "its own Stage 4 M0 checkpoint" in rejected.stderr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable in this PyTorch environment")
def test_cuda_semantic_gradient():
    model = SemanticJSCC(512).cuda()
    channel = PairedChannel({"kind": "awgn"}).cuda()
    images = torch.rand(1, 3, 128, 128, device="cuda")
    logits = model(images, lambda z: channel(z, snr_db=10, identifiers=["one"], seed=42))
    logits.square().mean().backward()
    assert model.codec.analysis[0].weight.grad.is_cuda
