from pathlib import Path

from streamlit.testing.v1 import AppTest

from analysis.task_results import manuscript_observations
from data_adapters.subpipe_segmentation import json_file, write_csv


APP = Path(__file__).resolve().parents[1] / "app.py"


def _observation(k=1024, iou=.4, dataset_type="SUBPIPE_RANGE_SAMPLE", manifest="same"):
    return {"dataset_type": dataset_type, "test_manifest_sha256": manifest, "task_architecture": "unet",
            "training": "awgn", "evaluation_channel": "awgn", "channel_provenance": "CONTROLLED",
            "model": "semantic", "k": k, "train_seed": 42, "test_snr_db": 10, "pipeline_iou": iou, "miou": .6}


def test_streamlit_app_initial_screen_has_no_exception():
    app = AppTest.from_file(APP).run(timeout=20)
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Dataset Explorer", "Acoustic Channel Analyzer", "Parameter Recommendation",
                                              "JSCC Experiment Planner", "Results Dashboard"]
    metrics = {item.label: int(item.value) for item in app.metric if item.label.startswith("Planned")}
    assert metrics == {"Planned evaluation conditions": 30, "Planned JSCC training runs": 6}
    downloads = {item.proto.label for item in app.get("download_button")}
    assert {"Export matrix CSV", "Export matrix YAML"} <= downloads


def test_reviewed_result_replaces_duplicate_budget_and_preserves_compatible_sweep(tmp_path):
    archive = tmp_path / "exp1/unet"
    reviewed = tmp_path / "stage5/comparison"
    archive.mkdir(parents=True)
    reviewed.mkdir(parents=True)
    write_csv(archive / "metrics.csv", [_observation(iou=.1), _observation(k=512),
                                        _observation(k=2048, manifest="different")])
    write_csv(reviewed / "metrics.csv", [_observation(iou=.7)])
    json_file(reviewed / "run.json", {"status": "DONE", "exit_code": 0})
    rows = manuscript_observations(tmp_path, "exp1")
    assert {(row["k"], row["pipeline_iou"]) for row in rows} == {(1024, .7), (512, .4)}


def test_streamlit_fixture_only_has_no_observed_results(tmp_path):
    out = tmp_path / "exp1/unet"
    out.mkdir(parents=True)
    write_csv(out / "metrics.csv", [_observation(dataset_type="SYNTHETIC_TEST")])
    app = AppTest.from_file(APP).run(timeout=20)
    app.sidebar.text_input(key="research_results_root").set_value(str(tmp_path)).run(timeout=20)
    assert not app.exception
    assert any(item.value == "실제 결과 없음" for item in app.info)
    assert "Download figure PDF" not in {item.proto.label for item in app.get("download_button")}

