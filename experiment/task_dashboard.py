"""Streamlit views for the SubPipe and Black artifacts."""

from itertools import product
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from analysis.task_results import MODEL, TESTING, manuscript_observations


def _source_frame(audit, record):
    profile = audit / "subpipe_profile.csv"
    if not profile.is_file() or record["type"] == "SYNTHETIC_TEST":
        return
    with st.expander("Browse RGB, mask and telemetry"):
        if not st.checkbox("Load a source frame", key="browse_subpipe_frame"):
            return
        rows = pd.read_csv(profile, dtype={"sample_id": str}).dropna(subset=["image", "label"]).set_index("sample_id")
        if rows.empty:
            st.info("일치하는 원본 영상과 마스크 없음")
            return
        default = Path(record["root"])
        if not default.is_dir() and record["type"] == "SUBPIPE_RANGE_SAMPLE":
            default = Path("data/SubPipe-sample")
        root = Path(st.text_input("Local SubPipe directory", str(default), key="subpipe_frame_root")).resolve()
        sample = st.selectbox("Sample ID", rows.index.tolist(), key="subpipe_frame_id")
        row = rows.loc[sample]
        paths = [(root / row[field]).resolve() for field in ("image", "label")]
        if not all(path.is_relative_to(root) and path.is_file() for path in paths):
            st.info("선택한 원본 파일을 읽을 수 없습니다. 감사 기록과 로컬 데이터 경로를 확인하세요.")
            return
        rgb, mask = st.columns(2)
        rgb.image(str(paths[0]), caption=f"{row['width']} × {row['height']} RGB · {int(row['image_bytes']):,} B",
                  width="stretch")
        mask.image(str(paths[1]), caption=f"Ground truth · {row['pipeline_ratio']:.2%} pipeline pixels", width="stretch")
        st.caption(f"{row['chunk']} · {row['group']} · {row['split']}")
        if pd.notna(row.get("sensor_matches")):
            st.json(json.loads(row["sensor_matches"]), expanded=False)


def _data(root):
    folder = root / "data_audit"
    reviewed = folder / "stage2"
    if (reviewed / "data_audit.json").is_file():
        folder = reviewed
    audit = folder / "data_audit.json"
    if not audit.is_file():
        st.info("실제 SubPipe 감사 결과 없음")
        return
    record = json.loads(audit.read_text(encoding="utf-8"))
    st.caption(f"{record['type']} · {record['labelled']} paired RGB and label files")
    st.json(record["split"], expanded=False)
    overlay = folder / "sample_rgb_mask_overlay.png"
    if overlay.is_file() and record["type"] != "SYNTHETIC_TEST":
        st.image(str(overlay), caption=record["overlay_sample"], width="stretch")
    _source_frame(folder, record)
    for label, filename in (("Frames and labels", "subpipe_profile.csv"),
                            ("Environment and telemetry", "environment_profile.csv"),
                            ("Message representation and airtime", "message_budget.csv"),
                            ("Telemetry matching and source cadence", "telemetry_alignment.csv"),
                            ("Split leakage checks", "split_leakage_checks.csv"),
                            ("Published SubPipe RGB–label coverage", "archive_full_coverage.csv")):
        path = folder / filename
        if path.exists():
            with st.expander(label):
                frame = pd.read_csv(path)
                st.dataframe(frame, width="stretch", hide_index=True)
                st.download_button(f"Download {filename}", path.read_bytes(), filename, "text/csv")


def _channel(root):
    folder = root / "channel_audit"
    reviewed = folder / "stage3"
    if (reviewed / "channel_profile.json").is_file():
        folder = reviewed
    profile = folder / "channel_profile.json"
    if not profile.is_file():
        st.info("실제 채널 분석 결과 없음. scripts/analyze_channel.py로 파일을 분석하세요.")
        return
    payload = json.loads(profile.read_text(encoding="utf-8"))
    if payload.get("status") != "MEASURED":
        st.info("실제 채널 분석 결과 없음")
        return
    ch, delay = payload["channel"], payload["delay"]
    st.write(f"{ch['codename']} · {payload['status']} · receiver {ch['selected_receiver']}")
    left, middle, right, band = st.columns(4)
    left.metric("Carrier", f"{ch['carrier_hz'] / 1000:g} kHz")
    middle.metric("CIR record", f"{ch['duration_s']:.3f} s")
    median = delay["rms_delay_spread_s"]["median"]
    right.metric("Median RMS delay", f"{median * 1000:.4f} ms" if median is not None else "Unavailable")
    bandwidth = ch.get("bandwidth_hz")
    band.metric("Measured passband width", f"{bandwidth / 1000:g} kHz" if bandwidth else "Unavailable")
    st.caption(f"{ch['fs_time_hz']:g} Hz CIR snapshots · {ch['fs_delay_hz'] / 1000:g} kHz native delay grid")
    plots = {name: folder / filename for name, filename in (
        ("CIR magnitude", "cir_heatmap.png"), ("Power delay profile", "pdp.png"),
        ("RMS delay spread", "delay_spread.png"), ("Frequency response", "frequency_response.png"),
        ("Coherence bandwidth", "coherence_bandwidth.png"), ("Doppler spectrum", "doppler.png"),
        ("Temporal correlation", "temporal_correlation.png"), ("Generated noise PSD", "noise_psd.png"))
        if (folder / filename).is_file()}
    if plots:
        key = st.selectbox("Channel figure", list(plots), key="channel_figure")
        st.image(str(plots[key]), width="stretch")
    for label, filename in (("Window distributions", "window_statistics.csv"),
                            ("Equal-resolution and approximation checks", "window_validation.csv"),
                            ("Generated noise band power", "noise_band_power.csv")):
        table = folder / filename
        if table.is_file():
            with st.expander(label):
                st.dataframe(pd.read_csv(table), hide_index=True)


def _recommend(config_dir, root):
    selected = st.selectbox("Channel profile", ["measured_nominal", "measured_mismatch",
                                               "baseline_awgn", "synthetic_fallback"], key="channel_profile")
    path = config_dir / f"{selected}.yaml"
    reviewed = root / "channel_audit" / "stage3" / "configs" / path.name
    if selected.startswith("measured_") and reviewed.is_file():
        path = reviewed
    if not path.is_file():
        st.info("프로파일 없음")
        return
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "rationale" in payload:
        st.caption(payload["scope"])
        for reason in payload["rationale"]:
            st.write(reason)
        by_window = payload.get("window_candidate_checks")
        candidate = payload["computed_candidate_checks"]
        if by_window:
            window = st.selectbox("CIR window", list(payload["profiles"]), key="recommend_window")
            guard = st.selectbox("Guard policy", ["train_selected_guard", "post_audit_envelope_guard"],
                                 format_func={"train_selected_guard": "Train-selected guard",
                                              "post_audit_envelope_guard": "Post-audit guard"}.__getitem__,
                                 key="recommend_guard")
            candidate = by_window[window][guard]
        else:
            st.caption("Training-window candidate checks")
        checks = pd.DataFrame.from_dict(candidate, orient="index").rename_axis("k")
        st.dataframe(checks, width="stretch")
        if not checks["candidate_fits"].all():
            st.warning("Some hypothetical passband packets violate their configured link constraints.")
        if checks["packet_to_coherence_ratio"].dropna().gt(1.).any():
            st.info("Some payloads span more than one coherence time. The surrogate uses time-varying taps.")
        if "guard_summary" in payload:
            guards = payload["guard_summary"]
            nominal = guards["train_selected_guard_symbols"]
            required = guards["required_guard_symbols_by_window"]
            st.dataframe(pd.DataFrame({"window": list(required), "required_delay_guard_symbols": list(required.values())}),
                         hide_index=True)
            short = [window for window, guard in required.items() if guard > nominal]
            if short:
                st.warning(f"Train-selected {nominal}-symbol guard is shorter than the analyzed delay support in "
                           f"{', '.join(short)}.")
    st.json(payload, expanded=False)
    st.download_button("Download channel YAML", path.read_bytes(), path.name, "application/yaml")


def _plan():
    k = st.multiselect("Complex channel uses", [512, 1024, 2048, 4096], [1024])
    snr = st.multiselect("Receive SNR (dB)", [0, 5, 10, 15, 20], [0, 5, 10, 15, 20])
    train = st.multiselect("Training channels", ["awgn", "black_surrogate"], ["awgn"])
    test = st.multiselect("Test channels", ["awgn", "matched", "mismatch"], ["awgn"])
    seeds = st.multiselect("Training seeds", [42, 43, 44], [42, 43, 44])
    fields = ["model", "k", "test_snr_db", "training", "evaluation_channel", "seed"]
    matrix = [dict(zip(fields, row), train_snr_db=10, status="CONDITION_ONLY")
              for row in product(["image", "semantic"], k, snr, train, test, seeds)]
    evaluated, trained = st.columns(2)
    evaluated.metric("Planned evaluation conditions", len(matrix))
    trained.metric("Planned JSCC training runs", 2 * len(k) * len(train) * len(seeds) if matrix else 0)
    if len(matrix) > 60:
        st.warning("이 계획은 평가 조건이 60개를 넘습니다.")
    if matrix:
        frame = pd.DataFrame(matrix)
        st.dataframe(frame, hide_index=True)
        st.download_button("Export matrix CSV", frame.to_csv(index=False).encode(), "jscc_plan.csv", "text/csv")
        st.download_button("Export matrix YAML", yaml.safe_dump({"conditions": matrix}),
                           "jscc_plan.yaml", "application/yaml")


def _results(root):
    experiments = {label: (name, rows) for label, name in (("AWGN comparison", "exp1"), ("Channel mismatch", "exp2"))
                   if (rows := manuscript_observations(root, name))}
    if not experiments:
        st.info("실제 결과 없음")
        return
    study_control, budget_control, figure_control = st.columns((1.15, .8, 1.2))
    experiment = study_control.selectbox("Experiment", list(experiments), key="result_experiment")
    name, rows = experiments[experiment]
    data = pd.DataFrame(rows)
    budgets = sorted(data["k"].unique().tolist())
    k = budget_control.selectbox("Result channel uses", budgets, index=budgets.index(1024) if 1024 in budgets else 0,
                                 key="result_k")
    selected = data.loc[data["k"] == k].copy()
    source = Path(selected.iloc[0]["metrics_file"]).parent
    figure_root = source if source.name == "comparison" else root / name / "unet"
    if name == "exp1":
        figures = {"IoU vs SNR": figure_root / "iou_vs_snr.png", "M1 PSNR": figure_root / "reconstruction_psnr.png",
                   "M1 SSIM": figure_root / "reconstruction_ssim.png"} if k == 1024 else {}
        figures["IoU vs channel uses · 10 dB"] = root / "exp1/unet/iou_vs_channel_uses.png"
    else:
        figures = {"Mismatch heatmap": figure_root / "mismatch_heatmap.png"} if k == 1024 else {}
    figures = {label: path for label, path in figures.items() if path.is_file()}
    if figures:
        key = figure_control.selectbox("Result figure", list(figures), key="result_figure")
        figure = figures[key]
        st.image(str(figure), width="stretch")
        pdf = figure.with_suffix(".pdf")
        if pdf.is_file():
            st.download_button("Download figure PDF", pdf.read_bytes(), pdf.name, "application/pdf")
    selected["model"] = selected["model"].map(MODEL)
    selected["evaluation_channel"] = selected["evaluation_channel"].map(TESTING)
    fields = ["training", "evaluation_channel", "model", "test_snr_db", "channel_provenance", "dataset_type"]
    metrics = ["pipeline_iou", "miou", "psnr_db", "ssim"]
    conditions = selected[fields + ["train_seed"] + metrics].drop_duplicates()
    grouped = conditions.groupby(fields, dropna=False)
    stats = grouped[metrics].agg(["mean", "std"])
    stats.columns = [f"{metric}_{stat}" for metric, stat in stats.columns]
    stats.insert(0, "training_seeds", grouped["train_seed"].nunique())
    stats = stats.reset_index()
    st.caption(f"k = {k:,} · Mean and sample standard deviation across training seeds")
    st.dataframe(stats, width="stretch", hide_index=True)
    st.download_button("Download summary CSV", stats.to_csv(index=False).encode(), "metric_summary.csv", "text/csv")
    with st.expander("Seed-level measurements"):
        st.dataframe(conditions, width="stretch", hide_index=True)
        st.download_button("Download seed-level CSV", selected.to_csv(index=False).encode(), "seed_metrics.csv", "text/csv")


def integrated_workspace():
    st.title("SubPipe Semantic JSCC")
    root = Path(st.sidebar.text_input("Experiment results directory", "results", key="research_results_root"))
    sections = st.tabs(["Dataset Explorer", "Acoustic Channel Analyzer", "Parameter Recommendation",
                        "JSCC Experiment Planner", "Results Dashboard"])
    for tab, render, args in zip(
        sections, (_data, _channel, _recommend, _plan, _results),
        ((root,), (root,), (Path("configs"), root), (), (root,)),
    ):
        with tab:
            render(*args)
