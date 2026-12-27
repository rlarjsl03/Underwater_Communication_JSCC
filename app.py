"""Streamlit UI for the Underwater JSCC Parameter Analyzer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import yaml

from analysis.cir_metrics import NoiseFloorPolicy
from analysis.pipeline import analyze_uwa_dataset
from analysis.results import analyze_experiment_results, load_metric_files
from data_adapters.subpipe import analyze_subpipe
from data_adapters.suim import analyze_suim
from data_adapters.uwa_channels import inspect_channel, inspect_noise, official_library_status
from data_adapters.watermark import inspect_watermark
from experiment.config_export import build_experiment_plan, export_plan_bundle
from experiment.task_dashboard import integrated_workspace
from recommend.parameter_rules import build_recommendation


st.set_page_config(page_title="SubPipe Semantic JSCC", layout="wide")


def _persist_upload(uploaded) -> str | None:
    if uploaded is None:
        return None
    data = uploaded.getvalue()
    digest = hashlib.sha256(data).hexdigest()[:16]
    directory = Path(".cache/streamlit_uploads")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{digest}_{Path(uploaded.name).name}"
    if not path.exists():
        path.write_bytes(data)
    return str(path.resolve())


def _load_analysis(path: str) -> dict[str, Any] | None:
    if st.session_state.get("analysis"):
        return st.session_state["analysis"]
    source = Path(path)
    if source.is_file():
        return json.loads(source.read_text(encoding="utf-8"))
    return None


def _show_json(payload: Any) -> None:
    st.json(payload, expanded=False)


def dataset_explorer() -> None:
    st.header("1. Dataset Explorer")
    kind = st.selectbox("Dataset type", ["UWA Channel Library", "SubPipe", "SUIM", "Watermark"])
    if kind == "UWA Channel Library":
        st.caption(f"Official Python API: {official_library_status()}")
        first, second = st.columns(2)
        with first:
            channel_path = st.text_input("Local channel MAT/HDF5 path", key="explorer_channel")
            channel_upload = st.file_uploader("Or upload channel .mat", type=["mat"], key="channel_upload")
        with second:
            noise_path = st.text_input("Local paired noise MAT path (optional)", key="explorer_noise")
            noise_upload = st.file_uploader("Or upload noise .mat", type=["mat"], key="noise_upload")
        channel_path = _persist_upload(channel_upload) or channel_path
        noise_path = _persist_upload(noise_upload) or noise_path
        if st.button("Inspect UWA files"):
            if not channel_path:
                st.error("Channel file is required.")
                return
            try:
                payload = {"channel": inspect_channel(channel_path)}
                payload["noise"] = inspect_noise(noise_path) if noise_path else None
                st.session_state["inspection"] = payload
                st.success("Fields and units validated with the official loader.")
            except Exception as exc:
                st.exception(exc)
        payload = st.session_state.get("inspection")
        if payload:
            channel = payload["channel"]
            st.dataframe(pd.DataFrame(channel["fields"]), use_container_width=True)
            st.json({key: channel[key] for key in (
                "h_hat_shape_loaded", "axis_order_loaded", "fs_delay_hz", "fs_time_hz",
                "carrier_hz", "duration_s", "delay_span_s", "tracking_mode", "warnings"
            )})
            if payload.get("noise"):
                st.dataframe(pd.DataFrame(payload["noise"]["fields"]), use_container_width=True)
                st.json({key: payload["noise"][key] for key in (
                    "sample_rate_hz", "bandwidth_hz", "alpha", "impulsiveness", "beta_shape_stored_or_loaded"
                )})
    elif kind == "SubPipe":
        root = st.text_input("SubPipe/SubPipeMini root", key="subpipe_root")
        pipeline = st.text_input("Pipeline class ID or R,G,B (optional)")
        if st.button("Analyze SubPipe inventory"):
            try:
                label = None
                if pipeline.strip():
                    values = tuple(int(item.strip()) for item in pipeline.split(","))
                    label = values[0] if len(values) == 1 else values
                payload = analyze_subpipe(root, pipeline_label=label)
                st.session_state["image_analysis"] = payload
            except Exception as exc:
                st.exception(exc)
        if st.session_state.get("image_analysis"):
            _show_json(st.session_state["image_analysis"])
    elif kind == "SUIM":
        root = st.text_input("SUIM root", key="suim_root")
        split = st.selectbox("Split", ["train_val", "TEST"])
        if split == "TEST":
            st.warning("Official TEST is evaluation-only and is never offered as a training split.")
        if st.button("Analyze SUIM inventory"):
            try:
                st.session_state["image_analysis"] = analyze_suim(root, split=split)
            except Exception as exc:
                st.exception(exc)
        if st.session_state.get("image_analysis"):
            _show_json(st.session_state["image_analysis"])
    else:
        root = st.text_input("Extracted Watermark V1 directory")
        st.info("Watermark replay remains in the official MATLAB benchmark; Python support here is inventory/validation only.")
        if st.button("Inspect Watermark release"):
            try:
                _show_json(inspect_watermark(root))
            except Exception as exc:
                st.exception(exc)


def acoustic_analyzer() -> None:
    st.header("2. Acoustic Channel Analyzer")
    channel = st.text_input("Channel file", value=st.session_state.get("explorer_channel", ""), key="analyzer_channel")
    noise = st.text_input("Noise file (optional)", value=st.session_state.get("explorer_noise", ""), key="analyzer_noise")
    output = st.text_input("Artifact output directory", value="results/parameter_analyzer/ui_run")
    col1, col2, col3 = st.columns(3)
    margin = col1.number_input("Noise-floor margin (dB)", value=6.0, min_value=0.0)
    relative = col2.number_input("Peak-relative cutoff (dB)", value=-30.0, max_value=-0.1)
    maximum = col3.number_input("Max snapshots (0 = all)", value=0, min_value=0, step=100)
    if st.button("Run measured channel analysis", type="primary"):
        if not channel:
            st.error("Channel file is required.")
            return
        try:
            with st.spinner("Reading measured CIR and calculating delay/Doppler/noise metrics..."):
                result = analyze_uwa_dataset(
                    channel,
                    noise_path=noise or None,
                    output_directory=output,
                    max_snapshots=int(maximum) or None,
                    noise_floor_policy=NoiseFloorPolicy(
                        noise_margin_db=float(margin),
                        peak_relative_limit_db=float(relative),
                    ),
                )
            st.session_state["analysis"] = result
            st.session_state["analysis_output"] = output
            st.success("Measured analysis completed.")
        except Exception as exc:
            st.exception(exc)
    result = st.session_state.get("analysis")
    if not result:
        st.info("No analysis in this session.")
        return
    delay = result["delay"]["rms_delay_spread_s"]
    doppler = result["doppler"]["doppler_spectrum"]
    coherence = result["doppler"]["temporal_correlation"]
    cols = st.columns(4)
    cols[0].metric("Median RMS delay", f"{delay['median'] * 1e3:.3f} ms")
    cols[1].metric("RMS Doppler spread", f"{doppler['spread_rms_hz']:.3f} Hz")
    cols[2].metric(
        "Coherence time",
        f"{coherence['coherence_time_s']:.3f} s" if coherence["coherence_time_s"] is not None else "censored",
    )
    cols[3].metric(
        "Bc |R|≤0.5",
        f"{result['delay']['coherence_bandwidth']['bc_at_0.5_hz']:.1f} Hz",
    )
    artifact_root = Path(st.session_state.get("analysis_output", output))
    for name in result.get("artifact_manifest", {}).get("figures", []):
        path = artifact_root / name
        if path.is_file():
            st.image(str(path), caption=name, use_container_width=True)


def recommendation_screen() -> None:
    st.header("3. JSCC Parameter Recommendation")
    path = st.text_input("Analysis JSON (session result takes precedence)", "results/parameter_analyzer/channel_parameter_statistics.json")
    analysis = _load_analysis(path)
    col1, col2 = st.columns(2)
    channel_uses = col1.multiselect("Complex channel uses", [1024, 2048, 4096], default=[1024, 2048, 4096])
    symbol_rate = col2.number_input("Override JSCC symbol rate (0 = measured-derived)", min_value=0.0, value=0.0)
    snr_text = st.text_input("Controlled post-channel SNR sweep (dB)", "0,5,10,15,20")
    try:
        snrs = [float(item.strip()) for item in snr_text.split(",") if item.strip()]
        recommendation = build_recommendation(
            analysis,
            channel_uses=channel_uses or [1024],
            controlled_snr_sweep_db=snrs,
            requested_symbol_rate=symbol_rate or None,
        )
        st.session_state["recommendation"] = recommendation
    except Exception as exc:
        st.exception(exc)
        return
    if not recommendation["measured_data_available"]:
        st.warning("Measured profile was not generated because validated measured analysis is absent.")
    rows = [
        {
            "profile": item["label"],
            "backend": item.get("backend"),
            "measured": item.get("measured"),
            "approximation": item.get("approximation", False),
            "reason": item.get("reason"),
        }
        for item in recommendation["profiles"]
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    for item in recommendation["profiles"]:
        with st.expander(item["label"]):
            st.json(item)
    st.download_button(
        "Download recommendation JSON",
        json.dumps(recommendation, indent=2, ensure_ascii=False),
        file_name="jscc_recommendation.json",
        mime="application/json",
    )


def experiment_planner() -> None:
    st.header("4. JSCC Experiment Planner")
    recommendation = st.session_state.get("recommendation")
    if recommendation is None:
        recommendation = build_recommendation(st.session_state.get("analysis"))
    col1, col2, col3 = st.columns(3)
    channel_uses = col1.selectbox("Complex channel uses", [1024, 2048, 4096])
    epochs = col2.number_input("Epochs", min_value=1, value=30)
    batch = col3.number_input("Batch size", min_value=1, value=8)
    train_root = st.text_input("Train/validation image root", "data/SUIM/train_val/images")
    test_root = st.text_input("Test image root", "data/SUIM/TEST/images")
    seeds = st.text_input("Independent seeds", "42,43,44")
    channel_use_sweep = st.multiselect(
        "Automatic channel-use sweep",
        [1024, 2048, 4096],
        default=[1024, 2048, 4096],
    )
    train_channels = st.multiselect(
        "EXP-1 training channels",
        ["awgn", "acoustic"],
        default=["awgn", "acoustic"],
    )
    test_profiles = st.multiselect(
        "EXP-1/2 test profiles",
        ["awgn", "nominal_approximation", "delay_mismatch_p95", "doppler_phase_drift_heuristic"],
        default=["awgn", "nominal_approximation", "delay_mismatch_p95", "doppler_phase_drift_heuristic"],
    )
    output = st.text_input("Save bundle directory", "configs/generated")
    try:
        seed_values = [int(item.strip()) for item in seeds.split(",") if item.strip()]
        plan = build_experiment_plan(
            recommendation,
            data_root=train_root,
            test_root=test_root,
            channel_uses=channel_uses,
            seeds=seed_values,
            epochs=int(epochs),
            batch=int(batch),
            config_directory=output,
            enabled_train_channels=train_channels,
            enabled_test_profiles=test_profiles,
            channel_use_sweep=channel_use_sweep,
        )
    except Exception as exc:
        st.exception(exc)
        return
    st.warning(plan["exp3"]["policy"])
    st.code("\n".join(plan["commands"].values()), language="powershell")
    plan_yaml = yaml.safe_dump(plan, sort_keys=False, allow_unicode=True)
    st.download_button("Download experiment plan YAML", plan_yaml, "experiment_plan.yaml", "text/yaml")
    if st.button("Save EXP-0~3 YAML/JSON bundle"):
        try:
            paths = export_plan_bundle(output, plan)
            st.success(f"Saved {len(paths)} files.")
            st.code("\n".join(str(path.resolve()) for path in paths))
        except Exception as exc:
            st.exception(exc)


def results_dashboard() -> None:
    st.header("5. Experiment Results Dashboard")
    root = st.text_input("Results root", "results")
    output = st.text_input("Dashboard artifact directory", "results/dashboard")
    if st.button("Load and analyze result CSVs"):
        try:
            st.session_state["results_analysis"] = analyze_experiment_results(root, output)
        except Exception as exc:
            st.exception(exc)
    summary = st.session_state.get("results_analysis")
    if not summary:
        frame, _ = load_metric_files(root)
        if frame.empty:
            st.info("결과 데이터 없음")
            return
        summary = analyze_experiment_results(root, output)
    if summary["status"] == "no_data":
        st.info("결과 데이터 없음")
        return
    st.json(summary["sensitivity"], expanded=False)
    if not summary["semantic_results_available"]:
        st.info("mIoU 결과가 없습니다. 팀원 B의 실제 task metric이 제공될 때만 표시됩니다.")
    for filename in summary["figures"]:
        path = Path(output) / filename
        if path.is_file():
            st.image(str(path), caption=filename, use_container_width=True)


PAGES = {
    "Dataset Explorer": dataset_explorer,
    "Acoustic Channel Analyzer": acoustic_analyzer,
    "JSCC Parameter Recommendation": recommendation_screen,
    "JSCC Experiment Planner": experiment_planner,
    "Experiment Results Dashboard": results_dashboard,
}

workspace = st.sidebar.radio("Workspace", ["SubPipe Semantic JSCC", "Legacy parameter analyzer"])
if workspace == "SubPipe Semantic JSCC":
    integrated_workspace()
else:
    st.sidebar.title("Underwater JSCC Analyzer")
    selected = st.sidebar.radio("Screen", list(PAGES))
    st.sidebar.caption("Measured values, metadata, estimates and assumptions remain explicitly separated.")
    PAGES[selected]()

