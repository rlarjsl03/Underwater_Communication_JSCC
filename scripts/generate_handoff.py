"""Generate the paper handoff from audited files and completed experiments."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import _bootstrap  # noqa: F401
from analysis.task_results import manuscript_observations
from data_adapters.subpipe_segmentation import write_csv


def _json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _stats(rows, field, digits=4):
    values = [row[field] for row in rows if row[field] is not None]
    if not values:
        return "—"
    text = f"{mean(values):.{digits}f}"
    return f"{text} ± {stdev(values):.{digits}f}" if len(values) > 1 else text


def _select(rows, **conditions):
    return [row for row in rows if all(row.get(key) == value for key, value in conditions.items())]


def _number(value, scale=1., digits=3):
    return f"{value * scale:,.{digits}f}" if value is not None else "—"


def _paired(before, after):
    source, target = ({row["train_seed"]: row["pipeline_iou"] for row in rows} for rows in (before, after))
    if not source or source.keys() != target.keys() or None in (*source.values(), *target.values()):
        return "—"
    return _stats([{"delta": target[seed] - score} for seed, score in source.items()], "delta")


def _run_index(results):
    logs = []
    for path in sorted(results.rglob("run.json")):
        if not path.relative_to(results).parts[0].startswith("exp"):
            continue
        metadata = _json(path)
        log = {"directory": path.parent.as_posix(), "log": path.as_posix(),
               "architecture": "unet" if "unet" in path.parts else "plain_cnn",
               "exit_code": metadata.get("exit_code"), "status": metadata["status"],
               "command_json": json.dumps(metadata["command"], ensure_ascii=False),
               "start_utc": metadata["start_utc"], "end_utc": metadata.get("end_utc")}
        for filename in ("best.pt", "config_resolved.yaml", "history.csv", "metrics.csv"):
            artifact = path.with_name(filename)
            log[filename] = artifact.as_posix() if artifact.is_file() else None
        logs.append(log)
    if logs:
        write_csv(results / "execution_log.csv", logs)
    return logs


def generate(root, destination):
    audit = root / "data_audit"
    data = _json(audit / "data_audit.json")
    reviewed = _json(audit / "stage2/data_audit.json")
    if reviewed and (not data or reviewed.get("manifest_sha256") == data.get("manifest_sha256")):
        audit /= "stage2"
        data = reviewed
    channel_dir = root / "channel_audit"
    channel = _json(channel_dir / "channel_profile.json")
    channel_review = _json(channel_dir / "stage3/channel_profile.json")
    if channel_review.get("status") == "MEASURED" and (channel.get("status") != "MEASURED" or (
            channel["channel"]["channel_file_sha256"] == channel_review["channel"]["channel_file_sha256"]
            and channel["surrogate_banks"] == channel_review["surrogate_banks"])):
        channel_dir /= "stage3"
        channel = channel_review
    overfit = _json(root / "exp0/unet/one_batch_overfit.json")
    diagnostic = _json(root / "exp0/unet/one_batch_diagnostic/one_batch_overfit.json")
    reference = manuscript_observations(root, "exp0")
    awgn = manuscript_observations(root, "exp1")
    mismatch = manuscript_observations(root, "exp2")
    package = root / "stage7"
    verified = _json(package / "verification.json")
    final = _json(root / "final_audit/audit_checks.json")
    runs = _run_index(root) if not verified else []
    environment_csv = audit / "environment_profile.csv"
    env = {}
    if environment_csv.is_file():
        with environment_csv.open(encoding="utf-8", newline="") as handle:
            env = {row["name"]: row for row in csv.DictReader(handle)}
    seeds = sorted({row["train_seed"] for row in awgn})
    manifest_range = data.get("acquisition") or {}
    archive = manifest_range.get("chunks_in_archive", {}).get("DATA", {})
    lines = [
        "# 연구 인계 자료",
        "",
        "## 연구 질문과 논문 범위",
        "",
        "LAUV가 촬영한 Cam0 RGB를 같은 복소 심볼 예산으로 전송할 때, 영상 복원 MSE로 학습한 경로와 "
        "파이프 분할 CE+Dice로 학습한 경로의 게이트웨이 IoU를 비교한다. 복소 기저대역의 AWGN과 별도 Black 기록에서 "
        "파생한 시변 채널을 평가했다. 실험은 AUV에서 수면 게이트웨이까지의 단일 링크에 해당한다. "
        "멀티홉과 패킷 포워딩은 원고의 제안 아키텍처로 설명한다.",
        "",
        "제출 마감은 공식 ComMag 공고 기준 2027-01-01이다. 정규 특집호 원고는 2단 7쪽, 5,500단어, "
        "그림·표 합계 6개, 참고문헌 15개를 기준으로 편집한다. [투고 규정 대조](docs/submission_requirements.md)",
    ]
    if verified and not final:
        lines.extend(["", "| 작성에 사용할 자료 | 검증한 파일 |", "| --- | --- |",
                      "| 데이터·환경·센서 출처 | [Stage 2 감사](results/data_audit/stage2/STAGE2_REPORT.md) |",
                      "| Black 주파수·지연·시변 통계 | [Stage 3 감사](results/channel_audit/stage3/STAGE3_REPORT.md) |",
                      "| Figure 3 · AWGN | [PDF](results/stage5/comparison/iou_vs_snr.pdf) · [지표](results/stage5/comparison/seed_summary.csv) · [짝지은 차이](results/stage5/comparison/paired_summary.csv) |",
                      "| Figure 4 · 채널 불일치 | [PDF](results/stage6/comparison/mismatch_heatmap.pdf) · [지표](results/stage6/comparison/seed_summary.csv) · [짝지은 차이](results/stage6/comparison/paired_summary.csv) |",
                      f"| 실행과 무결성 | [실행 로그]({(package / 'execution_log.csv').as_posix()}) · "
                      f"[산출물과 해시]({(package / 'artifact_manifest.csv').as_posix()}) |"])
    if final:
        lines.extend([
            "", "## 최종 원고 자료", "",
            "2026-12-27 KST의 감사에서 공개 SubPipe 시험 24장과 Black 파생 채널을 연결한 원고 수치를 재검증했다. "
            f"지표 {final['verified_condition_seed_rows']}개를 프레임 기록에서 재계산하고 "
            f"동일 AWGN 대조군의 재사용을 정리해 {final['table_rows']}개 조건을 표에 담았다.",
            "",
            "[최종 실험 감사](FINAL_EXPERIMENT_AUDIT.md) · [81행 결과표](FINAL_RESULTS_TABLE.csv) "
            "· [원고용 실험 설정](EXPERIMENTAL_SETUP_FOR_PAPER.md) · [영문 그림 캡션](PAPER_FIGURES/README.md)",
        ])
    lines.extend(["", "## 실제 자료와 메시지", ""])
    if data:
        split = data["split"]
        lines.extend([
            f"데이터 범위는 **{data['type']}**이며 Cam0와 label의 정확한 스템 정합 "
            f"{data['labelled']}쌍을 읽었다. 감사에서 확인한 원본 구간은 {', '.join(data['original_chunks'])}이다.",
            f"Split 집계는 {split.get('counts', {})}이며 교차 split 경계 {split['gap_s']:g} s와 "
            "원본 파일·디코드 픽셀 해시를 확인했다.",
            f"원본 RGB 파일 크기 중앙값은 {_number(data['image_bytes']['median'], digits=0)} B다. "
            f"표본 프레임 간격 중앙값은 {_number(data['local_image_gap_s']['median'])} s다.",
        ])
        if archive:
            lines.append(f"원 ZIP 중앙 디렉터리에는 Cam0 {archive['camera_entries']:,}개 및 "
                         f"정확 정합 {archive['paired_entries']:,}쌍이 있고 Cam0 타임스탬프 간격 중앙값은 "
                         f"{archive['cam0_median_gap_s'] * 1000:.1f} ms다.")
    else:
        lines.append("데이터 감사가 완료되지 않아 SubPipe 통계를 제시할 수 없다.")
    lines.extend([
        "",
        "P0는 공개 CSV의 수심·고도·항법 상태 중 확인한 필드를 별도 디지털 메시지로 설계한다. "
        "SubPipe 공개 센서 값은 Cam0 시각에 선형 보간돼 있다. "
        "P1은 원 RGB 관측, P2는 학습한 feature [64,16,16]의 메모리 표현 65,536 B 및 codec 출력 "
        "k개 복소 심볼, P3는 학습·평가 기준 마스크다. 2 ksym/s의 가정에서 k=1024 payload는 0.512 s다. "
        f"[임무/메시지 정의](docs/mission_and_message_spec.md) · [메시지 원표]({(audit / 'message_budget.csv').as_posix()})",
        "",
        "| 환경 항목 | 확인한 범위 | 출처 구분 |",
        "| --- | --- | --- |",
        "| 탁도 | 동기 NTU 자료 없음 | UNAVAILABLE |",
        "| 수온 | 수온 센서 확인 불가. Temperature의 °C 기록값은 수온 검증과 별개 | UNAVAILABLE |",
        "| 염분 | 동시 관측 없음 | UNAVAILABLE |",
    ])
    for key, name in (("auv_depth", "AUV 수심"), ("EstimatedState.alt", "AUV 고도 상태 추정"),
                      ("Temperature.value", "센서 엔티티가 미확인인 온도 메시지"),
                      ("current_or_relative_velocity", "물 기준 기기 속도"),
                      ("ambient_acoustic_noise", "주변 잡음")):
        row = env.get(key, {})
        value = row.get("value") or "—"
        if row.get("median"):
            value = f"중앙값 {float(row['median']):.3f} {row['unit']}"
        if key == "ambient_acoustic_noise" and channel.get("validation"):
            bands = channel["validation"].get("generated_noise_bands", [])
            band = next((entry for entry in bands if entry["band"] == "declared_acoustic_passband"), None)
            if band:
                value = f"Black 적합 잡음 모델 α={channel['noise']['alpha']:g}, 생성 실현의 대역 적분 {band['band_integrated_power']:.5f} 정규화 분산"
        lines.append(f"| {name} | {value} | {row.get('provenance', 'UNAVAILABLE')} |")
    lines.extend(["", f"[환경 감사 CSV]({environment_csv.as_posix()}) · [데이터·라이선스·해시](docs/data_sources.md)",
                  "", "## Black의 물리·채널 통계", ""])
    if channel.get("status") == "MEASURED":
        c = channel["channel"]
        d = channel["delay"]
        t = channel["time"]
        computed = channel.get("validation", {})
        common_welch = {row["window"]: row["common_welch_doppler_rms_hz"] for row in computed.get("window_diagnostics", [])}
        lines.extend([
            f"Receiver {c['selected_receiver']}에서 공식 unpack을 한 번 적용했다. "
            f"기록 {c['duration_s']:.3f} s, CIR {c['snapshot_count']} snapshot, "
            f"중심 {_number(c['carrier_hz'], .001)} kHz, 대역 {_number(c.get('bandwidth_hz'), .001)} kHz다.",
            f"RMS 지연 spread 중앙값 {_number(d['rms_delay_spread_s']['median'], 1000, 5)} ms, "
            f"전체 Doppler RMS {_number(t.get('spread_rms_hz'))} Hz, "
            f"coherence time {_number(t.get('coherence_time_s'))} s, "
            f"PDP 상관 0.5 기준 coherence bandwidth "
            f"{_number((d['coherence_bandwidth'] or {}).get('bc_at_0.5_hz'), digits=1)} Hz다. "
            "모두 이 기록에서 계산한 DERIVED 값이다.",
            "",
            f"| CIR 창 | 시간 범위 (s) | RMS delay 중앙값 (ms) | Doppler RMS (Hz{' · 공통 Welch' if common_welch else ''}) |",
            "| --- | ---: | ---: | ---: |",
        ])
        for name, window in channel["windows"].items():
            start, end = window["interval_s"]
            lines.append(f"| {name} | {start:.3f}–{end:.3f} | "
                         f"{_number(window['delay']['rms_delay_spread_s']['median'], 1000, 5)} | "
                         f"{_number(common_welch.get(name, window['time'].get('spread_rms_hz')))} |")
    else:
        lines.append("실측 CIR 분석 결과 없음.")
    if channel.get("validation"):
        review = channel["validation"]
        empirical = review.get("empirical_frequency_coherence") or {}
        lines.extend(["", f"Stage 3에서 동일 CIR bank를 재현했다. 대역 내 H(f,t) 직접 상관의 0.5 교차는 "
                      f"{_number(empirical.get('bc_at_0.5_hz'), digits=1)} Hz였다. "
                      "창별 guard 판정은 후속 파형 계획에 사용할 수 있다. "
                      "[Stage 3 재감사](results/channel_audit/stage3/STAGE3_REPORT.md)"])
    lines.extend([
        "",
        f"[CIR 분석 JSON]({(channel_dir / 'channel_profile.json').as_posix()}) · [창별 분위수]({(channel_dir / 'window_statistics.csv').as_posix()}) "
        f"· [CIR]({(channel_dir / 'cir_heatmap.png').as_posix()}) · [PDP]({(channel_dir / 'pdp.png').as_posix()}) "
        f"· [Doppler]({(channel_dir / 'doppler.png').as_posix()}) · [Noise PSD]({(channel_dir / 'noise_psd.png').as_posix()})",
        "",
        "## 모델과 비교 통제",
        "",
        "M0는 128² RGB를 받는 소형 U-Net이다. 64×64와 32×32 skip map을 공간 재배열과 1×1 projection으로 "
        "각각 16×16의 16채널로 줄여 32채널 병목과 연결한다. 분할 head는 같은 feature에서 두 skip을 복원해 "
        "해당 해상도에 결합한다. M1은 Starter 기반 simplified ConvDeepJSCC의 "
        "복원 RGB를 동일 seed의 고정 M0 모델에 넣는다. P는 M0 encoder/head를 초기값으로 "
        "불러 feature JSCC codec과 함께 CE+Dice로 미세조정한다. M1은 MSE로 학습했다. "
        "P의 송신기는 RGB만 입력받는다. 공통 시험 영상·마스크, train SNR 10 dB, 동일 k, "
        "프레임 평균 송신 전력 약 1, 이미지 ID 기반 noise 및 전파 seed를 사용했다.",
        "",
        f"M0 test Pipeline IoU {_stats(reference, 'pipeline_iou')}, mIoU {_stats(reference, 'miou')}. "
        f"AWGN training seeds {seeds}. 표의 ±는 여러 seed가 확보된 조건에서 표본 표준편차다.",
    ])
    if overfit:
        lines.append(f"Seed 42의 {overfit['steps']}-step 1-batch 진단 IoU는 "
                     f"{overfit['final']['pipeline_iou']:.4f}였으며 기준은 {overfit['target_pipeline_iou']:.2f}였다. "
                     "이 진단 가중치는 비교 모델 초기화에 사용하지 않았다.")
    if diagnostic:
        lines.append(f"별도 {diagnostic['steps']}-step 진단 IoU는 {diagnostic['final']['pipeline_iou']:.4f}였다.")
    stage4 = root / "stage4/STAGE4_REPORT.md"
    if stage4.is_file():
        lines.extend(["", "Stage 4의 독립 재학습, 검증 체크포인트와 프레임별 복원·분할 진단을 보관했다. "
                      f"[Stage 4 보고서]({stage4.as_posix()})"])
    lines.extend(["", "## EXP-1 · AWGN", ""])
    stage5 = root / "stage5/STAGE5_REPORT.md"
    figure3 = root / "stage5/comparison/iou_vs_snr.pdf"
    if stage5.is_file():
        lines.extend(["Stage 4 M0에서 초기화한 P를 재학습하고 기존 M1과 동일한 시험 프레임·잡음 표본으로 비교했다. "
                      f"[1,024 복소 심볼 재현 및 Figure 3]({stage5.as_posix()})", ""])
    if not figure3.is_file():
        figure3 = root / "exp1/unet/iou_vs_snr.pdf"
    lines.extend(["| k | 수신 SNR (dB) | M1 Pipeline IoU | P Pipeline IoU | M1 PSNR (dB) | M1 SSIM |",
                  "| ---: | ---: | ---: | ---: | ---: | ---: |"])
    for k, snr in sorted({(row["k"], row["test_snr_db"]) for row in awgn if row["evaluation_channel"] == "awgn"}):
        a = _select(awgn, model="image", k=k, test_snr_db=snr, evaluation_channel="awgn")
        b = _select(awgn, model="semantic", k=k, test_snr_db=snr, evaluation_channel="awgn")
        lines.append(f"| {k} | {snr:g} | {_stats(a, 'pipeline_iou')} | {_stats(b, 'pipeline_iou')} | "
                     f"{_stats(a, 'psnr_db', 2)} | {_stats(a, 'ssim')} |")
    point = {"k": 1024, "test_snr_db": 10., "evaluation_channel": "awgn"}
    delta = _paired(_select(awgn, model="image", **point), _select(awgn, model="semantic", **point))
    if delta != "—":
        lines.extend(["", f"복소 심볼 1,024개와 수신 SNR 10 dB에서 P−M1의 짝지은 Pipeline IoU 차이는 {delta}였다."])
    paired = root / "final_audit/paired_pipeline_iou.csv"
    if final and paired.is_file():
        with paired.open(encoding="utf-8", newline="") as handle:
            pairs = list(csv.DictReader(handle))
        strongest = max((row for row in pairs if row["training"] == row["test"] == "awgn"),
                        key=lambda row: float(row["p_minus_m1_mean"]))
        negative = next(row for row in pairs if row["training"] == "awgn" and row["test"] == "matched"
                        and float(row["snr_db"]) == 20.)
        lines.extend(["", f"AWGN에서 관측한 최대 짝지은 격차는 {int(strongest['k']):,}심볼, "
                      f"{float(strongest['snr_db']):g} dB의 {float(strongest['p_minus_m1_mean']):+.4f} ± "
                      f"{float(strongest['p_minus_m1_std']):.4f}였다. "
                      "1,024심볼에서 AWGN 학습 모델을 nominal 창에 옮기고 20 dB로 시험한 경우 "
                      f"평균 P−M1은 {float(negative['p_minus_m1_mean']):+.4f}였다. "
                      f"[짝지은 차이 원표]({paired.as_posix()})"])
    lines.extend(["", "## EXP-2 · 불일치, k=1024 및 수신 SNR 10 dB", ""])
    stage6 = root / "stage6/STAGE6_REPORT.md"
    figure4 = root / "stage6/comparison/mismatch_heatmap.pdf"
    if stage6.is_file():
        lines.extend(["Black 원본과 bank를 대조한 뒤 두 모델을 재학습해 Stage 5의 AWGN 학습 쌍과 평가했다. "
                      f"[Stage 6 보고서와 짝지은 통계]({stage6.as_posix()})", ""])
    if figure4.is_file():
        figure4_training = "Panels show training on AWGN and on a differentiable surrogate derived from the Black underwater-acoustic CIR. "
    else:
        figure4 = root / "exp2/unet/mismatch_heatmap.pdf"
        figure4_training = "The models were trained on a differentiable surrogate derived from the Black underwater-acoustic CIR. "
    lines.extend(["| 학습 채널 | 시험 채널 | M1 Pipeline IoU | P Pipeline IoU |",
                  "| --- | --- | ---: | ---: |"])
    for train in ("awgn", "black_surrogate"):
        for condition in ("awgn", "matched", "mismatch"):
            a = _select(mismatch, model="image", training=train, evaluation_channel=condition, k=1024, test_snr_db=10.)
            b = _select(mismatch, model="semantic", training=train, evaluation_channel=condition, k=1024, test_snr_db=10.)
            if a or b:
                lines.append(f"| {train} | {condition} | {_stats(a, 'pipeline_iou')} | {_stats(b, 'pipeline_iou')} |")
    target = {"model": "semantic", "k": 1024, "test_snr_db": 10.}
    nominal = _select(mismatch, **target, training="black_surrogate", evaluation_channel="matched")
    late = _select(mismatch, **target, training="black_surrogate", evaluation_channel="mismatch")
    transfer = _select(mismatch, **target, training="awgn", evaluation_channel="matched")
    baseline = _select(mismatch, model="image", k=1024, test_snr_db=10.,
                       training="awgn", evaluation_channel="matched")
    groups = [[row["pipeline_iou"] for row in group if row["pipeline_iou"] is not None]
              for group in (nominal, late, transfer, baseline)]
    if all(groups):
        nominal_avg, late_avg, transfer_avg, baseline_avg = map(mean, groups)
        lines.extend([
            "",
            f"10 dB에서 Black surrogate 학습을 적용한 P의 평균 IoU는 nominal {nominal_avg:.4f}, "
            f"late holdout {late_avg:.4f}, 짝지은 late−nominal 차이는 {_paired(nominal, late)}였다. "
            f"AWGN 학습 모델을 nominal 창에 적용하면 P는 {transfer_avg:.4f}, M1은 {baseline_avg:.4f}였다.",
        ])
    lines.extend([
        "",
        "Nominal과 late는 한 Black 기록에서 실험 훈련이나 검증에 사용하지 않은 두 시간 창이다. "
        "AWGN과 Black의 학습 조건에 따른 차이는 Stage 6의 짝지은 통계에서 확인한다.",
        "",
        "[EXP-0 Clean CSV](results/exp0/unet/metrics.csv) · [AWGN seed 42 CSV](results/exp1/unet/evaluation/metrics.csv) "
        "· [불일치 seed 42 CSV](results/exp2/unet/evaluation/metrics.csv) · [전 seed 매트릭스](results/experiment_matrix.csv) "
        "· [seed 요약](results/seed_metrics_summary.csv) · [파라미터 민감도](results/parameter_sensitivity.csv) "
        "· [실행 기록](results/execution_log.csv)",
        "", "## 원고용 그림과 캡션", "",
    ])
    if final:
        lines.extend([
            "- Figure A는 실제 구현한 AUV 인코더, 기저대역 채널, 게이트웨이 분할기로 구성한다. [Figure A PDF](PAPER_FIGURES/figure_a_system_architecture.pdf)",
            "- Figure B는 10 dB AWGN에서 복소 심볼 예산별 IoU와 seed 표준편차를 보여준다. [Figure B PDF](PAPER_FIGURES/figure_b_channel_uses.pdf)",
            "- Figure C는 1,024심볼에서 두 학습 조건의 수신 SNR과 시험 채널별 IoU를 비교한다. [Figure C PDF](PAPER_FIGURES/figure_c_snr_and_channel_mismatch.pdf)",
            "", "벡터 PDF, PNG 및 원고에 붙일 영문 캡션은 한 폴더에 있다. [영문 캡션](PAPER_FIGURES/README.md)",
        ])
    else:
        lines.extend([
            "**Figure 3.** Pipeline IoU over complex-baseband AWGN at 1,024 complex channel uses per frame. "
            f"Points and error bars show the mean and sample standard deviation across {len(seeds)} training seeds. "
            f"The dashed line is the clean RGB reference. [Figure 3 PDF]({figure3.as_posix()})",
            "", f"**Figure 4.** Pipeline IoU at 1,024 complex channel uses. {figure4_training}"
            "Tests use AWGN and two disjoint held-out time windows from the same Black record. "
            f"[Figure 4 PDF]({figure4.as_posix()})",
        ])
    lines.extend([
        "",
        "## 주장 범위와 저자 B 검토",
        "",
        "관측 근거는 실제 AUV 영상에서 동일 심볼 예산의 두 설계를 비교한 결과와 Black surrogate의 시간 창 변화다. "
        "M1은 고정 분할기, P는 공동 미세조정을 사용하므로 손실함수의 독립 효과를 판단하려면 별도 대조가 필요하다. "
        "전송량의 단위는 복소 심볼이며, 2 ksym/s의 페이로드 시간은 가정값이다. 학습 seed 표준편차는 같은 시험 블록의 변동이다.",
        "",
        "초기 CNN 파일럿도 같은 시험 블록을 사용했다. 원고는 최종 평가를 단일 운항의 탐색적 시스템 비교로 보고한다. "
        "저자 B는 그림과 원표에서 수치와 부호를 대조하고, SubPipe와 Black의 독립 출처 및 귀속 문구를 원고에 반영한다. "
        "다음 검증은 독립 운항의 정합된 RGB·라벨과 독립 채널 기록에서 같은 조건을 적용하는 것이다. "
        "복원 영상에 맞춰 분할기를 미세조정하는 대조 실험으로 학습 정책의 영향을 확인할 수 있다.",
        "",
        "[재현 절차](README.md) · [분석 정의](docs/parameter_definitions.md) · [제약](docs/limitations.md)",
    ])
    if verified:
        lines.extend(["", f"실행 {verified['recorded_runs']}개와 가중치 {verified['checkpoint_files']}개를 검증했다. "
                      f"[공통 시험 ID와 검증 범위]({(package / 'verification.json').as_posix()})"])
    elif runs:
        lines.extend(["", f"기존 실행 인덱스에서 U-Net 완료 로그 "
                      f"{sum(row['exit_code'] == 0 and row['architecture'] == 'unet' for row in runs)}개를 확인했다. "
                      f"[실행 로그]({(root / 'execution_log.csv').as_posix()})"])
    lines.extend([
        "", "## 원고에서 확인할 1차 출처", "",
        "- SubPipe 데이터 v3.0.1과 OCEANS 2024 원 논문. [Zenodo 데이터](https://zenodo.org/records/12666132) "
        "· [논문 DOI](https://doi.org/10.1109/OCEANS51537.2024.10682150)",
        "- Underwater Acoustic Channel Repository v1.0 및 Black 측정 메타데이터. "
        "[저장소 DataCite](https://api.datacite.org/dois/10.5281/zenodo.21287414) · [Black 실험](https://uwa-channels.github.io/channels/black/)",
        "- E. Bourtsoulatze, D. B. Kurka, D. Gündüz의 이미지 DeepJSCC. "
        "[기관 서지·DOI](https://discovery.ucl.ac.uk/id/eprint/10089480/)",
        "", "위 온라인 서지와 귀속 안내의 대조일은 2026-12-26 KST다. [출처 상세](docs/data_sources.md)",
    ])
    replay = _json(root / "channel_audit/replay_diagnostic.json")
    if replay:
        lines.extend(["", "공식 Black passband tone으로 replay/noisegen 경로를 점검했다. "
                      f"수신 배열 shape는 {replay['receive_shape']}이며 심볼 복구 점검과 JSCC 지표는 없다. "
                      "[통과대역 진단 로그](results/channel_audit/replay_diagnostic.json)"])
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results-dir", type=Path, default=Path("results"))
    cli.add_argument("--out", type=Path, default=Path("RESEARCH_HANDOFF.md"))
    args = cli.parse_args()
    generate(args.results_dir, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
