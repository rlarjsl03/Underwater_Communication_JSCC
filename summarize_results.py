"""Generate a truthful Markdown summary from completed experiment artifacts."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--out", default="results/experiment_summary.md")
    return parser.parse_args()


def _json(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _is_true(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _evaluation_section(title: str, directory: Path) -> list[str]:
    metrics_path = directory / "metrics.csv"
    rows = _csv(metrics_path)
    if not rows:
        return [f"## {title}", "", "상태: 미실행. `metrics.csv`가 없습니다.", ""]
    if any(_is_true(row.get("synthetic", False)) for row in rows):
        return [
            f"## {title}",
            "",
            "상태: synthetic 진단 결과만 존재합니다. 성능 수치는 논문 결과로 요약하지 않습니다.",
            "",
        ]
    models = sorted({row["model"] for row in rows})
    profiles = sorted({row["eval_profile"] for row in rows})
    snrs = sorted({float(row["snr_db"]) for row in rows})
    return [
        f"## {title}",
        "",
        "상태: SUIM 테스트 평가 완료.",
        "",
        f"- Metrics: `{metrics_path.as_posix()}`",
        f"- Models: {', '.join(models)}",
        f"- Profiles: {', '.join(profiles)}",
        f"- SNR sweep: {', '.join(f'{value:g}' for value in snrs)} dB",
        f"- Aggregate rows: {len(rows)}",
        "- 각 행의 표준편차는 테스트 이미지 간 표준편차입니다. seed 간 표준편차와 혼동하지 않습니다.",
        "",
    ]


def main() -> None:
    args = parse_args()
    root = Path(args.results_root)
    output = Path(args.out)
    exp0_directory = root / "exp0_awgn"
    exp1_directory = root / "exp1_channel_comparison"
    exp2_directory = root / "exp2_channel_mismatch"
    exp0_summary = _json(exp0_directory / "training_summary.json")
    exp0_config = _json(exp0_directory / "config.json")
    smoke_exp0 = _json(root / "smoke" / "exp0_awgn" / "training_summary.json")
    suim_train_exists = Path("data/SUIM/train_val/images").is_dir()
    suim_test_exists = Path("data/SUIM/TEST/images").is_dir()

    lines = [
        "# Underwater Acoustic DeepJSCC Experiment Summary",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "> 모델 표기: **Simplified DeepJSCC Baseline**. 원 DeepJSCC 논문의 정확한 재현이 아닙니다.",
        "",
        "## Data and Validity",
        "",
        f"- SUIM train/validation path present: `{str(suim_train_exists).lower()}`",
        f"- SUIM official test path present: `{str(suim_test_exists).lower()}`",
        "- Synthetic 데이터는 파이프라인 진단 전용이며 아래 논문 성능 요약에서 제외합니다.",
        "- 현재 채널은 복소 기저대역 진단 모델이며 실제 수중 음향 모뎀 구현이 아닙니다.",
        "",
        "## EXP-0 AWGN",
        "",
    ]
    if exp0_summary and exp0_config and not _is_true(exp0_summary.get("synthetic", False)):
        best = exp0_summary.get("best_validation", {})
        lines.extend(
            [
                "상태: SUIM 학습 완료.",
                "",
                f"- Best epoch: {best.get('epoch')}",
                f"- Validation PSNR: {best.get('val_psnr_db')} dB",
                f"- Validation SSIM: {best.get('val_ssim')}",
                f"- Checkpoint: `{exp0_summary.get('best_checkpoint')}`",
                "- 하이퍼파라미터 선택에는 validation만 사용하며 official test는 사용하지 않습니다.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "상태: SUIM 학습 미실행. 논문에 사용할 EXP-0 성능 수치가 없습니다.",
                "",
            ]
        )
        if smoke_exp0:
            lines.extend(
                [
                    "Synthetic smoke는 완료됐으며 체크포인트 로드, metric, CSV, loss curve, 복원 그림 생성만 검증했습니다.",
                    "Synthetic 성능 수치는 의도적으로 이 보고서에 포함하지 않습니다.",
                    "",
                ]
            )

    lines.extend(_evaluation_section("EXP-1 Channel Comparison", exp1_directory))
    lines.extend(_evaluation_section("EXP-2 Channel Mismatch", exp2_directory))

    seed_summary_path = root / "seed_summary" / "metrics_seed_summary.csv"
    seed_rows = _csv(seed_summary_path)
    lines.extend(["## Multi-Seed Status", ""])
    if seed_rows and all(not _is_true(row.get("synthetic", False)) for row in seed_rows):
        minimum = min(int(row["num_seeds"]) for row in seed_rows)
        lines.extend(
            [
                f"상태: seed 집계 완료 (조건별 최소 {minimum} seeds).",
                "",
                f"- Summary: `{seed_summary_path.as_posix()}`",
                "- 보고 단위는 독립 학습 seed의 metric 평균 ± 표본 표준편차입니다.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "상태: 논문용 3-seed 집계 미실행.",
                "",
            ]
        )

    lines.extend(
        [
            "## Channel Assumptions and Limitations",
            "",
            "- 초기 profile: 2,000 symbols/s, 12 kHz carrier, delays 0/4/12 ms, amplitudes 1.0/0.55/0.30.",
            "- 위 profile은 실측값이 아닌 초기 실험 설정입니다.",
            "- SNR은 multipath 출력의 프레임별 신호 전력을 기준으로 적용해 path loss 차이를 제거합니다.",
            "- Residual Doppler는 경로별 위상 drift 근사이며 wideband time scaling을 포함하지 않습니다.",
            "- pulse shaping, synchronization, pilots, equalizer, CP/guard, cross-frame ISI, link budget은 미구현입니다.",
            "",
            "## Failure and Omission Log",
            "",
        ]
    )
    omissions = []
    if not suim_train_exists:
        omissions.append("SUIM train/validation 데이터가 없어 실제 학습을 실행하지 못했습니다.")
    if not suim_test_exists:
        omissions.append("SUIM official test 데이터가 없어 실제 EXP-1/2 평가를 실행하지 못했습니다.")
    if not omissions:
        omissions.append("자동 탐지된 데이터 경로 누락은 없습니다. 실행 로그와 metrics CSV를 별도로 검토해야 합니다.")
    lines.extend([f"- {item}" for item in omissions])
    lines.append("")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"summary: {output}")


if __name__ == "__main__":
    main()
