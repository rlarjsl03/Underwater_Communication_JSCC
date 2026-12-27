# SubPipe Semantic JSCC 연구 재현

실제 SubPipeMini RGB와 분할 라벨을 이용해 128×128 입력의 Clean Segmentation, 영상 복원 DeepJSCC, Task-Oriented Semantic JSCC를 비교한다. 소형 U-Net의 두 스킵 특징은 병목 특징과 함께 하나의 64×16×16 송신 표현에 담아 동일 k를 유지한다. AWGN과 별도 해역 Black 실측 CIR의 시간 창으로 만든 복소 기저대역 surrogate를 사용했다. CPU에서 세 개의 학습 seed와 세 개의 AWGN 심볼 예산을 실행했다. [결론과 논문용 그림](RESEARCH_HANDOFF.md)

2026-12-27의 제출 감사와 동결 표는 [최종 실험 감사](FINAL_EXPERIMENT_AUDIT.md)와 [최종 결과표](FINAL_RESULTS_TABLE.csv)에 있다. [원고용 실험 설정](EXPERIMENTAL_SETUP_FOR_PAPER.md) 및 [Figure A–C와 영문 캡션](PAPER_FIGURES/README.md)도 함께 제공한다. 독립 운항과 종단 간 실측 replay는 별도 검증 범위다.

## 설치와 실제 자료

기존 Windows 환경의 Python 3.14.6, torch 2.15.0+cpu 및 uwa-channels 0.10.0에서 실행했다. 작업 폴더에서 `python` 대신 `.\.venv\Scripts\python.exe`를 바로 사용할 수 있다. 새 환경에서는 아래와 같이 설치한다. 이 머신의 GPU는 RTX 5070 Ti이며 현재 PyTorch 빌드는 CUDA를 제공하지 않는다. CUDA 빌드가 있는 환경에서는 config의 `device: auto`가 GPU를 선택하며, `device: cpu`로 CPU를 명시할 수 있다. 모델당 24 epoch를 사용했다. CPU 실행의 실제 시작·종료 시각은 [실행 인덱스](results/execution_log.csv)에 있다. 전체 자료 사용 시 큰 RGB/PNG 파일 해시, 디코딩 및 재표본화가 병목 후보이며 실제 시간은 입력 수와 CPU/GPU에 따라 달라진다.

```powershell
python -m pip install -r requirements.txt
python -m pip install "uwa-channels==0.10.0"
python -m pytest -q
```

- 로컬 SubPipeMini 자료가 없다면 아래 범위 다운로드를 실행한다. 공식 DOI ZIP에서 각 5개 시간 블록의 고정 위치 RGB–라벨 24쌍 및 CSV를 받는다. 성공 파일을 CRC 검증한 후 재시도에서 재사용한다. 6.08 GB 전체 ZIP은 받지 않는다. 기존 검증 표본은 `data/SubPipe-sample`에 있다. [출처와 실제 파일](docs/data_sources.md)
- 실측 채널은 공식 Black의 `black.mat`, `black_noise.mat`을 가져와 같은 폴더에 둔다. 현재 검증 경로는 `.cache/uwa_data/`다. 없으면 채널 CLI가 명시적 오류로 종료하며, AWGN 및 synthetic fallback 조건을 별도로 사용할 수 있다. [공식 UWA 자료](https://uwa-channels.github.io/channels/)

```powershell
python scripts/fetch_subpipe_sample.py --pairs-per-chunk 24 --max-mib 300 --workers 6
python scripts/analyze_channel.py --channel .cache/uwa_data/black.mat --noise .cache/uwa_data/black_noise.mat --out results/channel_audit --inspect
python scripts/analyze_channel.py --channel .cache/uwa_data/black.mat --noise .cache/uwa_data/black_noise.mat --out results/channel_audit
python scripts/export_config.py --channel-profile results/channel_audit/channel_profile.json --out configs/measured_nominal.yaml
python scripts/audit_data.py --subpipe-root data/SubPipe-sample --out results/data_audit --temporal-blocks --channel-profile results/channel_audit/channel_profile.json
```

전체 SubPipe의 로컬 루트는 `--subpipe-root data/SubPipe`로 바꾼다. 실제 Chunk 디렉터리가 여러 개일 경우 Chunk 그룹을 그대로 사용한다. 5개 시간 블록은 평탄한 SubPipeMini를 위해 명시적으로 켠 옵션이다. 데이터 경로, manifest, label mapping과 데이터 타입을 config에서 같은 감사 결과에 맞춘다. 새 로컬 자료는 기본적으로 `LOCAL_SUBPIPE`로 기록된다. 별도 라벨 코드는 `--inspect`로 확인 후 `--background`, `--pipeline`, `--ignore`를 지정한다. 모델 입력에서 RGB는 bilinear, 정수 마스크는 nearest-neighbor로 리사이즈하며 flip은 train에만 적용한다.

### Stage 2 보강 감사

공식 SubPipe ZIP 목록을 별도로 점검하고, 기존 120쌍의 센서 보간 출처·분할 경계를 재검증했다. 학습 manifest는 기존 경로에서 재사용하며, 이번 감사 파일은 `results/data_audit/stage2`에 기록했다. 별도 Chunk의 공개 파이프 라벨 가용 여부와 파일 대응 규칙은 [Stage 2 감사 보고서](results/data_audit/stage2/STAGE2_REPORT.md)에 있다.

```powershell
python scripts/inspect_subpipe_archive.py --archive full --out results/data_audit/stage2
python scripts/inspect_subpipe_archive.py --archive mini --out results/data_audit/stage2
python scripts/audit_data.py --subpipe-root data/SubPipe-sample --out results/data_audit/stage2 --temporal-blocks --channel-profile results/channel_audit/channel_profile.json
```

### Stage 3 채널 추적 및 파형 제약 감사

공식 unpack 전후의 CIR, 배열 정규화, 동일 해상도의 창별 Doppler, 직접 주파수 상관, 잡음 대역 전력 및 surrogate 오차를 재검증했다. 새 진단과 guard 후보는 `results/channel_audit/stage3`에 기록했다. 학습에 쓰인 4개 CIR bank의 SHA-256을 대조했다. [Stage 3 감사 보고서](results/channel_audit/stage3/STAGE3_REPORT.md)

```powershell
python scripts/analyze_channel.py --channel .cache/uwa_data/black.mat --noise .cache/uwa_data/black_noise.mat --out results/channel_audit/stage3 --diagnostics
python scripts/export_config.py --channel-profile results/channel_audit/stage3/channel_profile.json --out results/channel_audit/stage3/configs/measured_nominal.yaml --checks-csv results/channel_audit/stage3/packet_checks.csv
```

## 학습·평가 재현

### Stage 4 · M0와 M1 재학습

Stage 2 감사 분할에서 M0와 M1을 각각 seed 42·43·44로 재학습했다. 새 실행은 원본 실험과 별도의 출력 경로를 사용한다. 평가 CLI는 모델별 검증 체크포인트 선택 기준과 M1에 연결한 동일 seed의 M0 가중치를 확인한다. 같은 시험 영상 24장의 결과와 AWGN 5점, 재구성 예시를 [Stage 4 보고서](results/stage4/STAGE4_REPORT.md)에 정리했다.

```powershell
python scripts/train_stage4.py --out results/stage4_repeat
python scripts/evaluate_stage4.py --runs results/stage4_repeat
```

이미 학습된 Stage 4 가중치를 새 폴더에서 평가하려면 `python scripts/evaluate_stage4.py --runs results/stage4 --out results/stage4_recheck`를 실행한다.

### Stage 5 · Semantic JSCC와 영상 복원형의 공정 비교

Stage 4의 seed별 M0로 Semantic JSCC를 초기화하고 코덱과 함께 학습한다. 같은 Stage 4 M1을 읽어 복소 심볼 1,024개, 동일 시험 영상 24장과 잡음 표본에서 비교한다. 집계에서 공통 평가 조건, 프레임 순서, 가중치 해시와 검증 체크포인트를 확인한다. [Stage 5 보고서](results/stage5/STAGE5_REPORT.md) · [Figure 3 PDF](results/stage5/comparison/iou_vs_snr.pdf)

```powershell
python scripts/run_stage5.py --stage4 results/stage4 --out results/stage5_repeat
python scripts/summarize_stage5.py --runs results/stage5_repeat --stage4 results/stage4
```

### Stage 6 · Black 실측 CIR에서 파생한 채널의 불일치 평가

Stage 3의 Black 채널 bank 4개와 기록 창을 검증한 뒤, Stage 5와 같은 M0 초기 가중치 및 학습 조건에서 Black surrogate 학습 모델 쌍을 만든다. Stage 5의 AWGN 학습 모델 쌍도 동일 영상·심볼 예산으로 AWGN, nominal 홀드아웃, late 홀드아웃에서 평가한다. 집계에 모델별 체크포인트와 시험 패킷에 사용한 CIR snapshot 범위가 포함된다. [Stage 6 보고서](results/stage6/STAGE6_REPORT.md) · [Figure 4 PDF](results/stage6/comparison/mismatch_heatmap.pdf)

```powershell
python scripts/run_stage6.py --stage5 results/stage5 --out results/stage6_repeat
python scripts/summarize_stage6.py --runs results/stage6_repeat --stage5 results/stage5
```

위 명령은 Stage 3 재감사 JSON 및 채널 bank와 `configs/exp2_mismatch.yaml`을 사용한다. 원본 MAT를 옮겼다면 `run_stage6.py --recording`에 새 경로를 지정해 원본 SHA-256도 확인할 수 있다. 이미 학습한 결과는 `python scripts/summarize_stage6.py --runs results/stage6 --out results/stage6_recheck`로 별도 경로에 집계한다.

### EXP-0부터 EXP-2까지 실행

아래 순서는 비어 있는 실험 출력 경로용이다. 기존 실행 폴더가 있으면 학습·평가 CLI가 덮어쓰기를 막는다. 제공된 체크포인트로 재평가하는 명령을 아래에 별도로 제시했다. 완전히 새 학습을 하려면 config를 복제해 `output_root`, `clean_checkpoint`, `evaluation_output`, `evaluation.checkpoints[].path`를 새 출력 경로에 맞춘다.

```powershell
python scripts/train_task.py --config configs/exp0.yaml
python scripts/train_jscc.py --config configs/exp1_awgn.yaml --model image
python scripts/train_jscc.py --config configs/exp1_awgn.yaml --model semantic
python scripts/evaluate.py --config configs/exp1_awgn.yaml
python scripts/train_jscc.py --config configs/exp2_mismatch.yaml --model image
python scripts/train_jscc.py --config configs/exp2_mismatch.yaml --model semantic
python scripts/evaluate.py --config configs/exp2_mismatch.yaml
python scripts/train_jscc.py --config configs/exp1_awgn_k512.yaml --model image
python scripts/train_jscc.py --config configs/exp1_awgn_k512.yaml --model semantic
python scripts/evaluate.py --config configs/exp1_awgn_k512.yaml
python scripts/train_jscc.py --config configs/exp1_awgn_k2048.yaml --model image
python scripts/train_jscc.py --config configs/exp1_awgn_k2048.yaml --model semantic
python scripts/evaluate.py --config configs/exp1_awgn_k2048.yaml
python scripts/run_additional_seeds.py --seeds 43 44
python scripts/plot_results.py --results-dir results
python scripts/generate_handoff.py
```

재평가 예시는 `python scripts/evaluate.py --config configs/exp2_mismatch.yaml --out results/recheck_mismatch`다. 이 CLI는 평가용 그룹과 clean 체크포인트, k, train SNR 및 M1/P의 train profile이 맞는지 확인한다. 충돌하는 CIR 학습·평가 구간과 감사 이후 수정된 RGB/라벨·CIR bank 해시는 거부된다. 같은 이미지 ID와 evaluation noise seed에서 M1/P의 전파 시작과 표준화한 잡음 추출이 짝을 이룬다. 모든 모델의 실제 파일별 커맨드, seed, 체크포인트, 종료 상태는 [실행 인덱스](results/execution_log.csv)와 각 run.json에 있다.

Black 없이 진단하려면 eval config에 AWGN 체크포인트 쌍을 두고 두 test profile에 각각 `{file: configs/synthetic_fallback.yaml, key: matched}`, `{file: configs/synthetic_fallback.yaml, key: test}`를 사용한다. 새 synthetic 테스트는 다른 출력 경로를 사용하며 채널 provenance가 SYNTHETIC으로 기록된다. 원본 영상 없이 실행 확인이 필요할 때는 `python -m pytest -q tests/test_semantic_protocol.py`가 임시 합성 RGB/마스크로 CPU 학습과 best.pt 재로드까지 검사한다.

## 결과 경로

| 항목 | 경로 |
| --- | --- |
| EXP-0 Clean Segmentation, 한 배치 진단 | [M0](results/exp0/unet) |
| EXP-1 AWGN, k=512·1024·2048, seed 42·43·44 | [Stage 5 비교](results/stage5/STAGE5_REPORT.md) · [Figure 3](results/stage5/comparison/iou_vs_snr.pdf) · [복소 심볼 예산 비교](results/exp1/unet/iou_vs_channel_uses.png) |
| EXP-2 AWGN/nominal/mismatch, k=1024, seed 42·43·44 | [Stage 6 불일치 실험](results/stage6/STAGE6_REPORT.md) · [Figure 4](results/stage6/comparison/mismatch_heatmap.pdf) |
| 데이터·환경·전송량·마스크 | [results/data_audit](results/data_audit) |
| 실측 채널 분석·시간 구간·surrogate | [results/channel_audit](results/channel_audit) |
| 전체 행 및 비교 변화량 | [실험 매트릭스](results/experiment_matrix.csv) · [seed별 집계](results/seed_metrics_summary.csv) · [민감도](results/parameter_sensitivity.csv) |

스킵 없는 초기 CNN 파일럿의 기존 체크포인트와 그림을 보존했다. 집계 및 Figure 3/4는 U-Net 결과로 생성한다. [파일럿 인덱스](results/pilot_plain_cnn/execution_log.csv)

## Stage 7 · 논문 인계와 대시보드

저자 B는 Figure 3·4의 PDF, 원고용 캡션과 지표 CSV를 [연구 인계 자료](RESEARCH_HANDOFF.md)에서 찾을 수 있다. [산출물·해시 목록](results/stage7/artifact_manifest.csv)은 해당 파일과 학습 체크포인트를 가리킨다. [Stage 7 검증 보고서](results/stage7/STAGE7_REPORT.md)에서 공통 시험군, 검증 결과와 재실행 순서를 확인할 수 있다.

```powershell
python scripts/verify_handoff.py --out results/stage7_recheck
python scripts/generate_handoff.py
python -m pytest -q -rs
```

Streamlit 1.67.0에서 데이터 탐색, 수중 채널 분석, 파라미터 추천, 실험 계획, 결과 조회를 검증했다. `Results Dashboard`에서 `AWGN comparison`은 Stage 5 Figure 3을, `Channel mismatch`는 Stage 6 Figure 4를 연다. k와 그림을 선택하고 원고용 PDF·seed 집계 CSV를 내보낼 수 있다. `JSCC Experiment Planner`의 내보내기는 `CONDITION_ONLY` 조건표로 표시된다.

```powershell
python -m streamlit run app.py --server.address=127.0.0.1
```

선택적인 공식 실수 통과대역 진단은 `python scripts/diagnose_replay.py --channel .cache/uwa_data/black.mat --noise .cache/uwa_data/black_noise.mat --out results/channel_audit/replay_diagnostic.json`이다. Black의 18 kHz 톤으로 두 API의 실제 입출력을 확인하며 동기화 및 JSCC 복조 성능 평가는 포함하지 않는다. 단일 Chunk 관측과 Black 한 개 기록의 범위는 [한계](docs/limitations.md)를 참조한다.

---

# 기존 Underwater Acoustic DeepJSCC Experiment Framework

아래 섹션은 초기 SUIM·복원 실험 및 독립 채널 분석 CLI의 아카이브다. 아래의 EXP 번호와 데이터 가용성 기술은 해당 시점의 복원 실험을 가리킨다. `results/dashboard`의 95개 지표와 그래프는 합성 복원 스모크에서 생성됐다. 현재 원고용 SubPipe의 실행과 지표는 [최종 감사](FINAL_EXPERIMENT_AUDIT.md)에 있다. [복원 아카이브 근거](results/dashboard/results_analysis.json)

IEEE Communications Magazine 투고 준비를 위한 이미지 복원 기반 DeepJSCC 및 수중 음향 복소 기저대역 채널 실험 코드다. 현재 모델은 원 DeepJSCC 논문의 정확한 재현이 아니므로 모든 산출물에서 **Simplified DeepJSCC Baseline**으로 표기한다.

이 구현은 실제 수중 음향 모뎀이 아니다. Multipath와 residual Doppler가 JSCC에 미치는 영향을 분리해 보는 differentiable complex-baseband 진단 환경이다.

## 현재 상태

- 단위 테스트: 전력 정규화, SNR, delay 단위, shape, gradient, channel seed, PSNR/SSIM, Feature JSCC 역전파를 포함한다.
- Synthetic smoke: 학습, 체크포인트 재로드, CSV, loss/reconstruction 그림, EXP-1/2 sweep 생성을 검증한다.
- SUIM: 현재 작업 환경에는 `data/SUIM`이 없으므로 실제 학습 및 논문용 성능 평가는 실행하지 않았다.
- 실행 환경 점검값: Python 3.14.6, PyTorch 2.15.0+cpu, CUDA 없음. 코드는 CUDA가 있으면 자동 사용한다.

Synthetic 수치와 그림은 파이프라인 검증용이며 논문 성능으로 사용하면 안 된다.

## 구조

```text
.
├── configs/
│   ├── exp0_awgn.json
│   ├── exp1_a0_awgn.json
│   ├── exp1_a1_multipath.json
│   ├── exp1_profiles.json
│   └── exp2_profiles.json
├── src/
│   ├── channel.py          # differentiable AWGN/multipath/Doppler phase drift
│   ├── data.py             # SUIM image loader and synthetic smoke data
│   ├── experiment.py       # seed, environment, CSV/JSON, plotting helpers
│   ├── feature_codec.py    # semantic feature JSCC integration API
│   ├── metrics.py          # per-image MSE, PSNR, SSIM
│   └── model.py            # Simplified DeepJSCC image encoder/decoder
├── tests/
├── train.py                # EXP-0/A0/A1 training
├── evaluate.py             # shared-realization SNR/profile sweep
├── aggregate_seeds.py      # independent-seed mean ± sample std
├── make_splits.py          # fixed SUIM train/validation manifests
└── summarize_results.py    # truthful experiment_summary.md generation
```

## 환경 설치

Windows PowerShell 예시:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest tests -q
```

현재 생성된 `.venv`를 사용할 때는 활성화 없이 `.\.venv\Scripts\python.exe`를 명령 앞에 쓸 수 있다.

## SUIM 준비와 분리

SUIM 공식 배포 페이지에서 데이터 이용 조건을 확인하고 내려받는다.

- 공식 페이지: <https://irvlab.cs.umn.edu/resources/suim-dataset>

다음 경로를 사용한다.

```text
data/SUIM/train_val/images/*
data/SUIM/train_val/masks/*
data/SUIM/TEST/images/*
data/SUIM/TEST/masks/*
```

저자 A 코드는 RGB 이미지만 읽는다. 공식 `TEST` 이미지는 학습, validation, 하이퍼파라미터 선택에 사용하지 않는다. 저자 B와 같은 split을 공유하려면 한 번만 다음을 실행하고 `splits/`를 공동 사용한다.

```powershell
python make_splits.py --images data/SUIM/train_val/images --out splits --seed 42 --val-fraction 0.1
```

`train.txt`, `val.txt`, `split_config.json`이 생성된다. 학습 시 두 manifest가 전체 `train_val/images`를 정확히 한 번씩 포함하는지 검사한다.

## Synthetic Smoke Test

실제 데이터 학습 전에 다음을 실행한다.

```powershell
python -m pytest tests -q
python train.py --config configs/exp0_awgn.json --synthetic --synthetic-count 8 --epochs 2 --batch 2 --max-images 8 --out results/smoke/exp0_awgn
python evaluate.py --checkpoint EXP0_SMOKE=results/smoke/exp0_awgn/best.pt --synthetic --synthetic-count 4 --snrs 10 --modes awgn --out-dir results/smoke/exp0_evaluation
python summarize_results.py
```

각 synthetic checkpoint와 CSV에는 `synthetic=true`, `paper_result_eligible=false`가 기록되고 그림 제목에도 `NOT FOR PAPER`가 표시된다. Synthetic checkpoint를 `--synthetic` 없이 평가하면 실행을 중단한다.

## EXP-0: AWGN Baseline

조건은 128×128 RGB, complex channel uses 1024, train SNR 10 dB, seed 42다.

```powershell
python train.py --config configs/exp0_awgn.json
```

최소 산출물:

```text
results/exp0_awgn/
├── best.pt
├── history.csv
├── loss_curve.png
├── reconstruction_samples.png
├── config.json
├── environment.json
├── split_manifest.json
└── training_summary.json
```

`best.pt`는 고정 validation channel realization에서 최소 validation MSE를 보인 epoch다. `history.csv`에는 validation MSE, PSNR, SSIM과 이미지 간 표준편차가 기록된다.

## EXP-1: AWGN vs Underwater Channel

A0와 A1은 channel mode를 제외한 encoder/decoder, split, channel uses, epochs, optimizer, learning rate, seed가 동일하다. `evaluate.py`의 strict comparability 검사가 이 조건을 checkpoint metadata로 확인한다.

```powershell
python train.py --config configs/exp1_a0_awgn.json
python train.py --config configs/exp1_a1_multipath.json

python evaluate.py `
  --checkpoint A0_AWGN=results/exp1_channel_comparison/checkpoints/A0_awgn_seed42/best.pt `
  --checkpoint A1_MULTIPATH=results/exp1_channel_comparison/checkpoints/A1_multipath_seed42/best.pt `
  --profiles configs/exp1_profiles.json `
  --snrs 0,5,10,15,20 `
  --plot-kind exp1 `
  --out-dir results/exp1_channel_comparison
```

출력은 `metrics.csv`, `psnr_vs_snr.png`, `ssim_vs_snr.png`, `channel_profiles.json`, `evaluation_config.json`, `environment.json`이다.

## EXP-2: Channel Mismatch

EXP-1의 동일한 A0/A1 checkpoint를 AWGN, matched multipath, delay mismatch, gain mismatch, residual Doppler phase drift에서 평가한다.

```powershell
python evaluate.py `
  --checkpoint A0_AWGN=results/exp1_channel_comparison/checkpoints/A0_awgn_seed42/best.pt `
  --checkpoint A1_MULTIPATH=results/exp1_channel_comparison/checkpoints/A1_multipath_seed42/best.pt `
  --profiles configs/exp2_profiles.json `
  --snrs 0,5,10,15,20 `
  --plot-kind exp2 `
  --out-dir results/exp2_channel_mismatch
```

출력은 `metrics.csv`, `mismatch_comparison.png`, `channel_profiles.json`, `evaluation_config.json`, `environment.json`이다.

평가 loop는 `(profile, SNR, batch)`에서 하나의 deterministic realization seed를 만들고 모든 모델에 같은 path phase, Doppler draw, unit-noise draw를 사용한다. 모델의 수신 신호 전력에 맞춰 noise amplitude는 각각 조정되지만 기본 random draw는 같다. 테스트 이미지 순서도 동일하다.

## 3-Seed Mean ± Standard Deviation

최종 실험은 최소 seed 42, 43, 44로 A0/A1을 각각 독립 학습한다. 출력 경로와 validation channel seed를 seed별로 분리한다.

```powershell
$seeds = 42, 43, 44
foreach ($seed in $seeds) {
  $run = "results/seed_runs/seed$seed"
  $valSeed = $seed * 1000
  python train.py --config configs/exp1_a0_awgn.json --seed $seed --val-channel-seed $valSeed --out "$run/checkpoints/A0"
  python train.py --config configs/exp1_a1_multipath.json --seed $seed --val-channel-seed $valSeed --out "$run/checkpoints/A1"
  python evaluate.py --checkpoint "A0@seed$seed=$run/checkpoints/A0/best.pt" --checkpoint "A1@seed$seed=$run/checkpoints/A1/best.pt" --profiles configs/exp2_profiles.json --snrs 0,5,10,15,20 --plot-kind exp2 --out-dir "$run/exp2"
}
```

독립 seed 평균과 표본 표준편차를 계산한다.

```powershell
python aggregate_seeds.py `
  --metrics results/seed_runs/seed42/exp2/metrics.csv `
  --metrics results/seed_runs/seed43/exp2/metrics.csv `
  --metrics results/seed_runs/seed44/exp2/metrics.csv `
  --min-seeds 3 `
  --out-dir results/seed_summary
```

`metrics_seed_summary.csv`와 error-bar graph가 생성된다. 세 seed 미만이면 기본적으로 실패하며, `--allow-fewer`는 진단 목적으로만 사용한다.

## 팀원 B Feature JSCC 인터페이스

기본 feature shape은 `[N, 64, 16, 16]`이며 생성자 인자로 변경할 수 있다.

```python
from src.channel import AcousticChannel, ChannelRuntimeConfig
from src.feature_codec import FeatureJSCCCodec

feature_codec = FeatureJSCCCodec(
    feature_channels=64,
    spatial_size=16,
    channel_uses=1024,
)
acoustic_channel = AcousticChannel(
    symbol_rate=2000,
    delays_ms=[0, 4, 12],
    relative_amplitudes=[1.0, 0.55, 0.30],
    carrier_hz=12000,
)
channel_config = ChannelRuntimeConfig(
    snr_db=10,
    mode="random_phase_multipath",
)

complex_symbols = feature_codec.encode(features)
received_symbols = acoustic_channel(complex_symbols, channel_config)
reconstructed_features = feature_codec.decode(received_symbols)
task_logits = task_head(reconstructed_features)
```

`tests/test_feature_codec.py`는 segmentation-style task loss가 `TaskHead → feature_codec.decode → acoustic_channel → feature_codec.encode → Semantic Encoder` 전체 경로로 역전파되는지 확인한다.

## 채널 정의와 검증 기준

기본 multipath는 다음 complex-baseband 식을 구현한다.

```text
y[n] = Σ_l h_l[n] z[n-d_l] + w[n]
```

- 기본 symbol rate: 2,000 complex symbols/s
- 기본 carrier: 12 kHz
- 기본 delay: 0, 4, 12 ms → 0, 8, 24 symbol intervals
- 기본 relative amplitudes: 1.0, 0.55, 0.30
- 기본 SNR sweep: 0, 5, 10, 15, 20 dB
- 위 값은 실측값이 아닌 초기 통제 실험 설정이다.

Encoder 출력은 frame별 평균 complex-symbol power가 정확히 1이 되도록 정규화한다. Noise는 multipath 출력의 finite-frame power를 기준으로 정규화하므로 지정 SNR이 frame별로 수치상 정확히 적용된다. 이 정의는 path loss와 거리별 link budget 차이를 제거한다.

Residual Doppler는 `f_d = (v/c) f_c` 범위의 경로별 위상 drift만 사용한다. Wideband time scaling/resampling, pulse shaping, synchronization, pilots, equalization, OFDM/CP/guard overhead, cross-frame ISI, path loss와 송신 전력은 포함하지 않는다.

## 최종 보고서

```powershell
python summarize_results.py --results-root results --out results/experiment_summary.md
```

스크립트는 실제 파일만 읽는다. SUIM 결과가 없으면 미실행으로 기록하고 synthetic 성능 수치를 보고서에 넣지 않는다. Git 저장소인 경우 각 실행의 `environment.json`에 commit hash가 포함되며, 현재 폴더처럼 Git metadata가 없으면 `null`로 기록된다.

---

# Underwater JSCC Parameter Analyzer

## 입력 자료 감사 결과

2026-11-28 현재 이 작업 폴더에는 기존 Starter의 `train.py`, `evaluate.py`, `src/model.py`, `src/feature_codec.py`, `src/channel.py`와 smoke 산출물이 있었다. 다음 지시서 열거 자료는 존재하지 않았으므로 읽었다고 간주하지 않았다.

- `UWA_JSCC_A_Starter.zip`
- `Underwater_Semantic_JSCC_3_실험설계_A실행가이드.md`
- `Underwater_Semantic_JSCC_2_수정_파트분배_최종안.md`
- `Underwater_Semantic_JSCC_논문_스토리라인_및_섹션_구성.md`
- `Underwater_acoustic_communications.pdf`
- `A survey on physical layer techniques and challenges in underwater communication systems.pdf`
- `Deep Joint Source-Channel Coding for Wireless Image Transmission.pdf`
- `Joint Source_Channel Coding-Fundamentals and Recent Progress in Practical Designs.pdf`

기존 Starter는 유지하면서 `analysis/`, `data_adapters/`, `recommend/`, `experiment/`, `app.py`, `analyze.py`를 추가했다. Starter는 계속 **Simplified DeepJSCC Baseline**이며 실제 수중 모뎀이 아니다.

## 실제 분석한 측정 데이터

공식 [Underwater Acoustic Channel Library](https://uwa-channels.github.io/) Zenodo record `10.5281/zenodo.21287414`에서 가장 작은 실제 CIR/noise 쌍만 내려받아 분석했다. 전체 수 GB 묶음은 받지 않았다.

| File | MD5 | 실제 확인 내용 |
|---|---|---|
| `black.mat` | `16307b935cac01d02902e04a265f08cd` | `h_hat`, `params`, `phi_hat`, `meta`, `version` |
| `black_noise.mat` | `75f955908bfa7bf3261b0f855e8b0bbe` | `Fs`, `R`, `alpha`, `beta`, `fc`, `version` |

Black은 Mariana Trench의 약 8.72 km 수직 링크에서 얻은 moored 채널이다. 로컬 파일에서 확인한 값은 다음과 같다.

- `h_hat`: Python 공식 loader 기준 `[time=4569, receiver=8, delay=176]`
- `params.fs_delay`: 25,000 Hz
- `params.fs_time`: 125 Hz
- `params.fc`: 18,000 Hz
- 기록 길이: 36.552 s
- 저장 delay window: 7.000 ms
- `phi_hat`: `[913800, 8]`; phase와 공통 delay drift를 포함
- noise `Fs`: 96,000 Hz
- noise `R`: 12,500 Hz. 이 `R`은 noise bandwidth이지 symbol rate field가 아니다.
- noise `alpha`: 2.0, 즉 이 파일의 fitted model은 Gaussian
- noise `beta`: HDF5 loader 기준 `[lag=129, receiver=8, receiver=8]`

공식 `unpack(125 Hz, receiver 0)`도 실제 실행했다. 출력은 `[delay=197, receiver=1, time=4569]`였으며 `phi_hat`을 한 번만 복원한 RMS delay median은 0.076761 ms, 저장 CIR의 같은 수신기 값은 0.076943 ms였다. 공통 delay drift는 delay origin을 이동시키지만 RMS spread는 거의 유지돼야 한다는 검증과 일치한다.

## Black 측정 통계

아래 수치는 noise floor를 snapshot별로 추정한 뒤 `max(noise floor + 6 dB, peak - 30 dB)` 이상의 tap power에서 계산했다. 연속 CIR을 독립 표본으로 간주하지 않도록 평균 CI는 1초 연속 block bootstrap을 사용했다.

| Parameter | 값/범위 | 출처 구분 |
|---|---:|---|
| RMS delay spread | median 0.07918 ms; p05–p95 0.07660–0.08463 ms | measured calculated |
| Maximum significant excess delay | median 0.760 ms; p95 1.000 ms | measured calculated; threshold-dependent |
| RMS Doppler spread | 2.923 Hz | measured calculated; Welch moment, peak -30 dB support |
| Doppler centroid | 0.197 Hz | measured calculated |
| Common phase-rate | median 0.652 Hz; p05–p95 -4.618–4.781 Hz | `phi_hat` calculated; Doppler spread와 동일 개념 아님 |
| Coherence time | 0.064 s at first `|R_h| <= 0.5` | measured calculated |
| Coherence bandwidth | 5.601 kHz at first `|R_H| <= 0.5`; 1.032 kHz at `<= 0.9` | average PDP calculated |
| Noise alpha | 2.0 | metadata |
| Noise PSD | official `noisegen` seed 42 realization; model-band power fraction 0.819 | generated from measured model, raw noise PSD 아님 |
| Link SNR | 없음 | unavailable; channel/noise가 별도 정규화됨 |
| Absolute path loss | 없음 | unavailable; `h_hat` replay normalization 때문 |

대표 PDP peak는 absolute stored delay 0.80, 1.04, 1.16, 1.32 ms에서 관측됐다. 이를 물리 ray로 단정하지 않으며, 학습용 compact profile에서는 첫 peak 기준 relative delay와 power amplitude만 사용한다. 평균 circular phase resultant length가 약 0.25이므로 고정 path phase 추천의 신뢰도도 낮다.

전체 수치, 계산식, provenance, confidence와 제한은 다음 산출물에 있다.

```text
results/parameter_analyzer/black/
├── channel_parameter_statistics.json
├── channel_parameter_statistics.csv
├── delay_snapshot_metrics.csv
├── recommendation.json
├── recommendation_report.md
├── reproducibility_report.json
├── reproducibility_report.md
├── configs/
├── cir_time_delay.png
├── unpacked_cir_time_delay.png
├── pdp.png
├── rms_delay_distribution.png
├── doppler_spectrum.png
├── temporal_correlation.png
├── channel_variation.png
└── noise_psd.png
```

## 추천 JSCC 설정

Black 파일에 대한 기본 추천은 다음처럼 역할을 분리한다.

- AWGN Baseline: 기존 controlled SNR sweep `0, 5, 10, 15, 20 dB` 유지. 이는 실측 SNR이 아니다.
- Measured Nominal Acoustic Channel: 공식 `replay` 평가 전용. carrier 18 kHz와 `phi_hat`/delay drift를 파일 그대로 한 번 적용한다.
- Measured Nominal training approximation: 10,000 sym/s, relative delay `[0, 0.2, 0.4, 0.5] ms`, amplitude `[1.0, 0.2091, 0.1069, 0.0712]`. 12.5 kHz band에서 roll-off 0.25 공간을 남기기 위해 측정 probe rate 12.5 ksym/s보다 낮췄다.
- Measured Channel Mismatch: p95/median dispersion을 반영하되 integer-symbol quantization으로 nominal과 같아질 때 마지막 tap을 한 symbol 더 이동한 controlled stress profile을 쓴다. 이것은 측정 replay 자체가 아니라 명시된 근사다.
- Synthetic Multipath Fallback: 기존 `[0,4,12] ms`, `[1,0.55,0.30]`은 실제 자료가 없을 때나 코드 검증에만 쓴다.

Complex channel uses 1024/2048/4096는 bandwidth가 아니다. 추천 10,000 sym/s에서 overhead 전 packet duration은 각각 0.1024/0.2048/0.4096 s다. 실제 modem에서는 pulse-shaping transient, pilot, guard, synchronization, equalization과 재전송 시간이 추가된다.

기존 가정과 Black 측정의 핵심 차이는 다음과 같다.

- 12 kHz는 Black 측정 band 안쪽 가장자리에 있지만 측정 center 18 kHz가 아니다. 공식 replay에서는 `params.fc=18 kHz`를 덮어쓰면 안 된다.
- 초기 2 ksym/s는 band 안에 들어갈 수 있는 좁은 waveform이지만 측정 probe 12.5 ksym/s와 다르고 packet을 약 5배 길게 만든다.
- 초기 최대 delay 12 ms는 Black의 저장 window 7 ms 및 측정 significant delay p95 1 ms보다 크다.
- 초기 multipath amplitudes는 실측 PDP와 일치하지 않는다.
- 10 dB는 transmitted SNR이나 현장 수신 SNR이 아니라 post-channel controlled SNR이다.
- channel gain은 actual path loss가 아니며, CIR에서 modem end-to-end latency도 얻을 수 없다.

## 중요 실험 변수 5개

초기 파라미터 분석기 시점에는 실제 영상으로 학습한 복원 비교가 없었다. 이 섹션은 그 시점의 측정값과 물리 결합에 근거한 실험 우선순위를 기록한다. 현재 SubPipe 태스크 결과는 최종 감사에 있다.

1. Controlled post-channel SNR: decoder noise robustness의 기준축이지만 현장 SNR로 오해하면 안 된다.
2. RMS delay spread / significant delay: symbol-spaced ISI와 training/test PDP mismatch를 직접 결정한다.
3. Doppler spread / coherence time: 1024–4096 use packet 동안 채널 변화량을 결정한다.
4. Channel uses / packet duration: source bottleneck과 time selectivity 노출을 동시에 바꾼다.
5. Acoustic bandwidth / symbol rate / carrier: 측정 band 안에서 물리적으로 보낼 수 있는 waveform과 delay sample 변환을 결정한다.

실제 결과 CSV가 생기면 dashboard가 standardized multivariable OLS coefficient의 절댓값으로 연관성 순위를 계산한다. 표본 수가 부족하거나 모두 synthetic smoke이면 논문 근거로 표시하지 않는다.

## 설치와 실행

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest tests -q

# Streamlit 다섯 화면
.\.venv\Scripts\python.exe -m streamlit run app.py

# 필드만 검사
.\.venv\Scripts\python.exe analyze.py inspect-uwa `
  --channel .cache/uwa_data/black.mat `
  --noise .cache/uwa_data/black_noise.mat

# 실제 전체 분석
.\.venv\Scripts\python.exe analyze.py uwa `
  --channel .cache/uwa_data/black.mat `
  --noise .cache/uwa_data/black_noise.mat `
  --out-dir results/parameter_analyzer/black

# 합성 analytic 검증. 논문 결과가 아님.
.\.venv\Scripts\python.exe analyze.py synthetic-check

# 결과가 있을 때만 그래프 생성. 없으면 '결과 데이터 없음'.
.\.venv\Scripts\python.exe analyze.py results --root results
```

`train.py --config`와 `evaluate.py --profiles`는 JSON뿐 아니라 YAML도 읽는다. 생성된 설정은 `results/parameter_analyzer/black/configs/`에 있다.

## Dataset adapter 범위

- UWA Library: MAT v5와 v7.3을 공식 `load_channel/load_noise`로 열며 `replay`, `noisegen`, `unpack` 경로를 제공한다.
- Watermark: 공식 MATLAB/Mime benchmark의 로컬 파일 inventory와 MAT 변수 검증만 제공한다. Python 재구현을 주장하지 않는다.
- SubPipe/SubPipeMini: `ChunkN/Cam0_images`와 `Segmentation/*_label.png`를 찾아 resolution, format, label distribution, pipeline proportion, exact/near duplicates, chunk 분포와 JSCC budget을 분석한다. 공식 class-color mapping이 없으므로 pipeline label은 명시해야 한다.
- SUIM: `train_val`과 공식 `TEST`를 분리하며 `TEST`를 학습 설정에 사용하지 않는다.

초기 분석기 실행 때에는 SubPipe, SUIM, Watermark 로컬 파일이 미확보였다. 후속 연구는 SubPipeMini ZIP 범위 읽기로 받은 120쌍을 사용한다. SUIM과 Watermark의 현재 원고용 실험은 미실행이다. [후속 데이터 출처와 획득 범위](docs/data_sources.md)

## 물리적·연구적 한계

- Black 한 환경만 분석했으므로 UWA Library 전체의 대표 범위가 아니다.
- 저장 `h_hat`는 drift-free이며 정규화되어 있다. absolute path loss와 현장 link SNR은 복구할 수 없다.
- Doppler shortcut은 strongest CIR taps와 공통 phase를 사용한다. `phi_hat` delay drift의 전체 물리 복원 검증은 별도 공식 `unpack`으로 수행했다.
- Noise PSD 그림은 measured `alpha/beta`에서 `noisegen`으로 생성한 realization이며 raw hydrophone PSD가 아니다.
- Differentiable Starter는 integer symbol delay와 narrowband phase drift뿐이다. wideband scaling, pulse shaping, synchronization, equalizer, cross-frame ISI와 modem overhead가 없다.
- Measured replay의 complex-symbol helper는 evaluation-only이며 oracle strongest-tap timing과 선택적 AGC를 쓴다. 배치 가능한 modem 성능이 아니다.
- 기존 smoke PSNR/SSIM은 synthetic이고 `paper_result_eligible=false`다. 실제 image/channel experiment를 실행하지 않았으므로 논문 성능이나 인과적 parameter ranking을 보고하지 않는다.
- EXP-3는 `FeatureJSCCCodec` interface만 있다. 팀원 B의 semantic encoder, task head와 metric이 없으므로 mIoU를 생성하지 않는다.
