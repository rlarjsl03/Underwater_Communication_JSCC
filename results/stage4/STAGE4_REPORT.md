# Stage 4 · Clean Segmentation과 영상 복원 DeepJSCC

2026-12-23에 Stage 2에서 검증한 실제 SubPipeMini v3.0.1 Cam0 RGB와 파이프 마스크로 두 모델을 다시 학습했다. 단일 Chunk2에서 정확 정합된 120쌍 중 학습 71장, 검증 23장, 시험 24장을 사용했다. 분할 경계 2장은 제외했다. 평가자는 세 seed와 모든 조건에서 같은 순서로 시험 24장을 읽었다. 원본 라벨의 0은 배경, 1과 RGB 코드 `0x800000`은 파이프이며 `ignore_index`는 255다. [Stage 2 데이터 감사](../data_audit/stage2/STAGE2_REPORT.md) · [라벨 매핑](../data_audit/stage2/label_mapping.json) · [시험 ID와 분할 SHA-256](evaluation/evaluation_summary.json)

## 모델과 실행

| 모델 | 학습 목표 | 체크포인트 선택 | 시험 경로 |
| --- | --- | --- | --- |
| M0 · Clean U-Net | 마스크 CE + Dice, 파이프 CE 가중치 2 | 최대 검증 Pipeline IoU, 동률이면 최소 검증 손실 | 128×128 RGB → U-Net → 파이프 마스크 |
| M1 · simplified ConvDeepJSCC | 영상 복원 MSE | 10 dB에서 최소 검증 복원 MSE | 128×128 RGB → 1,024 복소 심볼 → AWGN → 복원 RGB → 동일 seed의 고정 M0 → 파이프 마스크 |

두 모델 모두 seed 42·43·44에서 AdamW로 24 epoch씩 학습했다. M1은 수신 SNR 10 dB의 복소 기저대역 AWGN에서 학습했다. 시험 환경의 provenance는 `CONTROLLED`이며 잡음 seed 29437과 이미지 ID를 사용해 조건 간 잡음 표본을 맞췄다. 송신 평균 복소 심볼 전력을 1로 정규화했고, 평가 15개 조건에서 1과의 차이는 4×10⁻⁸ 이하였다. CPU에서 Python 3.14.6과 PyTorch 2.15.0+cpu를 사용했다. [M0 예시 설정](seed42/clean/config_resolved.yaml) · [M1 예시 설정](seed42/image/config_resolved.yaml) · [평가 실행 로그](evaluation/run.json)

M0 한 배치 진단에서 실제 학습 영상 8장의 Pipeline IoU는 120 step 동안 0.1293에서 0.8957로 올랐다. 통과 기준은 0.80이었다. 정규 학습은 별도로 초기화했다. 저장한 체크포인트의 epoch를 각 검증 이력에서 다시 계산했고, M1에 연결된 M0의 SHA-256을 확인했다. 기존 `results/exp0/unet`, `results/exp1/unet`과 비교해 가중치 6개가 바이트 단위로 일치했고, 평가 지연을 제외한 공통 지표 18행을 재현했다. [한 배치 진단](seed42/clean/one_batch_overfit.json) · [체크포인트 검증](evaluation/checkpoint_validation.csv) · [검증 곡선](evaluation/validation_curves.png)

## 시험 결과

수치는 seed 3개의 평균 ± 표본 표준편차다. Pipeline IoU와 mIoU는 seed별로 유효 시험 픽셀의 혼동 행렬을 합산해 계산했다. PSNR과 SSIM은 영상별 값을 평균했다.

| 모델 | AWGN 시험 SNR | Pipeline IoU | mIoU | PSNR (dB) | SSIM |
| --- | ---: | ---: | ---: | ---: | ---: |
| M0 | — | 0.6731 ± 0.0149 | 0.7938 ± 0.0107 | — | — |
| M1 | 0 dB | 0.0818 ± 0.0137 | 0.4008 ± 0.0234 | 21.85 ± 0.05 | 0.7740 ± 0.0026 |
| M1 | 5 dB | 0.0686 ± 0.0117 | 0.4033 ± 0.0191 | 22.45 ± 0.13 | 0.8077 ± 0.0015 |
| M1 | 10 dB | 0.0607 ± 0.0129 | 0.4027 ± 0.0148 | 22.63 ± 0.17 | 0.8184 ± 0.0024 |
| M1 | 15 dB | 0.0562 ± 0.0127 | 0.4019 ± 0.0137 | 22.68 ± 0.18 | 0.8218 ± 0.0027 |
| M1 | 20 dB | 0.0554 ± 0.0113 | 0.4025 ± 0.0138 | 22.70 ± 0.18 | 0.8228 ± 0.0027 |

10 dB에서 파이프 픽셀 재현율은 M0의 0.8723에서 M1의 0.0970으로 낮아졌다. 0–20 dB에서 M1의 평균 PSNR과 SSIM은 상승했고 평균 Pipeline IoU는 하락했다. Seed 42의 시험 순서 첫·가운데·마지막 프레임에서는 복원 영상의 파이프 윤곽이 희미했고, 고정 M0의 파이프 예측이 영상 가장자리에 주로 나타났다. 그림의 정답과 두 모델의 예측은 같은 원본 RGB 위에 표시했다. 성능 범위는 단일 관측 구간, simplified ConvDeepJSCC, 고정 분할 수신기와 AWGN이다. [복원·분할 예시](evaluation/heldout_baseline_examples.png) · [예시 프레임 ID](evaluation/heldout_baseline_examples.json) · [seed별 원본](evaluation/metrics.csv) · [집계 CSV](evaluation/seed_summary.csv) · [프레임별 CSV](evaluation/per_frame.csv)

## 재현

프로젝트 루트에서 Stage 2 감사 파일과 `.venv`를 사용한다. 이번 실행은 `--seeds 42`, `--seeds 43`, `--seeds 44` 학습을 별도 프로세스로 실행한 후 `--runs results/stage4`를 평가했다. 다음 명령은 동일 조건을 새 경로에서 순차 실행한다.

```powershell
.\.venv\Scripts\python.exe scripts/train_stage4.py --out results/stage4_repeat
.\.venv\Scripts\python.exe scripts/evaluate_stage4.py --runs results/stage4_repeat
.\.venv\Scripts\python.exe -m pytest -q
```

학습 6회와 평가가 종료코드 0으로 완료됐다. Pytest는 45개 통과했고 CUDA 테스트 1개는 CPU 빌드에서 건너뛰었다. [seed 42 실행 로그](seed42/clean/run.json) · [seed 43 실행 설정](seed43) · [seed 44 실행 설정](seed44)
