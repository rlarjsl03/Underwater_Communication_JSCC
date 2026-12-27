# Stage 6 · Black 실측 CIR 기반 채널 불일치

2026-12-26에 Black receiver 0의 원본 `black.mat`과 Stage 3에서 재계산한 네 CIR bank의 SHA-256을 대조했다. Black surrogate에서 영상 복원형 M1과 태스크 지향형 P를 seed 42·43·44로 각각 24 epoch 재학습했다. Stage 5의 AWGN 학습 쌍을 그대로 불러 두 학습 조건을 비교했다. 새 Black 체크포인트 6개의 해시가 기존 `EXP-2`와 일치했고, 공통 평가 지표 180행과 프레임별 CSV 4,320행을 재현했다. [Stage 3 측정 감사](../channel_audit/stage3/STAGE3_REPORT.md) · [Stage 5 AWGN 비교](../stage5/STAGE5_REPORT.md) · [해시와 체크포인트 검증](comparison/evaluation_summary.json)

## CIR 창과 출처

Black 기록의 원본 CIR 출처는 `MEASURED`다. 중심 주파수 18 kHz, 대역폭 12.5 kHz, CIR snapshot 주파수 125 Hz인 36.552초 기록을 사용했다. 동일 기록의 추적 복원 CIR을 2,000 symbols/s의 0.5 ms 지연 격자로 양자화하고, 패킷 안에서 복소 탭 계수를 선형 보간했다. 이 모델의 provenance는 `DERIVED`이며 결과에서 `MEASURED-DERIVED SURROGATE`로 표기한다. [실제 입력과 해시](seed42/channel_audit.json) · [채널 통계와 모델 근사](comparison/channel_windows.csv)

| 사용 | Black 시간 구간 (s, 끝 제외) | CIR snapshot 수 | 관측 RMS 지연 중앙값 (ms) | 공통 Welch Doppler RMS (Hz) |
| --- | ---: | ---: | ---: | ---: |
| 학습 | 0.000–17.768 | 2,221 | 0.07669 | 2.076 |
| 검증 | 18.776–23.256 | 560 | 0.07651 | 1.985 |
| Nominal 홀드아웃 | 24.264–28.736 | 559 | 0.07683 | 1.069 |
| Late 홀드아웃 | 29.744–36.552 | 851 | 0.07716 | 0.908 |

창 사이 간격은 모두 1.008초다. 두 시험 창의 native RMS 지연 중앙값은 비슷했고, surrogate의 nominal 평균 탭 전력 중 약 99.4%는 지연 1·2심볼에, late에서는 약 94.5%가 지연 0심볼에 분포했다. 시간 상관 0.5의 첫 교차는 nominal 0.096 s, late 0.552 s였다. 동일한 0.5 Hz 분해능의 Doppler 통계와 양자화 후 탭 분포를 함께 해석한다. [창별 분위수](../channel_audit/stage3/window_statistics.csv) · [파형 가정 검사](../channel_audit/stage3/packet_checks.csv)

## 학습과 비교 조건

Stage 5 데이터 분할과 전처리, Stage 4 M0, seed별 학습 조건을 재사용했다. M1은 복원 MSE로 학습하고 RGB 복원 뒤 고정 M0로 파이프를 분할했다. P는 M0 인코더·헤드로 초기화하고 CE + Dice로 코덱과 공동 학습했다. 독립 검증 창에서 M1의 최소 복원 MSE와 P의 최고 Pipeline IoU를 기준으로 체크포인트를 선택했다. 선택된 epoch는 M1이 21·2·24, P가 22·22·20이다. [실행 설정 예시](seed42/black.yaml) · [모델 선택 기록](comparison/evaluation_summary.json)

두 학습 조건의 모델을 같은 순서의 SubPipeMini Chunk2 시험 영상 24장에 적용했다. 한 프레임은 128×128 RGB, 복소 심볼 1,024개, 평균 송신 복소 전력 1을 사용한다. 학습 수신 SNR은 10 dB, 시험 수신 SNR은 0·5·10·15·20 dB다. 같은 시험 창과 프레임에 대해 두 모델과 학습 조건이 같은 CIR 시작 인덱스와 표준화 잡음 표본을 사용했다. 채널로부터 얻는 부분은 복소 다중경로 응답이며, 잡음은 프레임별 수신 전력에 맞춘 `CONTROLLED` 복소 Gaussian이다. 평가 지표는 이 기저대역 링크와 제어된 수신 SNR에 대한 것이다. [시험 패킷 48개와 난수 seed](comparison/paired_cir_packets.csv) · [포함된 가정](../../docs/limitations.md)

## 시험 결과 · 수신 SNR 10 dB

표는 학습 seed 3개의 평균 ± 표본 표준편차다. 같은 seed 및 시험 채널 안에서 비교하는 효과를 별도로 계산했다.

| 학습 채널 | 시험 채널 | M1 Pipeline IoU | P Pipeline IoU | M1 PSNR (dB) | M1 SSIM |
| --- | --- | ---: | ---: | ---: | ---: |
| AWGN | AWGN | 0.0607 ± 0.0129 | 0.6644 ± 0.0541 | 22.63 ± 0.17 | 0.8184 ± 0.0024 |
| AWGN | Nominal | 0.1285 ± 0.0039 | 0.1296 ± 0.0179 | 16.72 ± 0.22 | 0.6777 ± 0.0199 |
| AWGN | Late | 0.1186 ± 0.0105 | 0.1549 ± 0.0414 | 16.26 ± 0.29 | 0.6617 ± 0.0273 |
| Black surrogate | AWGN | 0.0485 ± 0.0420 | 0.1901 ± 0.0786 | 19.56 ± 2.97 | 0.7478 ± 0.0861 |
| Black surrogate | Nominal | 0.0768 ± 0.0470 | 0.4589 ± 0.0292 | 19.72 ± 2.02 | 0.7681 ± 0.0399 |
| Black surrogate | Late | 0.0471 ± 0.0409 | 0.2931 ± 0.0425 | 19.61 ± 2.09 | 0.7662 ± 0.0508 |

- **Black 학습 후 창 이동.** P의 Pipeline IoU는 nominal에서 late로 이동하며 **−0.1658 ± 0.0343** 변했다. 15개 seed·SNR 쌍 모두 late에서 낮았다. 10 dB에서 M1의 짝지은 변화는 −0.0297 ± 0.0119다. [창별 지표와 짝지은 차이](comparison/paired_summary.csv)
- **학습 채널의 영향.** AWGN 학습에서 Black 학습으로 바꾸면 P는 nominal에서 **+0.3292 ± 0.0241**, late에서 **+0.1382 ± 0.0506** 높아졌다. AWGN 시험에서 P의 변화는 −0.4742 ± 0.1200이었다. 같은 nominal에서 M1의 평균 복원 PSNR은 16.72 dB에서 19.72 dB로 높아졌고 Pipeline IoU는 0.1285에서 0.0768로 낮아졌다. [학습 조건별 효과](comparison/paired_deltas.csv)
- **홀드아웃 해석.** AWGN 학습 P의 late−nominal 평균은 +0.0253 ± 0.0593이었다. 두 창의 성능 순서는 학습 채널에 따라 달라졌다. 비교 범위는 SubPipe 한 운항 블록과 별도로 측정한 Black 한 기록의 시간 창이다. 표준편차는 동일 시험 영상에 대한 학습 seed 변동이다. [전체 SNR·모델 지표](comparison/seed_summary.csv)

**Figure 4.** Pipeline intersection over union at 1,024 complex channel uses per frame, comparing models trained on AWGN and on a time-varying surrogate derived from the measured Black underwater-acoustic CIR. Each cell reports the mean of three training seeds on the same 24 held-out SubPipe frames. The tests use controlled receive SNR and either AWGN or one of two disjoint held-out time windows of the Black record. [Figure 4 PDF](comparison/mismatch_heatmap.pdf) · [Figure 4 PNG](comparison/mismatch_heatmap.png)

## 재현과 인계

CPU에서 PyTorch 2.15.0+cpu로 새 학습 6회, 평가 3회 및 집계를 종료코드 0으로 마쳤다. Pytest 46개가 통과했고 CUDA 테스트 1개는 CPU 빌드에서 건너뛰었다. 이번에는 `--seeds 42`, `--seeds 43`, `--seeds 44`를 별도 프로세스로 실행했다. 기본 명령은 새 경로에 세 seed를 순차 실행한다. [seed 42 평가 로그](seed42/evaluation/run.json) · [seed 43 프레임별 CSV](seed43/evaluation/per_frame.csv) · [seed 44 프레임별 CSV](seed44/evaluation/per_frame.csv) · [저자 B 인계](../../RESEARCH_HANDOFF.md)

```powershell
.\.venv\Scripts\python.exe scripts/run_stage6.py --stage5 results/stage5 --out results/stage6_repeat
.\.venv\Scripts\python.exe scripts/summarize_stage6.py --runs results/stage6_repeat --stage5 results/stage5
.\.venv\Scripts\python.exe -m pytest -q -rs
```
