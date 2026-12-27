# 연구 인계 자료

## 연구 질문과 논문 범위

LAUV가 촬영한 Cam0 RGB를 같은 복소 심볼 예산으로 전송할 때, 영상 복원 MSE로 학습한 경로와 파이프 분할 CE+Dice로 학습한 경로의 게이트웨이 IoU를 비교한다. 복소 기저대역의 AWGN과 별도 Black 기록에서 파생한 시변 채널을 평가했다. 실험은 AUV에서 수면 게이트웨이까지의 단일 링크에 해당한다. 멀티홉과 패킷 포워딩은 원고의 제안 아키텍처로 설명한다.

제출 마감은 공식 ComMag 공고 기준 2027-01-01이다. 정규 특집호 원고는 2단 7쪽, 5,500단어, 그림·표 합계 6개, 참고문헌 15개를 기준으로 편집한다. [투고 규정 대조](docs/submission_requirements.md)

## 최종 원고 자료

2026-12-27 KST의 감사에서 공개 SubPipe 시험 24장과 Black 파생 채널을 연결한 원고 수치를 재검증했다. 지표 273개를 프레임 기록에서 재계산하고 동일 AWGN 대조군의 재사용을 정리해 81개 조건을 표에 담았다.

[최종 실험 감사](FINAL_EXPERIMENT_AUDIT.md) · [81행 결과표](FINAL_RESULTS_TABLE.csv) · [원고용 실험 설정](EXPERIMENTAL_SETUP_FOR_PAPER.md) · [영문 그림 캡션](PAPER_FIGURES/README.md)

## 실제 자료와 메시지

데이터 범위는 **SUBPIPE_RANGE_SAMPLE**이며 Cam0와 label의 정확한 스템 정합 120쌍을 읽었다. 감사에서 확인한 원본 구간은 Chunk2이다.
Split 집계는 {'train': 71, 'excluded': 2, 'val': 23, 'test': 24}이며 교차 split 경계 5 s와 원본 파일·디코드 픽셀 해시를 확인했다.
원본 RGB 파일 크기 중앙값은 316,506 B다. 표본 프레임 간격 중앙값은 4.171 s다.
원 ZIP 중앙 디렉터리에는 Cam0 16,170개 및 정확 정합 560쌍이 있고 Cam0 타임스탬프 간격 중앙값은 33.0 ms다.

P0는 공개 CSV의 수심·고도·항법 상태 중 확인한 필드를 별도 디지털 메시지로 설계한다. SubPipe 공개 센서 값은 Cam0 시각에 선형 보간돼 있다. P1은 원 RGB 관측, P2는 학습한 feature [64,16,16]의 메모리 표현 65,536 B 및 codec 출력 k개 복소 심볼, P3는 학습·평가 기준 마스크다. 2 ksym/s의 가정에서 k=1024 payload는 0.512 s다. [임무/메시지 정의](docs/mission_and_message_spec.md) · [메시지 원표](results/data_audit/stage2/message_budget.csv)

| 환경 항목 | 확인한 범위 | 출처 구분 |
| --- | --- | --- |
| 탁도 | 동기 NTU 자료 없음 | UNAVAILABLE |
| 수온 | 수온 센서 확인 불가. Temperature의 °C 기록값은 수온 검증과 별개 | UNAVAILABLE |
| 염분 | 동시 관측 없음 | UNAVAILABLE |
| AUV 수심 | 중앙값 16.360 m | DERIVED |
| AUV 고도 상태 추정 | 중앙값 2.995 m | DERIVED |
| 센서 엔티티가 미확인인 온도 메시지 | 중앙값 21.351 °C | DERIVED |
| 물 기준 기기 속도 | 중앙값 0.847 m/s | DERIVED |
| 주변 잡음 | Black 적합 잡음 모델 α=2, 생성 실현의 대역 적분 0.82419 정규화 분산 | DERIVED |

[환경 감사 CSV](results/data_audit/stage2/environment_profile.csv) · [데이터·라이선스·해시](docs/data_sources.md)

## Black의 물리·채널 통계

Receiver 0에서 공식 unpack을 한 번 적용했다. 기록 36.552 s, CIR 4569 snapshot, 중심 18.000 kHz, 대역 12.500 kHz다.
RMS 지연 spread 중앙값 0.07676 ms, 전체 Doppler RMS 2.493 Hz, coherence time 0.080 s, PDP 상관 0.5 기준 coherence bandwidth 805.9 Hz다. 모두 이 기록에서 계산한 DERIVED 값이다.

| CIR 창 | 시간 범위 (s) | RMS delay 중앙값 (ms) | Doppler RMS (Hz · 공통 Welch) |
| --- | ---: | ---: | ---: |
| train | 0.000–17.768 | 0.07669 | 2.076 |
| val | 18.776–23.256 | 0.07651 | 1.985 |
| matched | 24.264–28.736 | 0.07683 | 1.069 |
| test | 29.744–36.552 | 0.07716 | 0.908 |

Stage 3에서 동일 CIR bank를 재현했다. 대역 내 H(f,t) 직접 상관의 0.5 교차는 830.1 Hz였다. 창별 guard 판정은 후속 파형 계획에 사용할 수 있다. [Stage 3 재감사](results/channel_audit/stage3/STAGE3_REPORT.md)

[CIR 분석 JSON](results/channel_audit/stage3/channel_profile.json) · [창별 분위수](results/channel_audit/stage3/window_statistics.csv) · [CIR](results/channel_audit/stage3/cir_heatmap.png) · [PDP](results/channel_audit/stage3/pdp.png) · [Doppler](results/channel_audit/stage3/doppler.png) · [Noise PSD](results/channel_audit/stage3/noise_psd.png)

## 모델과 비교 통제

M0는 128² RGB를 받는 소형 U-Net이다. 64×64와 32×32 skip map을 공간 재배열과 1×1 projection으로 각각 16×16의 16채널로 줄여 32채널 병목과 연결한다. 분할 head는 같은 feature에서 두 skip을 복원해 해당 해상도에 결합한다. M1은 Starter 기반 simplified ConvDeepJSCC의 복원 RGB를 동일 seed의 고정 M0 모델에 넣는다. P는 M0 encoder/head를 초기값으로 불러 feature JSCC codec과 함께 CE+Dice로 미세조정한다. M1은 MSE로 학습했다. P의 송신기는 RGB만 입력받는다. 공통 시험 영상·마스크, train SNR 10 dB, 동일 k, 프레임 평균 송신 전력 약 1, 이미지 ID 기반 noise 및 전파 seed를 사용했다.

M0 test Pipeline IoU 0.6731 ± 0.0149, mIoU 0.7938 ± 0.0107. AWGN training seeds [42, 43, 44]. 표의 ±는 여러 seed가 확보된 조건에서 표본 표준편차다.
Seed 42의 120-step 1-batch 진단 IoU는 0.8957였으며 기준은 0.80였다. 이 진단 가중치는 비교 모델 초기화에 사용하지 않았다.

Stage 4의 독립 재학습, 검증 체크포인트와 프레임별 복원·분할 진단을 보관했다. [Stage 4 보고서](results/stage4/STAGE4_REPORT.md)

## EXP-1 · AWGN

Stage 4 M0에서 초기화한 P를 재학습하고 기존 M1과 동일한 시험 프레임·잡음 표본으로 비교했다. [1,024 복소 심볼 재현 및 Figure 3](results/stage5/STAGE5_REPORT.md)

| k | 수신 SNR (dB) | M1 Pipeline IoU | P Pipeline IoU | M1 PSNR (dB) | M1 SSIM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 0 | 0.0984 ± 0.0031 | 0.6401 ± 0.0222 | 21.56 ± 0.38 | 0.7640 ± 0.0101 |
| 512 | 5 | 0.0872 ± 0.0082 | 0.6645 ± 0.0181 | 22.12 ± 0.43 | 0.8026 ± 0.0018 |
| 512 | 10 | 0.0768 ± 0.0065 | 0.6739 ± 0.0188 | 22.30 ± 0.45 | 0.8154 ± 0.0015 |
| 512 | 15 | 0.0732 ± 0.0065 | 0.6770 ± 0.0199 | 22.36 ± 0.46 | 0.8194 ± 0.0021 |
| 512 | 20 | 0.0733 ± 0.0062 | 0.6782 ± 0.0206 | 22.37 ± 0.46 | 0.8207 ± 0.0023 |
| 1024 | 0 | 0.0818 ± 0.0137 | 0.6353 ± 0.0544 | 21.85 ± 0.05 | 0.7740 ± 0.0026 |
| 1024 | 5 | 0.0686 ± 0.0117 | 0.6582 ± 0.0561 | 22.45 ± 0.13 | 0.8077 ± 0.0015 |
| 1024 | 10 | 0.0607 ± 0.0129 | 0.6644 ± 0.0541 | 22.63 ± 0.17 | 0.8184 ± 0.0024 |
| 1024 | 15 | 0.0562 ± 0.0127 | 0.6659 ± 0.0525 | 22.68 ± 0.18 | 0.8218 ± 0.0027 |
| 1024 | 20 | 0.0554 ± 0.0113 | 0.6663 ± 0.0517 | 22.70 ± 0.18 | 0.8228 ± 0.0027 |
| 2048 | 0 | 0.0936 ± 0.0114 | 0.6350 ± 0.0159 | 22.64 ± 1.55 | 0.7834 ± 0.0116 |
| 2048 | 5 | 0.0861 ± 0.0152 | 0.6488 ± 0.0161 | 23.09 ± 1.74 | 0.8110 ± 0.0050 |
| 2048 | 10 | 0.0823 ± 0.0179 | 0.6540 ± 0.0167 | 23.22 ± 1.82 | 0.8201 ± 0.0024 |
| 2048 | 15 | 0.0793 ± 0.0169 | 0.6560 ± 0.0170 | 23.26 ± 1.86 | 0.8229 ± 0.0023 |
| 2048 | 20 | 0.0781 ± 0.0166 | 0.6572 ± 0.0170 | 23.27 ± 1.87 | 0.8238 ± 0.0025 |

복소 심볼 1,024개와 수신 SNR 10 dB에서 P−M1의 짝지은 Pipeline IoU 차이는 0.6037 ± 0.0524였다.

AWGN에서 관측한 최대 짝지은 격차는 1,024심볼, 20 dB의 +0.6109 ± 0.0544였다. 1,024심볼에서 AWGN 학습 모델을 nominal 창에 옮기고 20 dB로 시험한 경우 평균 P−M1은 -0.0010였다. [짝지은 차이 원표](results/final_audit/paired_pipeline_iou.csv)

## EXP-2 · 불일치, k=1024 및 수신 SNR 10 dB

Black 원본과 bank를 대조한 뒤 두 모델을 재학습해 Stage 5의 AWGN 학습 쌍과 평가했다. [Stage 6 보고서와 짝지은 통계](results/stage6/STAGE6_REPORT.md)

| 학습 채널 | 시험 채널 | M1 Pipeline IoU | P Pipeline IoU |
| --- | --- | ---: | ---: |
| awgn | awgn | 0.0607 ± 0.0129 | 0.6644 ± 0.0541 |
| awgn | matched | 0.1285 ± 0.0039 | 0.1296 ± 0.0179 |
| awgn | mismatch | 0.1186 ± 0.0105 | 0.1549 ± 0.0414 |
| black_surrogate | awgn | 0.0485 ± 0.0420 | 0.1901 ± 0.0786 |
| black_surrogate | matched | 0.0768 ± 0.0470 | 0.4589 ± 0.0292 |
| black_surrogate | mismatch | 0.0471 ± 0.0409 | 0.2931 ± 0.0425 |

10 dB에서 Black surrogate 학습을 적용한 P의 평균 IoU는 nominal 0.4589, late holdout 0.2931, 짝지은 late−nominal 차이는 -0.1658 ± 0.0343였다. AWGN 학습 모델을 nominal 창에 적용하면 P는 0.1296, M1은 0.1285였다.

Nominal과 late는 한 Black 기록에서 실험 훈련이나 검증에 사용하지 않은 두 시간 창이다. AWGN과 Black의 학습 조건에 따른 차이는 Stage 6의 짝지은 통계에서 확인한다.

[EXP-0 Clean CSV](results/exp0/unet/metrics.csv) · [AWGN seed 42 CSV](results/exp1/unet/evaluation/metrics.csv) · [불일치 seed 42 CSV](results/exp2/unet/evaluation/metrics.csv) · [전 seed 매트릭스](results/experiment_matrix.csv) · [seed 요약](results/seed_metrics_summary.csv) · [파라미터 민감도](results/parameter_sensitivity.csv) · [실행 기록](results/execution_log.csv)

## 원고용 그림과 캡션

- Figure A는 실제 구현한 AUV 인코더, 기저대역 채널, 게이트웨이 분할기로 구성한다. [Figure A PDF](PAPER_FIGURES/figure_a_system_architecture.pdf)
- Figure B는 10 dB AWGN에서 복소 심볼 예산별 IoU와 seed 표준편차를 보여준다. [Figure B PDF](PAPER_FIGURES/figure_b_channel_uses.pdf)
- Figure C는 1,024심볼에서 두 학습 조건의 수신 SNR과 시험 채널별 IoU를 비교한다. [Figure C PDF](PAPER_FIGURES/figure_c_snr_and_channel_mismatch.pdf)

벡터 PDF, PNG 및 원고에 붙일 영문 캡션은 한 폴더에 있다. [영문 캡션](PAPER_FIGURES/README.md)

## 주장 범위와 저자 B 검토

관측 근거는 실제 AUV 영상에서 동일 심볼 예산의 두 설계를 비교한 결과와 Black surrogate의 시간 창 변화다. M1은 고정 분할기, P는 공동 미세조정을 사용하므로 손실함수의 독립 효과를 판단하려면 별도 대조가 필요하다. 전송량의 단위는 복소 심볼이며, 2 ksym/s의 페이로드 시간은 가정값이다. 학습 seed 표준편차는 같은 시험 블록의 변동이다.

초기 CNN 파일럿도 같은 시험 블록을 사용했다. 원고는 최종 평가를 단일 운항의 탐색적 시스템 비교로 보고한다. 저자 B는 그림과 원표에서 수치와 부호를 대조하고, SubPipe와 Black의 독립 출처 및 귀속 문구를 원고에 반영한다. 다음 검증은 독립 운항의 정합된 RGB·라벨과 독립 채널 기록에서 같은 조건을 적용하는 것이다. 복원 영상에 맞춰 분할기를 미세조정하는 대조 실험으로 학습 정책의 영향을 확인할 수 있다.

[재현 절차](README.md) · [분석 정의](docs/parameter_definitions.md) · [제약](docs/limitations.md)

실행 30개와 가중치 15개를 검증했다. [공통 시험 ID와 검증 범위](results/stage7/verification.json)

## 원고에서 확인할 1차 출처

- SubPipe 데이터 v3.0.1과 OCEANS 2024 원 논문. [Zenodo 데이터](https://zenodo.org/records/12666132) · [논문 DOI](https://doi.org/10.1109/OCEANS51537.2024.10682150)
- Underwater Acoustic Channel Repository v1.0 및 Black 측정 메타데이터. [저장소 DataCite](https://api.datacite.org/dois/10.5281/zenodo.21287414) · [Black 실험](https://uwa-channels.github.io/channels/black/)
- E. Bourtsoulatze, D. B. Kurka, D. Gündüz의 이미지 DeepJSCC. [기관 서지·DOI](https://discovery.ucl.ac.uk/id/eprint/10089480/)

위 온라인 서지와 귀속 안내의 대조일은 2026-12-26 KST다. [출처 상세](docs/data_sources.md)

공식 Black passband tone으로 replay/noisegen 경로를 점검했다. 수신 배열 shape는 [8360, 1]이며 심볼 복구 점검과 JSCC 지표는 없다. [통과대역 진단 로그](results/channel_audit/replay_diagnostic.json)
