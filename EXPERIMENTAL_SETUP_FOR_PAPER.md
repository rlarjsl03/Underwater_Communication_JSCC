# 원고용 실험 설정

본 실험은 실제 LAUV가 취득한 SubPipeMini Cam0 영상에서 동일한 복소 심볼 수로 파이프 분할을 수행하는 두 경로를 비교한다. 영상 복원형 M1은 수신 영상에 고정 분할기를 적용하고, 태스크 지향형 P는 송신 영상에서 추출한 특징을 전달해 게이트웨이에서 마스크를 예측한다. 실제 AUV 영상과 별도로 측정한 Black 채널을 사용한 복소 기저대역 평가다. [임무와 메시지](docs/mission_and_message_spec.md) · [감사와 해석 범위](FINAL_EXPERIMENT_AUDIT.md)

## 관측 자료와 분할

- SubPipeMini v3.0.1의 단일 Chunk2에서 원래 Cam0 타임스탬프와 파이프 마스크가 정확히 짝지어진 120쌍을 사용했다. 표본은 시간순 다섯 블록이다. TimeBlock0–2에서 71장을 학습하고 TimeBlock3에서 23장을 검증하고 TimeBlock4에서 24장을 시험했다. 다른 분할과 5초 이내인 두 경계 프레임을 제외했다. 채택 후 최소 교차 분할 간격은 7.510초다. [분할 manifest](results/data_audit/stage2/split_manifest.csv) · [분할 검증](results/final_audit/split_checks.csv)
- 원본 RGB 해상도는 2704×1520이다. RGB는 128×128로 bilinear 리사이즈하고 `[0,1]`로 스케일했다. 마스크는 nearest로 리사이즈했다. 원본 라벨의 0은 배경에, 인덱스 1과 RGB `#800000`은 파이프에 대응하며 손실 및 지표의 ignore index는 255다. 수평 반전은 학습 시에만 영상과 마스크에 함께 적용했다. [로더](data_adapters/subpipe_segmentation.py) · [라벨 매핑](results/data_audit/stage2/label_mapping.json)
- 동일 파일과 디코딩 RGB 픽셀의 SHA-256, 시간 그룹 및 마스크 정합을 확인했다. 파일럿과 최종 설계가 같은 시험 블록을 사용했으므로, 논문에서 이 블록에 대한 결과는 탐색적 비교로 기술한다. 개발 순서로부터 독립적인 확증 시험은 별도 운항 자료에서 이뤄져야 한다. [Stage 2 감사](results/data_audit/stage2/STAGE2_REPORT.md) · [개발 단계의 실험 기록](IMPLEMENTATION_PLAN.md)

## 모델, 학습과 체크포인트

| 모델 | 경로 | 학습 및 체크포인트 |
| --- | --- | --- |
| M0 Clean Segmentation | 128×128 RGB → 소형 U-Net 인코더 → 분할 헤드 | 파이프 가중 CE + Dice. 검증 Pipeline IoU 최대, 동률이면 태스크 손실 최소 |
| M1 Image DeepJSCC | RGB → ConvDeepJSCC → 복소 채널 → 복원 RGB → 동일 seed에서 학습한 고정 M0 | 전송 모델을 RGB MSE로 학습. 검증 복원 MSE 최소. Starter 기반 simplified DeepJSCC |
| P Semantic JSCC | RGB → 의미 특징 → 송신 FeatureJSCCCodec → 복소 채널 → 수신 FeatureJSCCCodec → 분할 헤드 | 동일 seed M0의 인코더와 분할 헤드로 초기화한 뒤, 새 코덱과 CE + Dice로 공동 미세조정. 검증 Pipeline IoU 최대, 동률이면 태스크 손실 최소 |

P의 의미 특징은 영상당 `64×16×16`이다. `32` 병목 채널과 재배열한 두 U-Net skip의 `16+16` 채널을 하나로 합쳤다. Codec이 전체 표현을 `k`개의 복소 심볼로 보낸다. 게이트웨이의 분할 헤드는 `[B,2,128,128]` logits을 출력한다. 학습 마스크는 태스크 손실에, 평가 마스크는 지표 계산에 전달한다. 송신 인코더 인자는 RGB 텐서다. [모델 연결](src/models/task.py) · [Feature codec](src/feature_codec.py) · [Figure A](PAPER_FIGURES/figure_a_system_architecture.pdf)

세 seed는 42·43·44, `batch_size=8`, `epochs=24`다. AdamW 가중치 감쇠는 `1e-4`, 학습률은 M0 `0.002`, M1/P `0.0015`다. CE 파이프 가중치는 `2.0`이다. 학습 중 프레임별 채널 추출에는 학습 seed와 epoch를 사용했다. 검증 잡음 seed는 `3201`, 시험 잡음 seed는 `29437`이다. M1/P의 채널·심볼 예산은 같게 통제했고, 초기 가중치와 분할기 고정 여부 및 최적화 목표는 각 경로의 설계에 해당한다. [학습·평가 공통 코드](experiment/task_runs.py) · [M0 설정 예시](results/stage4/seed42/clean/config_resolved.yaml) · [P AWGN 설정 예시](results/stage5/seed42/semantic/config_resolved.yaml) · [Black 설정 예시](results/stage6/seed42/black.yaml)

## 채널 및 전송 예산

| 비교 | 학습 채널 | 시험 채널 | k (복소 심볼/프레임) | SNR (dB) |
| --- | --- | --- | ---: | --- |
| EXP-0 | 채널 없음 | 원본 RGB | 0 | 해당 없음 |
| EXP-1 | AWGN | AWGN | 512, 1,024, 2,048 | 학습 10, 시험 0·5·10·15·20 |
| EXP-2 | AWGN 또는 Black train 창에서 파생한 surrogate | AWGN, Black nominal 또는 late 홀드아웃 | 1,024 | 학습 10, 시험 0·5·10·15·20 |

송신 심볼은 프레임별 평균 복소 전력이 1이 되도록 정규화한다. 유효 수신 SNR은 잡음을 더하기 직전의 채널 출력 평균 복소 전력과 더한 잡음 전력의 비율로 설정한다. 같은 채널과 시험 프레임에서 M1/P 및 두 학습 조건은 동일 전파 시작 인덱스와 표준화한 복소 Gaussian 잡음을 사용한다. 잡음의 진폭은 각 모델 출력이 겪은 채널의 프레임 전력에 맞춰 설정한다. 거리별 감쇠와 신호 대비 환경 잡음의 절대 크기는 이 SNR 제어 범위에서 별도로 추정할 수 없다. [AWGN 구현](src/channel.py) · [채널 seed와 보간](src/channels/surrogate.py) · [시험 패킷 추적](results/stage6/comparison/paired_cir_packets.csv)

Black receiver 0에 공식 `unpack`을 한 번 적용해 복소 CIR의 공통 추적 정보를 복원했다. 이 기록은 18 kHz 중심, 12.5 kHz 명시 대역, 125 Hz CIR snapshot, 25 kHz native 지연 격자에서 36.552초다. 지연을 제어된 2,000 symbols/s의 0.5 ms 격자로 양자화하고, 노이즈 보정 탭 에너지를 합쳐 가장 강한 native 탭의 위상을 유지했다. 평균 전력이 최고 탭보다 30 dB 낮은 기준 아래의 bin을 제거하고, 복소 탭 계수를 시간 표본 사이에서 선형 보간했다. 학습용 train과 체크포인트 선택용 val, 두 시험 창은 1.008초씩 떨어져 있다. 탭 지연은 패킷 내부에서 적용하고 입력과 출력의 심볼 수를 `k`로 유지한다. [채널 모델 추정](analysis/channel_profile.py) · [CIR 통계·근사 오차](results/channel_audit/stage3/STAGE3_REPORT.md)

`k`의 단위는 프레임당 복소 채널 사용 횟수다. 가정 심볼율 2,000 symbols/s의 페이로드 시간은 `k=512/1024/2048`에서 각각 `0.256/0.512/1.024초`다. 파일럿, 동기화, 펄스 성형 과도 구간, 가드, FEC 및 재전송을 포함한 링크 시간에는 별도 모뎀 검증이 필요하다. Black의 12.5 ksym/s 송신 프로브는 측정 기록의 메타데이터다. [전송량 감사](results/data_audit/stage2/message_budget.csv) · [파형 후보의 제약](results/channel_audit/stage3/packet_checks.csv)

## 지표와 재현

Pipeline IoU는 한 seed·조건에서 공통 시험 24장의 유효 픽셀 혼동행렬을 먼저 합친 뒤 파이프 `TP/(TP+FP+FN)`로 계산했다. mIoU는 유효한 클래스 IoU의 평균이다. M1의 PSNR·SSIM은 `[0,1]`의 원본과 복원 RGB에서 영상별로 계산한 값을 평균했다. SSIM은 11×11 Gaussian 창과 σ 1.5를 사용한다. 표의 평균 및 표본 표준편차는 학습 seed 3개에 대한 값이다. 짝지은 차이는 동일 seed의 차이를 먼저 계산한 뒤 집계했다. [분할 지표](src/task_metrics.py) · [복원 지표](src/metrics.py) · [최종 결과표](FINAL_RESULTS_TABLE.csv)

2026-12-27 KST에 Windows, Python 3.14.6, PyTorch 2.15.0+cpu에서 저장된 가중치로 감사했다. 공식 UWA 라이브러리는 Stage 3에서 검증한 `uwa-channels` 0.10.0이다. 프로젝트 루트에서 아래 명령은 별도 폴더에 표·그림을 내보내고 기존 체크포인트로 검증한다. [기존 학습과 검증 순서](README.md) · [검증 실행 JSON](results/final_audit/run.json)

```powershell
.\.venv\Scripts\python.exe scripts/final_experiment_audit.py --out results/final_recheck/paper --audit-out results/final_recheck/checks
.\.venv\Scripts\python.exe -m pytest -q -rs
```

SubPipe 영상·마스크와 Black 기록은 서로 다른 관측 출처다. SubPipe 보간 센서값은 관측 맥락의 감사에 사용했다. Black CIR에서 계산한 탭과 시간 변화만 음향 경로에 적용했고, 별도 Black 적합 잡음 모델은 독립 분석했다. [데이터와 귀속](docs/data_sources.md) · [환경 감사표](FINAL_EXPERIMENT_AUDIT.md)
