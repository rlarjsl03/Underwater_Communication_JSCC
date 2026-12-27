# 교수님 보고용 · Underwater Semantic JSCC

## ① 우리가 해결하려는 수중 통신 문제

잠수정이 촬영한 영상을 적은 수의 음향 심볼로 보내더라도, 수신 측에서 **파이프가 어느 픽셀에 있는지** 알아낼 수 있는가를 물었습니다. 파이프 점검 임무를 가정하고, 전송한 결과의 성공 여부를 정답 파이프 마스크와 대조했습니다. [임무 정의](docs/mission_and_message_spec.md) · [구현 구조](PAPER_FIGURES/figure_a_system_architecture.pdf)

## ② 실제 사용한 데이터셋과 환경 특징

실제 AUV 영상인 **SubPipeMini v3.0.1의 Cam0 RGB와 파이프 마스크 120쌍**을 확보했습니다. 한 운항의 Chunk2를 시간 블록으로 나눠 **학습 71장, 검증 23장, 시험 24장**을 쓰고 경계 **2장**을 뺐습니다. 수심·온도 메시지·물 기준 속력 등의 센서값은 관측 기록을 설명할 때 사용했습니다. 탁도, 염분, 보정 수온, 해류와 링크 방사속도는 미확보입니다. 음향 쪽은 별도의 **Black 실측 CIR**(전파 경로별 지연과 복소 이득을 담은 응답)을 사용했습니다. [분할 원표](results/data_audit/stage2/split_manifest.csv) · [센서 CSV 요약](results/data_audit/stage2/environment_profile.csv) · [Black 입력 기록](results/stage6/seed42/channel_audit.json)

## ③ 왜 이 데이터를 전송하려 했는가

영상 전체를 사람이 보는 것과 수신기가 파이프의 픽셀 영역을 얻는 것은 요구 정보가 다릅니다. SubPipe는 같은 프레임의 영상과 마스크를 제공하므로, 같은 전송 예산에서 어떤 송신 경로가 **파이프의 위치와 형상**을 수신 측에 더 잘 보존하는지 채점할 수 있습니다. 사용한 태스크는 파이프/배경의 픽셀 단위 분할입니다. [마스크 매핑](results/data_audit/stage2/label_mapping.json) · [실제 영상과 마스크](results/data_audit/stage2/sample_rgb_mask_overlay.png) · [평가 함수](src/task_metrics.py#L41)

## ④ 기존 DeepJSCC와 Semantic JSCC의 차이

비교 대조군 M1은 이 저장소의 simplified Image DeepJSCC입니다. 송신기는 RGB 복원용 표현을 보내고 수신기가 RGB를 복원하면, 그 영상에 고정된 분할기 M0를 적용합니다. P는 RGB에서 서로 다른 해상도의 특징을 추출해 심볼로 보내고 수신기에서 특징으로부터 파이프 마스크를 바로 얻습니다. M1의 학습 목표는 복원 영상의 픽셀 오차(MSE), P의 학습 목표는 파이프/배경 정답을 맞히는 분할 손실(가중 cross-entropy + Dice)입니다. 두 경로 모두 송신 입력이 RGB입니다. [영상 코덱](src/model.py#L11) · [Semantic Encoder](src/models/semantic_encoder.py#L25) · [모델 연결](src/models/task.py#L27) · [학습 손실](experiment/task_runs.py#L124)

## ⑤ 실제로 수행한 실험

| 실험 | 실행 내용과 근거 |
| --- | --- |
| **EXP-0 완료** | 원본 RGB를 M0로 직접 분할해 전송 경로가 없는 참조값을 얻었습니다. [Clean 지표](results/stage4/evaluation/metrics.csv) · [평가 로그](results/stage4/evaluation/run.json) |
| **EXP-1 완료** | 복소 기저대역 AWGN에서 수신 SNR 10 dB로 학습했습니다. 시험 SNR 0·5·10·15·20 dB, 프레임당 512·1,024·2,048 복소 심볼에서 M1/P를 비교했습니다. AWGN은 가산 백색 Gaussian 잡음이고, SNR은 수신 신호와 추가 잡음의 전력 비입니다. [전체 실행 조건](FINAL_RESULTS_TABLE.csv) · [SNR 그래프](results/stage5/comparison/iou_vs_snr.png) · [예산 그래프](PAPER_FIGURES/figure_b_channel_uses.pdf) |
| **EXP-2 완료** | 같은 시험 영상과 1,024심볼에서 AWGN/Black surrogate로 학습한 모델을 AWGN 및 Black의 nominal·late 시간 창에서 평가했습니다. Black은 실측 CIR에서 만든 **시변 기저대역 근사**를 사용했고, 각 수신 SNR은 제어했습니다. [실행 설정](results/stage6/seed42/evaluation/config_resolved.yaml) · [평가 CSV](results/stage6/comparison/metrics.csv) · [불일치 그래프](PAPER_FIGURES/figure_c_snr_and_channel_mismatch.pdf) |
| **EXP-3 코드만 구현됨** | 스타터의 특징 코덱 계약을 내보냈습니다. `mIoU_result`는 비어 있고 해당 번호의 독립 학습·평가 기록은 없습니다. 실제 Semantic JSCC 결과는 EXP-1/2에 있습니다. [EXP-3 인터페이스](results/parameter_analyzer/black/configs/exp3_interface.yaml) · [실험 결과표](FINAL_RESULTS_TABLE.csv) |

## ⑥ 결과가 어떻게 나왔는가

**Pipeline IoU**는 예측한 파이프 픽셀과 정답의 교집합을 합집합으로 나눈 값입니다. **mIoU**는 파이프와 배경 IoU의 평균입니다. 원본 RGB의 M0는 Pipeline IoU **0.6731 ± 0.0149**, mIoU **0.7938 ± 0.0107**이었습니다. 원본 M0는 수신 SNR이 정의되지 않는 참조입니다. AWGN 1,024심볼, 10 dB에서는 M1/P의 mIoU가 **0.4027 / 0.7915**였습니다. 같은 조건의 M1 복원 품질은 **PSNR 22.63 dB, SSIM 0.8184**였고, 저장 예시에서 복원 후 흐려진 파이프를 고정 분할기가 놓쳤습니다. PSNR은 픽셀 오차 기반 복원 지표이고 SSIM은 구조 유사도입니다. [Clean 원표](results/stage4/evaluation/metrics.csv) · [AWGN 지표](results/stage5/comparison/seed_summary.csv) · [복원 및 분할 예시](results/stage4/evaluation/heldout_baseline_examples.png)

## ⑦ 실제 개선이 확인된 부분

아래 세 비교는 **동일 시험 영상, 1,024심볼, 수신 10 dB**에서 수행했습니다. 각 차이는 해당 행에서 동일 시험 채널을 사용한 seed별 관측의 평균입니다. [AWGN 평가 설정](results/stage5/seed42/evaluation/config_resolved.yaml) · [Black 평가 설정](results/stage6/seed42/evaluation/config_resolved.yaml)

| 비교 | Pipeline IoU 변화 | 해석과 근거 |
| --- | --- | --- |
| AWGN 학습·시험에서 M1 → P | **0.0607 → 0.6644**, **+0.6037 / +60.37%p** | 같은 자원에서 태스크가 개선됐습니다. 전체 AWGN 예산·SNR·seed의 45개 짝에서 P가 높았습니다. [AWGN 원표](results/stage5/comparison/metrics.csv) · [전체 예산](FINAL_RESULTS_TABLE.csv) · [짝 차이](results/final_audit/paired_pipeline_iou.csv) |
| Black으로 학습하고 nominal에서 시험한 M1 → P | **0.0768 → 0.4589**, **+0.3821 / +38.21%p** | 두 모델 모두 Black train 창에서 학습한 뒤 동일한 nominal 홀드아웃에서 시험했습니다. 이 시변 multipath 근사에서도 태스크 우위가 관측됐습니다. [Black 원표](results/stage6/comparison/metrics.csv) · [짝 차이](results/stage6/comparison/paired_summary.csv) |
| nominal 시험을 고정하고 P의 학습만 AWGN → Black으로 변경 | **0.1296 → 0.4589**, **+0.3292 / +32.92%p** | 시험 채널과 같은 기록의 분리된 Black 학습 창을 사용했을 때 회복 폭을 측정했습니다. [Black 학습 변경의 짝 차이](results/stage6/comparison/paired_summary.csv) |

## ⑧ 개선되지 않았거나 검증되지 않은 부분

- **채널 불일치에 대한 보편적 우위는 확인되지 않았습니다.** 같은 k와 수신 10 dB에서 Black 학습 P를 nominal에서 late로 옮기면 **0.4589 → 0.2931**, **−16.58%p**였습니다. 같은 nominal 시험에서 AWGN 학습 모델의 20 dB 평균 P−M1은 **−0.10%p**였습니다. [불일치 원표](results/stage6/comparison/metrics.csv) · [짝 차이](results/stage6/comparison/paired_summary.csv)
- **동일 성능에서의 자원 절감률은 확인되지 않았습니다.** 비교한 각 조건은 M1/P의 심볼 수가 같았습니다. 여러 심볼 예산에서 평가했지만 목표 IoU를 만족하는 최소 예산을 각 모델에서 찾지 않았습니다. 실제 통신량, 지연, 전력 및 종단간 모뎀 성능도 미검증입니다. [시험한 예산](FINAL_RESULTS_TABLE.csv) · [채널 및 물리 한계](docs/limitations.md)
- **실측 통과대역 JSCC와 독립 운항 검증은 미완료입니다.** Black 공식 replay 실행은 실수 톤 입력·유한 출력의 진단 범위였습니다. SubPipe 초기 파일럿도 같은 시험 블록을 평가했습니다. 수온·수심 등 개별 환경값의 인과 효과, 복원 영상으로 M0를 적응시켰을 때의 차이 및 Semantic 구조의 개별 효과는 실험으로 분리하지 않았습니다. [Replay 로그](results/channel_audit/replay_diagnostic.json) · [파일럿 로그](results/pilot_plain_cnn/execution_log.csv) · [학습 구조](experiment/task_runs.py#L265)

## ⑨ 예상 기술 질문 10개와 답변

### 1. 학습할 때 파이프 정답을 송신기에 넣었나요?

송신기는 RGB만 받습니다. 마스크는 학습에서 예측과 비교하는 정답이자 평가 기준입니다. 수신기가 만든 클래스 점수에서 픽셀별 파이프 영역을 얻습니다. [배치 경로](experiment/task_runs.py#L130) · [평가 코드](experiment/task_runs.py#L190)

### 2. Semantic Encoder는 구체적으로 무슨 정보를 내보내나요?

경량 U-Net 인코더가 깊은 특징과 더 높은 해상도의 두 skip 특징을 합쳐 `64×16×16` 활성맵을 만들고, 코덱이 이를 정규화된 복소 심볼로 바꿉니다. skip은 경계 같은 공간 정보를 전달할 수 있는 앞층 연결입니다. 개별 채널의 의미는 따로 검증하지 않았습니다. [인코더](src/models/semantic_encoder.py#L25) · [코덱](src/feature_codec.py#L42) · [실제 배치 확인](results/stage5/seed42/gradient_probe.json)

### 3. 낮은 M1 IoU 때문에 비교가 과대해 보이는 것 아닌가요?

그래서 기준값, IoU 차이와 퍼센트포인트를 함께 보고합니다. 비교는 같은 프레임, 복소 심볼 예산, 수신 SNR과 채널에서 짝지었습니다. M1은 MSE 학습과 고정 M0를 결합했고 P는 분할 목표로 인코더와 수신 헤드를 함께 최적화했습니다. 관측된 이득은 구현한 두 전체 시스템 사이의 차이입니다. [조건 원표](results/stage5/comparison/metrics.csv) · [체크포인트와 잡음 대조](results/stage5/comparison/evaluation_summary.json) · [손실·훈련 루프](experiment/task_runs.py#L265)

### 4. 24장, seed 3개면 결과가 일반화된다고 볼 수 있나요?

같은 운항의 마지막 시간 블록 24장을 사용했고, 분할 사이 중복 해시와 그룹 중복이 없음을 확인했습니다. seed 3개의 표준편차는 같은 영상에서 학습 시작 조건을 바꾼 변동입니다. 같은 시험 블록으로 파일럿도 진행했으므로 독립 운항 일반화는 미검증입니다. [누출 검사](results/data_audit/stage2/split_leakage_checks.csv) · [파일럿 로그](results/pilot_plain_cnn/execution_log.csv) · [시험 ID](results/final_audit/audit_checks.json)

### 5. 수온·수심·탁도·염분은 채널 계산에 어떻게 들어갔나요?

SubPipe 수심과 온도 메시지는 통계를 작성하는 데 썼습니다. 보정 수온과 염분·탁도는 미확보입니다. 평가 채널은 Black 기록의 복소 탭과 제어 잡음으로 구성됐으며 SubPipe 센서를 음속, 흡수율 또는 다중경로 지연 계산의 입력으로 받는 경로가 없습니다. [환경표](results/data_audit/stage2/environment_profile.csv) · [채널 코드](src/channels/surrogate.py#L80)

### 6. 무엇을 실측 Replay라고 부를 수 있나요?

Black의 공식 소프트웨어 Replay는 실수 톤으로 실행한 API 진단까지 확인했습니다. JSCC 성능표의 채널은 Black CIR을 심볼 지연 격자로 근사한 시변 기저대역 모델입니다. 실측 원본의 출처는 당시 검사 로그에 남아 있고 현 체크아웃에서는 가공 bank를 직접 확인할 수 있습니다. [톤 Replay](results/channel_audit/replay_diagnostic.json) · [원본 검사](results/channel_audit/stage3/inspect.json) · [평가 bank](results/stage6/comparison/channel_windows.csv)

### 7. Doppler와 잡음은 실제 잠수정의 운동·소음을 쓴 건가요?

Doppler 통계는 Black 복소 CIR의 시간 변화에서 계산했습니다. EXP-2의 채널은 그 탭을 시간 보간하며, SubPipe의 물 기준 속력 측정치를 입력받지 않습니다. Black 잡음 파일은 통계 적합 모델이고 별도 분석·톤 진단에 사용했습니다. 성능표의 잡음은 수신 SNR을 맞춘 복소 AWGN입니다. [Doppler 통계 코드](analysis/channel_profile.py#L44) · [잡음 모델 분석](results/channel_audit/stage3/noise_band_power.csv) · [성능 평가의 잡음 적용](src/channels/surrogate.py#L92)

### 8. 복소 심볼 1,024개를 실제 비트율로 말할 수 있나요?

1,024는 이미지당 복소 채널 사용 횟수입니다. 설정의 2,000 symbols/s를 적용하면 payload 시간은 0.512초입니다. 파일럿, 필터, 패킷 경계, 동기화와 같은 물리 계층 비용은 이 계산 밖에 있으며 실효 bps는 미측정입니다. [실행 설정](configs/baseline_awgn.yaml) · [메시지 예산 원표](results/data_audit/stage2/message_budget.csv)

### 9. 채널이 달라졌을 때의 하락은 어느 물리량 때문인가요?

해당 창에서 경로별 전력 분포, 복소 위상의 시간 변화, 시간 상관이 함께 바뀌었습니다. 두 홀드아웃의 원 CIR RMS 지연 중앙값은 비슷하지만 근사 후 탭 분포가 달랐습니다. 특정 요인의 영향을 고립시키는 실험은 하지 않았으므로 창을 바꾼 전체 효과를 보고합니다. [창별 tap 통계](results/stage6/comparison/channel_windows.csv) · [창 변화량](results/stage6/comparison/paired_summary.csv)

### 10. mIoU와 PSNR 중 무엇을 보고해야 하나요?

파이프 점검 성능은 파이프 IoU를 먼저 봅니다. mIoU는 배경까지 같은 비중으로 보며, PSNR·SSIM은 M1의 RGB 복원 품질을 설명합니다. 실제로 nominal 10 dB에서 M1을 Black으로 학습하면 PSNR이 **16.72 → 19.72 dB**였지만 파이프 IoU는 **0.1285 → 0.0768**로 내려갔습니다. [지표 계산](src/task_metrics.py#L41) · [실제 PSNR·IoU 집계](results/stage6/comparison/seed_summary.csv)

[상세 실험 설명](EXPERIMENT_EXPLAINED_KO.md) · [환경 데이터 근거](ACTUAL_DATA_FEATURES.md) · [전 조건 성능표](PERFORMANCE_COMPARISON.md) · [실험별 실행 증거](EXPERIMENT_EVIDENCE.csv)
