# Underwater Semantic JSCC 최종 실험 감사

**판정.** EXP-0/1/2의 실제 SubPipe 결과는 단일 운항 시험 블록에서의 탐색적 시스템 비교로 사용할 수 있다. 같은 데이터셋, 심볼 예산, 기저대역 수신 SNR과 시험 채널 난수에서 짝지은 비교가 재현됐다. 독립 운항 검증과 종단 간 실측 통과대역 JSCC 결과는 미완료다. 이번 감사에서는 모델을 재학습할 필요가 없었다. [최종 결과표](FINAL_RESULTS_TABLE.csv) · [원고용 실험 설정](EXPERIMENTAL_SETUP_FOR_PAPER.md) · [저자 B 인계](RESEARCH_HANDOFF.md)

자료 기준일은 요청의 2026-12-26이며 재검증 실행은 2026-12-27 KST에 했다. IEEE ComMag 특집호의 공식 마감은 **2027-01-01**이다. [공식 개별 공고](https://www.comsoc.org/publications/magazines/ieee-communications-magazine/cfp/edge-and-network-computing-underwater-communication) · [원고 기준 대조](docs/submission_requirements.md)

## 1. 실제 실험과 제외 범위

| 산출물 | 완료 상태와 사용 범위 |
| --- | --- |
| 실제 자료와 분할 | SubPipeMini v3.0.1 Chunk2의 Cam0–파이프 마스크 120쌍. 학습 71장, 검증 23장, 시험 24장, 경계 제외 2장. 원본 파일·디코딩 RGB SHA-256과 마스크 크기 정합을 확인했다. [감사](results/data_audit/stage2/STAGE2_REPORT.md) · [분할 CSV](results/data_audit/stage2/split_manifest.csv) |
| EXP-0 Clean Segmentation | M0 완료. 3개 seed 시험 IoU 0.6731 ± 0.0149, mIoU 0.7938 ± 0.0107. Seed 42의 실제 학습 영상 8장 한 배치 진단은 120 step 후 IoU 0.8957이었다. [M0 원표](results/stage4/evaluation/metrics.csv) · [한 배치 진단](results/stage4/seed42/clean/one_batch_overfit.json) |
| EXP-1 AWGN 및 k 스윕 | 실제 영상 M1/P 학습·평가 완료. 학습 수신 SNR 10 dB, 시험 0/5/10/15/20 dB, k=512/1,024/2,048, seed 42/43/44의 90개 평가 행. [Stage 5](results/stage5/STAGE5_REPORT.md) · [Figure B](PAPER_FIGURES/figure_b_channel_uses.pdf) |
| EXP-2 Black 채널 불일치 | 완료. AWGN·Black surrogate의 두 학습 조건, AWGN·nominal·late의 세 시험 조건, 5개 SNR에서 행 180개를 확인했다. k=1,024이며 두 실제 홀드아웃의 채널은 `MEASURED-DERIVED SURROGATE`다. [Stage 6](results/stage6/STAGE6_REPORT.md) · [Figure C](PAPER_FIGURES/figure_c_snr_and_channel_mismatch.pdf) |
| 공식 Black 실측 replay | 96 kHz로 샘플링한 18 kHz 실수 톤 80 ms를 replay/noisegen에 입력해 유한 배열 `[8360,1]`을 받았다. 수행 범위는 API 진단이다. JSCC 심볼 복구, 패킷 동기화 및 태스크 평가는 미완료다. `symbol_recovery_tested=false`, `jscc_metrics=null`이다. [진단 JSON](results/channel_audit/replay_diagnostic.json) · [실험적 어댑터](experiment/measured_replay.py) |
| 초기 plain-CNN 파일럿 | 실제 SubPipe로 실행했다. 원고 모델과 아키텍처가 달라 최종 정량표 및 그림에서 제외했다. 다만 파일럿과 최종 결과가 같은 시험 ID를 공유하는 개발 이력은 해석에 반영했다. [파일럿 로그](results/pilot_plain_cnn/execution_log.csv) |
| legacy synthetic 및 SUIM | `results/smoke`의 복원 실험은 합성 스모크 테스트다. `results/dashboard`의 95개 행과 해당 영향도 플롯의 출처도 합성 스모크다. 실제 SUIM 학습·평가는 기록되지 않았다. 이 산출물들은 원고 수치에서 제외했다. [옛 SUIM 실행 상태](results/experiment_summary.md) · [합성 대시보드 출처](results/dashboard/results_analysis.json) |
| 기타 설정·구현 | k=4,096 비교, 광학 열화 별도 실험, 소나 검출, Watermark 독립 음향 검증 및 멀티홉은 현재 원고 실험의 완료 결과에 포함되지 않는다. Starter의 가정 탭과 과거 파라미터 추천 YAML은 실측 모델 비교 지표의 출처에서 제외했다. [파라미터 문서](docs/parameter_definitions.md) · [기존 획득 범위](docs/data_sources.md) |

프로젝트 Python 소스 86개, 기존 `results/`의 CSV 206개, PNG 100개, PDF 6개, 체크포인트 73개 및 완료 실행 로그 110개를 목록화하고 형식 또는 내용을 점검했다. 73개 가중치는 원고 경로 27개, 그와 바이트가 같은 사본 15개, 실제 plain-CNN 파일럿 27개 및 합성 복원 4개였다. 원고 경로의 평가 설정과 검증 최적 epoch를 다시 대조했다. 전송 평가 폴더 12개와 M0를 거쳐 지표 273행을 프레임 기록 6,552행으로부터 재계산했다. AWGN 대조군의 중복 30행을 한 번만 집계해 seed 단위 관측 243행을 조건 단위 81행으로 정리했다. [검증 JSON](results/final_audit/audit_checks.json) · [경로별 인벤토리 및 해시](results/final_audit/inventory.csv)

저장 모델을 CPU에 재로드해 seed 42의 M0와 10 dB의 8개 M1/P 짝을 독립적으로 다시 추론했다. 각 모델·조건에서 같은 시험 영상 24장을 사용했고 IoU, mIoU, 적용 가능한 PSNR·SSIM과 픽셀 집계가 저장 CSV와 일치했다. 전체 테스트는 **48개 통과, CUDA 1개 건너뜀**이었다. [라이브 추론 검증](results/final_audit/audit_checks.json) · [재실행 명령](EXPERIMENTAL_SETUP_FOR_PAPER.md)

## 2. 비교 공정성과 데이터 누출

| 감사 항목 | 판정과 증거 |
| --- | --- |
| 시험군 및 전처리 | M0/M1/P의 시험 영상 ID와 순서 24개, 라벨 매핑과 실제 파일 해시가 일치했다. 마스크 nearest 리사이즈 및 공통 128×128 전처리를 적용했다. [검증 JSON](results/final_audit/audit_checks.json) |
| 복소 채널 사용량과 전력 | 각 비교에서 같은 `k`와 복소 배열 `[B,k]`를 확인했다. 평가 로그에서 단위 평균 송신 전력과의 최대 차이는 `5.96×10⁻⁸`이었다. 실제 가중치의 프레임별 재검사에서 최대 차이는 `2.38×10⁻⁷`이었다. [송신 점검](results/final_audit/audit_checks.json) |
| 수신 SNR과 난수 | 다중경로 성분 적용 직후의 프레임 신호 전력으로 잡음 크기를 설정했다. 시험 프레임 ID와 공통 seed 29437로 전파 및 표준화한 Gaussian 잡음을 따로 결정한다. 수신 10 dB 확인의 최대 오차는 `9.54×10⁻⁷ dB`, 표준화한 두 잡음의 최대 차이는 `8.53×10⁻⁷`이었다. 동일한 채널 창 48개 프레임·창 조합의 전파 인덱스와 난수 키를 대조했다. [패킷 추적](results/stage6/comparison/paired_cir_packets.csv) · [실측 파생 채널 코드](src/channels/surrogate.py) |
| 같은 지표와 차이가 있는 학습 정책 | 두 경로는 같은 마스크, 픽셀 혼동행렬, 클래스 정의 및 IoU 집계를 사용했다. M1은 MSE와 고정 분할기를 사용하고 P는 M0 초기화 및 CE + Dice 공동 미세조정을 사용한다. 효과는 완성된 두 경로의 차이로 보고한다. 목적함수만의 효과를 검증하려면 재구성 입력으로 동일 분할기를 적응시킨 대조가 필요하다. [공통 평가 루프](experiment/task_runs.py) · [모델 연결](src/models/task.py) |
| 프레임 및 라벨 누출 | 학습·검증·시험 사이 시간 그룹, 같은 파일 SHA-256, 같은 디코딩 RGB 해시의 교집합은 모두 0이다. 가장 가까운 교차 프레임은 7.510초 떨어져 있다. 마스크는 학습 및 지표에 연결되고 두 송신 경로의 입력은 RGB다. 저장된 최적 epoch는 검증 기준으로 다시 확인했다. [분할 검증](results/final_audit/split_checks.csv) · [최적 epoch 검증 예시](results/stage6/comparison/evaluation_summary.json) |
| 개발 단계 시험군 노출 | 같은 시험 블록의 plain-CNN 결과가 원고 U-Net 실험보다 먼저 저장돼 있다. 파일 단위 누출과 역할별 학습 마스크 검사는 통과했으나, 개발 종료까지 봉인된 시험이라는 주장은 제외한다. 새 운항 및 새 파이프 위치에 대한 확증은 새 분할에서 평가해야 한다. [파일럿 기록](results/pilot_plain_cnn/execution_log.csv) · [설계 변경 기록](IMPLEMENTATION_PLAN.md) |
| Black train/val/test 중복 | 같은 기록의 네 창을 별도 bank로 적용했다. 원본 SHA-256, 네 bank의 해시 및 창 경계를 확인했다. 각 창의 1.008초 간격과 시험 프레임별 CIR 시작·종료 범위가 기록돼 있다. [창 및 packet 범위](results/stage6/comparison/channel_windows.csv) · [Black 감사](results/channel_audit/stage3/STAGE3_REPORT.md) |

최종 표의 `channel_mismatch=NO`는 AWGN→AWGN 또는 Black 학습→nominal 홀드아웃의 참조 조건이다. Black의 nominal 창도 학습에 쓰지 않은 시간 구간이다. 시험 SNR이 학습 10 dB와 다른 조건은 SNR 변화로 별도 해석한다. 시험군이 같은 단일 운항 블록이라는 점과 seed 3개의 표본 표준편차를 모든 수치에 적용한다. [최종 결과표](FINAL_RESULTS_TABLE.csv)

## 3. 수중 데이터의 출처와 적용

| 확보·분석한 항목 | 실제 값과 provenance | 통신 평가에서의 역할 |
| --- | --- | --- |
| SubPipe AUV 수심 | 공개 `Depth.value` 16,170행. 중앙값 16.36 m, P05–P95 16.17–17.11 m, `DERIVED` Cam0 시각 보간 | 운항과 관측 상황 설명 |
| SubPipe 고도 | `EstimatedState.alt` 중앙값 2.995 m, P05–P95 2.867–3.148 m. 상태 추정 및 보간 `DERIVED`. 별도 DVL beam 중앙값 2.877–3.134 m | 운항 상태 설명. `dvl_filtered`의 헤더 단위는 미확인 |
| SubPipe 물 기준 기기 속력 | `WaterVelocity` 내보내기의 벡터 크기 중앙값 0.847 m/s, P05–P95 0.659–1.052 m/s, `DERIVED`. P99 48.080 m/s 극단값에 대한 유효 플래그는 미확보 | 관측 맥락 설명. 해류와 송수신 방사속도는 별도 미확보 |
| SubPipe 온도 메시지 | 파일의 °C 표기 중앙값 21.35, P05–P95 13.40–28.00, `DERIVED`. 센서 엔티티와 보정 물리 수온은 미확인 | 센서 필드 감사 |
| Black CIR | 18 kHz 중심, 12.5 kHz 명시 대역, 125 Hz CIR snapshot, 25 kHz native 지연 격자, 4,569 snapshot·36.552초. CIR `MEASURED`, 대역 `DATASET_METADATA` | Receiver 0의 드리프트 복원 CIR에서 시변 탭을 계산해 EXP-2에 적용 |
| 별도 Black 주변 잡음 | 공개 `black_noise.mat` 적합 모델 α=2 및 Fs=96 kHz는 `DATASET_METADATA`. 생성 실현의 11.75–24.25 kHz 대역 적분은 0.82419 정규화 분산, `DERIVED` | 잡음 모델의 대역 특성 분석. EXP-1/2의 잡음은 수신 SNR에 맞춘 `CONTROLLED` 복소 Gaussian |

SubPipe의 동시 탁도(NTU), 염분, 해류 벡터 및 보정 수온은 **UNAVAILABLE**다. Black의 원시 수중 잡음 샘플과 절대 음압 교정은 미확보다. SubPipe 원본 센서의 물리 취득과 공개 보간 CSV의 값은 구분했다. 실제 RGB와 라벨 외의 수심·고도·온도·속도·압력은 송신기와 채널 수치 계산에 전달하지 않았다. 2 ksym/s는 실험 제어 설정이다. [센서 출처와 결측](results/data_audit/stage2/environment_profile.csv) · [맞춤 잡음 PSD와 적분](results/channel_audit/stage3/noise_band_power.csv) · [파라미터 정의](docs/parameter_definitions.md)

| Black CIR 사용 창 | 시간 (s, 마지막 제외) | snapshot 수 | Native RMS 지연 중앙값 (ms) | Doppler RMS (Hz, 공통 0.5 Hz Welch bin) |
| --- | ---: | ---: | ---: | ---: |
| Train | 0.000–17.768 | 2,221 | 0.07669 | 2.076 |
| Validation | 18.776–23.256 | 560 | 0.07651 | 1.985 |
| Nominal | 24.264–28.736 | 559 | 0.07683 | 1.069 |
| Late | 29.744–36.552 | 851 | 0.07716 | 0.908 |

표의 지연·Doppler 통계는 `DERIVED`다. 양자화된 nominal bank 평균 전력의 99.39%는 지연 1·2심볼에 있고 late bank의 94.49%는 0심볼에 있다. Native RMS 중앙값은 비슷하고 시간 상관 0.5 기준은 nominal 0.096초, late 0.552초다. 창 간 태스크 차이는 탭 및 시간 변화가 함께 달라진 조건에서 관측됐다. 한 물리량에 대한 인과적 효과는 식별되지 않았다. [채널 창 CSV](results/stage6/comparison/channel_windows.csv)

## 4. 대표 성능과 최종 수치

수신 SNR 10 dB의 대표 행이다. `±`는 seed 42·43·44의 표본 표준편차다. 전체 조건, M1의 나머지 복원 지표와 mismatch 표시는 같은 형식의 [81행 결과표](FINAL_RESULTS_TABLE.csv)에 있다.

| 학습 → 시험 | 모델 | k | Pipeline IoU | mIoU | PSNR (dB) | SSIM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Clean RGB | M0 | 0 | 0.6731 ± 0.0149 | 0.7938 ± 0.0107 | — | — |
| AWGN → AWGN | M1 | 512 | 0.0768 ± 0.0065 | 0.4110 ± 0.0201 | 22.30 ± 0.45 | 0.8154 ± 0.0015 |
| AWGN → AWGN | P | 512 | 0.6739 ± 0.0188 | 0.7957 ± 0.0118 | — | — |
| AWGN → AWGN | M1 | 1,024 | 0.0607 ± 0.0129 | 0.4027 ± 0.0148 | 22.63 ± 0.17 | 0.8184 ± 0.0024 |
| AWGN → AWGN | P | 1,024 | 0.6644 ± 0.0541 | 0.7915 ± 0.0324 | — | — |
| AWGN → AWGN | M1 | 2,048 | 0.0823 ± 0.0179 | 0.4127 ± 0.0281 | 23.22 ± 1.82 | 0.8201 ± 0.0024 |
| AWGN → AWGN | P | 2,048 | 0.6540 ± 0.0167 | 0.7847 ± 0.0098 | — | — |
| Black surrogate → nominal | M1 | 1,024 | 0.0768 ± 0.0470 | 0.4247 ± 0.0206 | 19.72 ± 2.02 | 0.7681 ± 0.0399 |
| Black surrogate → nominal | P | 1,024 | 0.4589 ± 0.0292 | 0.6488 ± 0.0184 | — | — |
| Black surrogate → late | M1 | 1,024 | 0.0471 ± 0.0409 | 0.4082 ± 0.0065 | 19.61 ± 2.09 | 0.7662 ± 0.0508 |
| Black surrogate → late | P | 1,024 | 0.2931 ± 0.0425 | 0.5300 ± 0.0229 | — | — |

## 5. 원고에 쓸 수 있는 결론과 확장 한계

1. **같은 예산의 태스크 성능.** AWGN 학습·시험에서 P는 M1보다 Pipeline IoU가 높았다. 예산 3개, SNR 5개, seed 3개의 짝 45개 모두 같은 방향이었다. 1,024심볼/10 dB의 짝지은 차이는 **+0.6037 ± 0.0524**다. 비교 대상은 복원 MSE로 학습한 simplified DeepJSCC와 고정 M0 결합이다. [짝지은 차이](results/final_audit/paired_pipeline_iou.csv)
2. **가장 큰 차이.** 조사한 AWGN 조건에서 평균 P−M1 차이는 **1,024심볼/20 dB의 +0.6109 ± 0.0544**가 최대였다. P 자체의 최고 평균 0.6782 ± 0.0206은 **512심볼/20 dB**에서 관측됐다. 10 dB에서 P 평균은 512→1,024→2,048심볼 순서로 0.6739→0.6644→0.6540이었다. 이 범위에서는 심볼 수에 따른 P의 단조 개선을 관측하지 못했고, 최적 예산 선정의 근거는 단일 운항 평가에 한정된다. [Figure B](PAPER_FIGURES/figure_b_channel_uses.pdf) · [전체 조건](FINAL_RESULTS_TABLE.csv)
3. **채널 불일치.** AWGN 학습 P의 10 dB IoU는 AWGN 0.6644, nominal 0.1296, late 0.1549였다. Black 학습으로 전환하면 P가 nominal에서 **+0.3292 ± 0.0241**, late에서 **+0.1382 ± 0.0506** 개선됐고 AWGN 시험에서는 **−0.4742 ± 0.1200** 변했다. Black 학습 내부의 nominal→late 감소는 **−0.1658 ± 0.0343**이며 15개 seed·SNR 짝에서 모두 감소했다. AWGN 학습의 late−nominal 평균은 +0.0253 ± 0.0593이었다. [Figure C](PAPER_FIGURES/figure_c_snr_and_channel_mismatch.pdf) · [시험 창과 학습 채널의 짝지은 효과](results/stage6/comparison/paired_summary.csv)
4. **예외와 복원 지표.** AWGN 학습→nominal 시험 20 dB에서 평균 P−M1 IoU는 **−0.0010 ± 0.0221**이었다. 불일치 조건에서 P의 우위를 일률적으로 주장할 수 없다. 10 dB nominal에서 M1의 Black 학습 PSNR은 16.72→19.72 dB였고 IoU는 0.1285→0.0768이었다. 파이프 분할 목표에 복원 PSNR을 대리 지표로 쓰는 데 한계가 있다. [전체 모델 짝](results/final_audit/paired_pipeline_iou.csv) · [복원 CSV](results/stage6/comparison/seed_summary.csv)
5. **물리 적용과 남은 검증.** Black CIR의 지연 에너지·복소 위상·시변 탭이 EXP-2의 전파에 들어갔다. 센서값과 적합 잡음 모델은 관측·채널 분석에 별도로 사용했다. 평가는 제어 SNR의 복소 기저대역 링크, 단일 AUV 운항과 단일 Black 기록에 해당한다. 독립 운항·해역 일반화, 실제 JSCC 통과대역 심볼 복구, 실효 bps·지연·전력, 광대역 Doppler, 절대 전달 손실, 현장 배치 가능성 및 in-network 릴레이 성능은 후속 검증 항목이다. [실험 설정](EXPERIMENTAL_SETUP_FOR_PAPER.md) · [기존 한계](docs/limitations.md)

## 6. 인계 및 우선순위

제출용 경로는 **Figure A** 구현한 송수신 구조, **Figure B** 10 dB AWGN 심볼 예산 스윕, **Figure C** 학습·시험 채널과 수신 SNR 비교의 벡터 PDF다. 최종 CSV와 Figures B/C는 실제 시험 지표를 사용하고 Figure A는 구현 설명이다. 2019년 안내의 수치와 현행 2단 7쪽, 총 5,500단어, 그림·표 합계 6개 및 참고문헌 15개 기준의 차이는 별도 문서에 기록했다. [영문 캡션과 PDF](PAPER_FIGURES/README.md) · [투고 규정 대조](docs/submission_requirements.md) · [현행 지침](https://www.comsoc.org/publications/magazines/ieee-communications-magazine/policies-guidelines)

저자 B의 우선 작업은 보수적 범위의 결과와 정확한 데이터 귀속을 원고에 반영하는 것이다. 추가 확증을 위한 첫 순위는 **독립 운항에서 정합한 RGB·마스크로 시험을 한 번 복제**하는 것이다. 두 번째는 **M1 codec을 고정한 채 복원 RGB로 분할기를 미세조정하는 대조**다. 이 두 검증의 독립 시험군과 분할 정책은 결과 확인 전에 고정한다. 현재의 탐색적 비교에 필요한 실행 증거는 확보돼 있다. [저자 B 인계](RESEARCH_HANDOFF.md) · [데이터와 귀속](docs/data_sources.md)
