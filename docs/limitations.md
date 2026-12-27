# 재현성 및 해석 한계

- 영상 실험 표본은 SubPipeMini v3.0.1 내 Chunk2 카메라 운항의 시간 블록에서 추출했다. 동일 프레임 파일·디코드 픽셀 SHA-256과 교차 split 5 s 경계를 확인했다. 이들 검사는 더 멀리 떨어진 유사 장면이나 하나의 파이프라인 지형에서 생기는 운항 상관을 제거하지 않는다.
- 실제 RGB와 라벨 120쌍을 사용했고 학습·검증·시험에는 각각 71/23/24장을 썼다. 공개 목록의 560개 정확 일치 쌍에서 규칙적으로 추출한 결과다. 시험 장면 변이 및 독립 운항이 제한되어 환경 구간별 태스크 추정과 해역 일반화가 어렵다. 학습 seed 42·43·44 간 표본 표준편차는 같은 시험 블록에 대한 변동이며 새 운항에 대한 신뢰구간이나 유의성 추정의 근거가 아니다.
- 설계 비교는 M1의 복원 MSE + 고정 Clean 분할기와 P의 CE+Dice + Clean 초기화 후 공동 미세조정이다. 목표·초기화·수신 경로가 동시에 달라진다. 두 모델의 차이를 손실 하나의 인과적 이득으로 귀속하려면 동일 초기화/미세조정 정책의 ablation이 필요하다.
- M0는 무전송 참조 성능이다. P가 일부 조건에서 M0보다 높을 수 있으며 M0 점수는 수학적 상한이 아니다. IoU는 합친 confusion matrix로 계산했고 class union이 0이면 그 클래스를 mean IoU 평균에서 제외했다. M1 체크포인트는 validation MSE로 선택했다. 시각 복원 PSNR이 증가해도 동일한 파이프 IoU 개선은 보장되지 않는다.
- CPU forward latency는 run마다 같은 타이머로 기록했다. 일부 학습을 병렬로 실행했으며, 이 시간은 통신까지 포함한 단말 지연이나 속도 우위의 근거가 아니다.
- nominal과 mismatch는 Black receiver 0의 같은 기록 안에서 분리한 시간 창이다. 학습과 평가 시 CIR snapshot은 중복되지 않으며 각 창은 약 1 s를 띄운다. 다른 해역, 현장 모뎀, 또는 실제 LAUV–수면 통신을 입증하려면 별도 시험이 필요하다.
- 2 ksym/s에서 delay 단위 0.5 ms는 native CIR의 0.04 ms보다 거칠다. Black train 창의 snapshot별 RMS 지연 중앙값은 약 0.0767 ms이며, 양자화된 surrogate의 창 평균 PDP RMS는 약 0.2602 ms다. 이 차이에는 시간 집계와 정렬 정의의 차이도 포함된다. 모든 창의 두 값과 에너지 보존 비율을 채널 프로파일에 함께 남겼다.
- 학습과 평가에 쓴 기저대역 테스트의 잡음은 서로 짝지은 복소 Gaussian 추출이다. Noise PSD를 맞춘 colored noise나 impulsive alpha-stable 평가로 해석할 수 없다. 신호에 맞춰 프레임 수신 SNR을 맞추므로 절대 감쇠가 성능 수치에 포함되지 않는다.
- 공식 replay 어댑터는 실수 파형과 시간·대역 조건을 검사한다. 심볼 경로는 polyphase 변조와 oracle peak 지연을 사용하며 송수신기 동기·등화가 검증되기 전에는 EXPERIMENTAL / NOT VALIDATED다. 실제 패킷 유효 처리량, field latency, relay 및 in-network forwarding은 연구 아키텍처 범위다.
- 온도 CSV의 °C 열에는 센서 엔티티가 없다. NTU와 염분은 동시 계측되지 않았다. WaterVelocity의 물 기준 기기 속도와 AUV Depth는 관측 맥락으로 보고하며 CNN이나 채널 파라미터 추정에 주입하지 않았다.
- 공개 센서 값은 프레임 시각에 보간돼 있다. CSV 행 간격 및 파일명 정합 오차로 원시 샘플링이나 센서 시계 오차를 추정할 수 없다. WaterVelocity의 크기에서 P95 1.052 m/s와 P99 48.080 m/s가 관측됐다. 유효 플래그가 없는 공개 CSV의 꼬리 값은 해류 및 음향 Doppler 추정에서 사용하지 않는다. [Stage 2 감사](../results/data_audit/stage2/STAGE2_REPORT.md)
