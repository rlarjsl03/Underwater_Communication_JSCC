# 관측값과 채널 파라미터의 정의

| 항목 | 산출법과 실험 역할 |
| --- | --- |
| 탁도 | NTU 실측·영상 정합이 있어야 물리적 층화가 가능하다. SubPipeMini에서 해당 관측을 찾지 못했다. 대비 변화는 별도의 합성 열화로 정의할 수 있으며 NTU에 수치 매핑할 근거가 없다. |
| 수온 | 음속과 흡수에 관여한다. SubPipe Temperature.csv의 열에 °C가 명시돼 있으나 기기와 센서 엔티티가 빠져 있다. 보고값의 수치 분포만 사용한다. |
| 염분 | 온도·압력과 함께 음속 프로파일을 제약한다. 실험 영상과 동시 염분은 확보하지 못했다. |
| 수심 | SubPipe Depth.value는 AUV 깊이다. DVL beam 값은 하부 거리, Black Tx/Rx 깊이와 해저 깊이는 별개 항목이다. Pressure.csv 수치는 헤더 hpa를 그대로 보존했으며 단위 검증 없이 정수압으로 변환하지 않았다. |
| 해류 및 상대속도 | IMC WaterVelocity의 x/y/z는 물에 대한 기기 속도 성분이다. 수중 음향 Doppler를 예측하려면 송수신 경로의 방사 방향 성분이 필요하다. 자세와 위치는 EstimatedState 추정값이며 학습·추론 입력에서 제외했다. [IMC 센서 정의](https://lsts.pt/docs/imc/master/Sensors.html) · [IMC 항법 정의](https://lsts.pt/docs/imc/master/Navigation.html) |
| 주변 잡음 | Black의 alpha, beta는 현장 수중 소음에 적합시킨 모델 파라미터다. PSD는 noisegen seed 42로 생성한 샘플에서 Welch로 추정했다. Alpha=2에서 유한 분산의 일반적 PSD 및 SNR 해석이 가능하다. Alpha<2에서는 유한 표본의 스펙트럼 진단과 분포의 분위수를 따로 해석한다. |
| PDP | 공식 unpack으로 공통 위상 및 지연 드리프트를 한 번 복원한 receiver 0의 원시 평균 E_t[\|h(τ,t)\|²]다. 지연 축은 unpack 내부 배열 인덱스를 fs_delay로 나눈 상대 좌표다. |
| 지연 통계 | snapshot별 전력 하위 25% 분위수를 지수 전력 모델의 noise-floor로 환산한다. Floor의 +6 dB 및 peak의 −30 dB를 모두 넘는 양의 잡음 보정 전력을 유지한다. Mean Excess Delay는 첫 유효 tap에서부터 전력 가중 평균이다. RMS Delay Spread는 지연의 가중 표준편차다. 최대 유의 excess delay는 최후와 최초 유의 tap 간 차이다. 빈 snapshot은 결측이다. |
| 주파수 선택성 | H(f,t)는 unpack한 지연축 FFT이며 공식 대역으로 제한했다. PDP를 Fourier 변환해 얻는 상관 크기의 0.9/0.5 첫 교차를 Bc로 보고한다. 무보정 평균 PDP와 snapshot별 floor 보정 RMS는 서로 다른 연산이며 Bc는 이의 직접 환산값이 아니다. |
| 시간 변화 및 Doppler | 상위 전력 지연 bin 최대 3개에 대해 복소 Welch PSD를 계산한다. Peak 대비 −30 dB 범위의 centroid와 중심 RMS를 사용한다. 상관은 평균을 제거하지 않은 복소 자기상관 크기이며 0.5 첫 교차가 coherence time이다. 충분한 time sample이나 교차가 없으면 결측 또는 관측 lag 하한을 표시한다. Nyquist는 62.5 Hz, Black 전체 기록의 Welch 간격은 약 0.122 Hz다. 공통 위상, 여러 경로 운동, 추정 잡음의 기여는 단일 수신기에서 분리할 수 없다. |
| 대역과 샘플율 | Black의 carrier 18 kHz, 음향 대역 11.75–24.25 kHz, CIR delay 격자 25 kHz, snapshot 125 Hz, 잡음 모델 96 kHz는 서로 다른 값이다. |
| 심볼 및 전송 시간 | k는 복소 채널 사용 수다. 메모리에서 complex64는 8 B/심볼이다. 제어한 2,000 symbols/s에서 k=1024의 payload만 0.512 s다. 펄스·pilot·동기화·guard·FEC 비용은 별도다. 대역 검사는 가정 RRC roll-off 0.25에서 2.5 kHz를 사용한다. |
| 유효 수신 SNR | 복소 기저대역 잡음을 프레임별 평균 복소 신호/잡음 전력비에 맞춰 조정한다. 깨끗한 전파 신호 기준의 수신 SNR 제어이므로 절대 링크 감쇠 및 거리별 link budget 평가를 포함하지 않는다. |

## 서로 다른 측정의 적용

포르투 인근 SubPipe 전용 관측과 마리아나 해구 Black 음향 기록은 독립 출처다. NTU, 온도, 염분 또는 차량 깊이에서 Black CIR을 결정하지 않는다. Surrogate는 Black의 복소 snapshot에 기초해 지연 bin을 0.5 ms 단위로 반올림하고 노이즈 보정 에너지를 합친다. 한 bin의 위상은 snapshot에서 가장 강한 native tap의 위상이다. −30 dB 미만 평균 에너지 bin을 제거하며 시간 snapshot 사이의 복소 계수는 선형 보간한다. 시간에 따른 근사 진단은 홀수 인덱스 snapshot을 빼고 양쪽 짝수 snapshot으로 복원했을 때의 상대 RMS 오차다. 125 Hz 사이에 기록되지 않은 경로 변화는 직접 비교할 수 없다. 경로 간 위상 상쇄, fractional delay, 기기 pulse shaping, 절대 타이밍, 광대역 Doppler scaling은 이 근사의 성능 범위 밖이다.

MEASURED는 원본 센서·CIR 값, DERIVED는 통계·계산 결과, DATASET_METADATA는 데이터 문서·파일 헤더의 선언, CONTROLLED는 제어 실험 설정, ASSUMED는 물리/메시지 예산 가정, SYNTHETIC은 검증 입력, UNAVAILABLE은 증거를 확보하지 못한 항목을 뜻한다. 생성한 Noise PSD와 Black 기반 tap bank는 DERIVED이며, 모델 비교의 채널 표기는 **MEASURED-DERIVED SURROGATE**다.

## Stage 3 보강 검사

직접 주파수 상관은 측정 대역 내 복소 H(f,t) bin 쌍의 켤레 곱 합을 두 쪽의 에너지로 정규화한다. 원래 bin의 절반 이상이 겹치는 주파수 차이까지 검사한다. Black receiver 0에서 0.5 기준 830.1 Hz였고 PDP Fourier 근사는 805.9 Hz였다. 시간 창을 비교할 때는 공통 250-snapshot Welch 창과 0.5 Hz 간격을 사용했다. [Stage 3 통계](../results/channel_audit/stage3/STAGE3_REPORT.md)

Guard 검사는 관측 p95 최대 유의 excess delay를 심볼 구간으로 올림한 값과 유지된 surrogate 마지막 탭 인덱스 중 큰 값을 사용한다. 학습 창에서 선정한 2심볼 guard로 검증·nominal 홀드아웃을 검사하면 1심볼이 부족하다. 네 창을 확인하고 산정한 3심볼은 별도로 기록한 파형 계획 후보다. [패킷 제약 CSV](../results/channel_audit/stage3/packet_checks.csv)
