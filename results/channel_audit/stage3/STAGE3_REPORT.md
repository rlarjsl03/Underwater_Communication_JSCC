# Stage 3 · Black 실측 채널 재감사

2026-12-23 KST에 로컬 Black CIR과 대응 잡음 모델을 공식 Python 라이브러리 0.10.0으로 다시 읽었다. CIR은 4,569 snapshot, 8수신소자, 176지연 bin이며 receiver 0에 공식 unpack을 적용하니 지연 bin이 197개였다. 원본 기록 시간은 36.552 s다. 기록 중심 주파수 18 kHz, 대역폭 12.5 kHz, snapshot 주파수 125 Hz, 지연 격자 25 kHz, 공식 송신 프로브 심볼율 12.5 ksym/s를 구분했다. 송신 프로브 심볼율과 기존 비교 실험의 제어 심볼율 2 ksym/s는 별개 설정이다. [Black 실험 정보](https://uwa-channels.github.io/channels/black/) · [로컬 파일 검사](inspect.json) · [전체 분석 JSON](channel_profile.json)

## 추적 복원과 채널 지표

저장된 8소자 CIR의 시간 평균 tap 에너지 합은 4.0000이다. 공식 스케일 (M/N_s=8/2)와 수치 오차 범위에서 일치한다. 파일 계수로부터 동일 배열 내의 상대 전력을 계산할 수 있으며 절대 해역 링크 감쇠는 별도 보정 자료가 필요한 항목이다. Black 파일에는 phi_hat가 있고 theta_hat와 f_resamp는 없다. 공식 unpack이 공통 위상과 지연 드리프트를 복원하도록 했다. 음향 형상의 실험 설명은 공식 Black 페이지에 기초하고, 서로 다른 Tx/Rx 순서를 담은 MAT 헤더 원문은 검사 JSON에 보존했다. [파일 사양](https://uwa-channels.github.io/docs/file_specifications/) · [저장 배열 진단](stored_array_diagnostics.csv)

Receiver 0에서 저장된 h_hat과 unpack한 CIR의 RMS 지연 확산 중앙값은 각각 0.07694 ms, 0.07676 ms였다. 양쪽에 같은 250-snapshot Welch 분석을 적용하니 Doppler RMS는 각각 0.289 Hz, 2.471 Hz였다. 복원 후 CIR의 일반 전체 기록 분석은 2.493 Hz, 시간 상관 0.5 기준 coherence time은 80 ms다. phi_hat로 계산한 공통 지연 드리프트 범위는 −0.305–0.515 ms다. 이 값의 기준은 파일 내부 지연 좌표다. [추적 비교 CSV](tracking_comparison.csv) · [CIR](cir_heatmap.png) · [Doppler](doppler.png)

주파수 상관 0.5 첫 교차는 평균 PDP의 Fourier 근사에서 805.9 Hz, 대역 내 복소 H(f,t) bin 쌍을 직접 정규화하면 830.1 Hz였다. 직접 추정의 주파수 bin 간격은 48.83 Hz다. 두 값의 차이는 그 간격보다 작으며 추정 방식과 해상도를 함께 기록한다. [주파수 상관 CSV](frequency_coherence.csv) · [비교 그림](coherence_bandwidth.png)

## 분리 창과 surrogate 오차

| 창 | 기록 구간 (s, 우측 제외) | Doppler RMS (Hz, 공통 해상도) | 관측 RMS 지연 중앙값 (ms) | Surrogate RMS 지연 중앙값 (ms) | 프레임별 지연 오차 중앙값 (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| train | 0.000–17.768 | 2.076 | 0.07669 | 0.10281 | 0.02684 |
| val | 18.776–23.256 | 1.985 | 0.07651 | 0.05971 | 0.02584 |
| matched | 24.264–28.736 | 1.069 | 0.07683 | 0.05934 | 0.02532 |
| test | 29.744–36.552 | 0.908 | 0.07716 | 0.10298 | 0.03164 |

각 창의 간격은 1.008 s다. 동일한 250-snapshot Welch 창에서 주파수 bin 간격은 0.5 Hz다. test에서 train보다 지연 확산 중앙값은 0.00047 ms 커졌고 Doppler RMS는 1.168 Hz 작아졌다. 이 창들은 같은 계류 실험의 일부다. 2 ksym/s surrogate의 지연 격자는 0.5 ms, native 격자는 0.04 ms다. 위 표는 같은 snapshot에 대해 RMS 지연 확산을 비교한다. 시간 평균 PDP 한 개로 계산한 RMS와 집계 방식이 다르다. 제거 전 보정 에너지 대비 retained fraction은 창별 99.91–100.00%, 홀수 snapshot을 복원하는 보간 오차는 상대 RMS 3.49–4.51%였다. [시간 창별 상세 값](window_validation.csv) · [창별 분위수](window_statistics.csv)

## 잡음과 파형 후보

잡음 파일의 α=2, Fs=96 kHz, R=12.5 kHz, 중심 18 kHz는 적합 모델의 메타데이터다. 공식 noisegen으로 생성한 seed 42의 65,536점 실현을 8수신소자에 걸쳐 Welch 분석했다. 대역 경계를 보간해 적분한 정규화 전력은 11.75–24.25 kHz에서 0.82419, 2 ksym/s와 roll-off 0.25를 가정한 후보 대역 16.75–19.25 kHz에서 0.14465였다. 파일에서 얻은 값은 절대 음압 보정 자료를 포함하지 않는다. 기존 비교는 제어한 수신 SNR의 복소 Gaussian 잡음을 사용했다. [잡음 대역별 전력](noise_band_power.csv) · [PSD](noise_psd.png) · [공식 잡음 설명](https://uwa-channels.github.io/noises/)

학습 창의 p95 유의 지연 및 유지 탭 범위는 2심볼 guard를 요구했다. 검증과 nominal 홀드아웃에는 3심볼이 필요했고 late 홀드아웃에는 2심볼이 필요했다. train에서 정한 guard를 그대로 적용한 검사와, 네 창을 본 뒤 계산한 3심볼 후보를 모두 내보냈다. 기존 실험의 채널 bank 4개의 SHA-256은 이번 재계산에서도 일치했다. 3심볼 후보는 후속 파형 설계를 위한 값이다. (k=1024)의 payload는 0.512 s이며 3심볼을 포함하면 0.5135 s로, train coherence time 0.096 s의 약 5.35배다. 이 시간은 파일럿, 필터 또는 동기 비용을 포함하기 전의 계획 값이다. [패킷 제약 CSV](packet_checks.csv) · [nominal YAML](configs/measured_nominal.yaml) · [mismatch YAML](configs/measured_mismatch.yaml)

원본 값, 파생 통계, 파형 가정은 각각 MEASURED, DERIVED, ASSUMED로 유지했다. 환경 변수와 영상의 원래 출처는 [Stage 2 감사](../../data_audit/stage2/STAGE2_REPORT.md)에 있다.
