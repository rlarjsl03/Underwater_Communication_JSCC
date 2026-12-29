# 실제 사용한 데이터와 환경 파라미터

파이프 분할 학습의 영상은 **SubPipeMini v3.0.1의 Cam0 RGB**, 정답은 같은 프레임의 **파이프 픽셀 마스크**다. 음향 전파 모델의 출처는 별도 해역에서 기록한 **Underwater Acoustic Channel Repository v1.0의 Black 채널**이다. SubPipe의 센서값은 영상 취득 상황을 설명하는 데 썼다. 영상과 Black 기록을 같은 시각·위치에서 관측한 실험은 없다. [SubPipe 획득 기록](data/SubPipe-sample/sample_acquisition.json) · [데이터 출처 기록](docs/data_sources.md) · [EXP-2 채널 감사](results/stage6/seed42/channel_audit.json)

## 실제 파일, 사용량과 확보 상태

| 데이터 | 실제 경로와 수량 | 사용 및 확인 범위 |
| --- | --- | --- |
| **SubPipeMini v3.0.1** (SubPipe, DOI 10.5281/zenodo.12666132) | `data/SubPipe-sample/SubPipeMini/DATA/Cam0_images/*.jpg` 120개, `data/SubPipe-sample/SubPipeMini/DATA/Segmentation/*_label.png` 120개, 같은 `DATA/`의 센서 CSV 6개와 상위 `SubPipeMini/config.yaml` 1개. [획득 목록](data/SubPipe-sample/sample_acquisition.json) · [실제 분할 manifest](results/data_audit/stage2/split_manifest.csv) | Mini ZIP에서 지정 멤버를 범위 요청으로 추출한 247개 파일이다. 이번에 이미지·마스크 해시, 디코딩된 RGB 해시와 크기를 다시 대조했다. 센서 CSV와 YAML은 현재 체크아웃의 CRLF를 LF로 환산했을 때 획득 기록의 해시와 모두 일치했다. [획득 코드와 CRC 검사](scripts/fetch_subpipe_sample.py#L187) |
| **SubPipe 전체판과 Mini의 아카이브 목록** | 전체판 Cam0 항목 77,799개와 Mini 16,170개. 두 목록에서 Chunk2 라벨 647개 중 Cam0 스템(확장자를 뺀 파일명)이 정확히 맞는 것은 560쌍이다. [전체판 목록](results/data_audit/stage2/archive_full_coverage.csv) · [Mini 목록](results/data_audit/stage2/archive_mini_coverage.csv) | 전체판과 Mini의 비교 감사는 ZIP 중앙 디렉터리 검사였다. 사용한 이미지는 정확 일치한 560쌍에서 뽑은 120쌍이다. 나머지 라벨 87개는 영상 동일성이 확인되지 않아 학습·검증·시험에서 제외했다. 다른 Chunk의 공개 파이프 분할 마스크는 목록에서 확인되지 않았다. [감사 절차](results/data_audit/stage2/STAGE2_REPORT.md) · [미정합 행](results/data_audit/stage2/archive_mini_unmatched_labels.csv) |
| **Black 실측 채널** (UWA Acoustic Channel Repository v1.0, DOI 10.5281/zenodo.21287414) | 당시 캐시 `.cache/uwa_data/black.mat` 1개. 저장 배열은 4,569개 시간 스냅숏 × 수신소자 8개 × 지연 bin 176개이며 기록 길이는 36.552초다. EXP-2는 수신소자 인덱스 0을 사용했다. [당시 MAT 검사](results/channel_audit/stage3/inspect.json) · [EXP-2 채널 감사](results/stage6/seed42/channel_audit.json) | 당시 캐시를 읽어 원본 해시와 bank 해시를 기록했다. 현재 체크아웃에는 원본 MAT가 없다. 현재 확인한 실제 실험 입력은 [train](results/channel_audit/surrogate_train.npz), [val](results/channel_audit/surrogate_val.npz), [nominal](results/channel_audit/surrogate_matched.npz), [late](results/channel_audit/surrogate_test.npz) bank다. 각각의 해시가 Stage 3 사본 및 평가 기록과 일치한다. [창과 해시](results/stage6/comparison/channel_windows.csv) |
| **Black 주변 잡음 적합 모델** | 당시 캐시 `.cache/uwa_data/black_noise.mat` 1개. `alpha=2`, `Fs=96 kHz`, 중심 `18 kHz`, 대역폭 `12.5 kHz`. [당시 MAT 검사](results/channel_audit/stage3/inspect.json) | 모델 계수를 읽어 잡음 실현을 생성하고 스펙트럼을 분석했다. Replay 톤 진단에도 사용했다. 현재 체크아웃에서 MAT를 직접 읽을 수 없으며, 원시 수중청음기 시계열이나 절대 음압 보정값의 확보 기록은 없다. [잡음 분석](results/channel_audit/stage3/noise_band_power.csv) · [Replay 기록](results/channel_audit/replay_diagnostic.json) |
| **SUIM, Side-Scan Sonar, Watermark 및 환경 보완 데이터** | SUIM 예정 경로 `data/SUIM/train_val/images`, `data/SUIM/TEST/images`의 실데이터 확인 기록이 없다. Mini의 Cam1·소나와 Watermark의 실험용 입력도 미확보다. USGS·NOAA·Copernicus는 자료 설명만 조사했다. [SUIM 상태](results/experiment_summary.md) · [획득 범위](docs/data_sources.md) | SUIM 분석기와 Watermark 인벤토리 코드가 있다. 소나 영상 학습과 객체 검출(Object Detection)은 실행·평가 기록이 없다. 사용한 태스크는 RGB를 파이프/배경으로 픽셀마다 분류하는 **이진 Semantic Segmentation**이다. [데이터 도구](app.py#L55) · [실제 픽셀 클래스 정의](results/data_audit/stage2/label_mapping.json) |

## SubPipe 분할과 실제 모델 입력

하나의 운항에 속한 Chunk2에서 연속 시간 블록을 5개 정했다. 각 블록의 정확 정합 후보를 시간순으로 정렬하고, 후보 개수가 비슷하도록 나눈 구간마다 가운데 샘플을 골라 24쌍을 뽑았다. 분할은 시험 → 검증 → 학습 순서로 확정하고, 이미 확정된 다른 분할에 5초 이내로 가까운 표본을 제외했다. [표본 추출 코드](scripts/fetch_subpipe_sample.py#L169) · [분할 코드](data_adapters/splits.py#L11) · [분할 설정과 제외 사유](results/data_audit/stage2/data_audit.json)

| 분할 | 시간 블록 | 사용 장수 | 근거 |
| --- | --- | ---: | --- |
| Train | TimeBlock0, 1, 2 | 71 (24 + 24 + 23) | [sample_id·group·split](results/data_audit/stage2/split_manifest.csv) |
| Validation | TimeBlock3 | 23 | [sample_id·group·split](results/data_audit/stage2/split_manifest.csv) |
| Test | TimeBlock4 | 24 | [sample_id·group·split](results/data_audit/stage2/split_manifest.csv) |
| 경계 제외 | TimeBlock2와 TimeBlock3에서 각 1쌍 | 2 | [exclude_reason](results/data_audit/stage2/split_manifest.csv) |

가장 가까운 교차 분할 프레임은 검증–시험 사이에서 7.510초 떨어져 있었다. 교차 분할의 같은 그룹·파일 해시·디코딩 RGB 해시 중복은 각각 0이다. 세 학습 seed는 이 분할을 공유한다. 같은 시험 블록을 아키텍처 변경 전 파일럿에서도 평가했으므로 개발 기간 내내 봉인한 독립 운항 시험으로 볼 수 없다. [분할 누출 검사](results/data_audit/stage2/split_leakage_checks.csv) · [시험 ID와 검증](results/final_audit/audit_checks.json) · [파일럿 실행 시각](results/pilot_plain_cnn/execution_log.csv)

원본 크기는 2,704×1,520, JPEG 파일 중앙값은 316,506 B였다. 120장 중 파이프 양성이 118장이고, 프레임별 파이프 픽셀 비율 중앙값은 약 18.04%였다. 로더는 RGB를 128×128로 bilinear 리사이즈하고 마스크는 최근접 보간을 사용했다. 라벨 값 0은 배경, 1과 RGB 코드 `0x800000`은 파이프로 매핑한다. `ignore_index=255`는 제외 클래스 설정이다. 학습 시 RGB와 마스크 쌍을 함께 무작위 수평 반전한다. 로더의 반환 항목은 `image`, `mask`, `sample_id`다. [영상 통계](results/data_audit/stage2/subpipe_profile.csv) · [라벨 매핑](results/data_audit/stage2/label_mapping.json) · [로더와 전처리](data_adapters/subpipe_segmentation.py#L301) · [실제 이미지와 마스크](results/data_audit/stage2/sample_rgb_mask_overlay.png)

## 환경 파라미터 A–F 판정

**A**는 원 측정값, **B**는 공개 보간·추정값 또는 데이터에서 계산한 값, **C**는 모델 학습 입력, **D**는 실제 평가·학습의 음향 채널에 적용, **E**는 현황과 통계 분석에 사용, **F**는 해당 물리량의 확보·사용 기록 없음이다. 센서가 현장에서 측정했더라도 보간된 공개 CSV만 읽었다면 **B**로 기록했다. **C에 해당하는 환경 파라미터는 여섯 항목 모두 없다.** 마스크는 M0·P의 학습 정답, 시험 마스크는 세 모델의 지표 계산에 쓰인다. [환경 변수 정의](analysis/environment.py#L6) · [데이터 로더](data_adapters/subpipe_segmentation.py#L329) · [입력·손실·채널 호출](experiment/task_runs.py#L124)

| 변수 | 분류 및 실제 값 | 사용 위치와 적용 범위 |
| --- | --- | --- |
| **탁도** | **F**. 동시 관측 NTU(탁도 단위) 기록 미확보. RGB에는 실제 수중 시야의 영향이 담겨 있지만 NTU 실측·추정값은 없다. | `environment_profile()`이 결측으로 기록한다. 합성 광학 열화는 항목 설명에만 있으며 탁도별 성능 실험은 미완료다. [환경 코드](analysis/environment.py#L6) · [환경 CSV의 `turbidity`](results/data_audit/stage2/environment_profile.csv) |
| **수온** | **B·E**는 `Temperature.value` 공개 보간 메시지에 해당한다. CSV 표기는 °C, 중앙값 21.35, P05–P95 13.40–28.00. 센서 엔티티와 현장 교정이 확인된 물리 수온은 **F**다. | `metadata.read_telemetry()`와 `environment_profile()`의 센서별 통계 루프가 읽는다. `water_temperature`는 결측이다. 음속·흡수율·탭 생성·SNR 계산에 온도 입력은 없다. [Temperature 원본](data/SubPipe-sample/SubPipeMini/DATA/Temperature.csv) · [필드 읽기](data_adapters/metadata.py#L69) · [센서별 통계](analysis/environment.py#L80) · [환경 CSV](results/data_audit/stage2/environment_profile.csv) |
| **수심** | **B·E**. AUV의 관측 깊이에서 카메라 시각으로 보간된 `Depth.value` 중앙값 16.36 m, P05–P95 16.17–17.11 m. | `environment_profile()`의 `auv_depth`와 `inventory()`의 센서 매칭에 사용했다. Multipath의 경로 지연이나 경로 이득을 계산할 때 SubPipe 깊이 입력은 없다. Black 자체의 해역·계류 수심 설명은 기록의 메타데이터다. [Depth 원본](data/SubPipe-sample/SubPipeMini/DATA/Depth.csv) · [수심 통계 계산](analysis/environment.py#L49) · [센서 매칭](data_adapters/subpipe_segmentation.py#L156) · [실제 bank 채널](src/channels/surrogate.py#L55) · [환경 CSV](results/data_audit/stage2/environment_profile.csv) |
| **해류 및 상대속도** | **B·E**는 `WaterVelocity` 벡터의 크기다. AUV의 물 기준 속력 중앙값 0.847 m/s, P05–P95 0.659–1.052 m/s. 원본 내보내기의 P99 48.080 m/s 및 최대 56.756 m/s는 유효 플래그가 확인되지 않은 값이다. 해류 벡터와 송수신 방사속도는 **F**다. | `environment_profile()`에서 `sqrt(x²+y²+z²)`를 집계했다. EXP-2의 시변 응답은 Black CIR에서 왔다. SubPipe 속력을 Doppler 계산에 전달하는 경로가 없다. [WaterVelocity 원본](data/SubPipe-sample/SubPipeMini/DATA/WaterVelocity.csv) · [크기 계산](analysis/environment.py#L56) · [환경 CSV](results/data_audit/stage2/environment_profile.csv) · [Black 시변 탭 적용](src/channels/surrogate.py#L55) |
| **염분** | **F**. 동시 관측 염분 로그 미확보. | `environment_profile()`의 결측 항목이다. 학습과 채널 프로파일에 염분을 넣은 실행 기록이 없다. [환경 코드](analysis/environment.py#L6) · [환경 CSV의 `salinity`](results/data_audit/stage2/environment_profile.csv) |
| **수중 주변 소음** | 원음·절대 음압은 **F**. Black 적합 모델에서 만든 잡음 실현의 PSD(주파수별 전력 밀도) 및 대역 적분은 **B·E**다. 비교 실험에서 채널에 부가한 잡음(**D**)은 **제어 복소 AWGN**이다. | `generate_noise()`와 `analyze_noise_model()`은 적합 모델을 분석했다. 공식 톤 Replay 진단의 잡음도 적합 모델 생성값이다. EXP-1/2는 `PairedChannel.forward()` → `AcousticChannel.add_awgn()`에서 프레임 수신 전력에 맞춘 Gaussian 잡음을 적용했다. [잡음 생성](data_adapters/uwa_channels.py#L411) · [잡음 분석](analysis/noise.py#L15) · [비교 채널](src/channels/surrogate.py#L92) · [AWGN 크기 계산](src/channel.py#L227) · [진단 기록](results/channel_audit/replay_diagnostic.json) |

### 센서 파일에서 실제로 읽은 값

아래 파일마다 공개 센서 CSV가 16,170행이다. 비동기 센서 관측을 카메라 시각으로 선형 보간한 공개 내보내기다. 감사한 RGB 120장 모두에서 여섯 파일의 원본 카메라 프레임 키가 직접 일치했다. 최근접 시간 대체는 0건, 같은 키에서 표기된 시각의 최대 절대차는 약 0.500 ms였다. 공개 행 간격 중앙값 33.375 ms는 카메라에 맞춘 내보내기 주기다. 원시 센서별 샘플링 주기와 독립 장비 간 동기 오차는 미확보다. P05와 P95는 각각 제5·제95백분위수이며 이 문서의 센서 분위수는 공개 CSV 전체에서 계산했다. [자료의 보간 기록](results/data_audit/stage2/STAGE2_REPORT.md) · [정합 및 주기](results/data_audit/stage2/telemetry_alignment.csv) · [키 우선 매칭](data_adapters/metadata.py#L115) · [정합 CSV 생성](data_adapters/subpipe_segmentation.py#L181)

| CSV | 확인된 필드와 해석 |
| --- | --- |
| [Depth.csv](data/SubPipe-sample/SubPipeMini/DATA/Depth.csv) | AUV 수심 `value (m)`. |
| [Altitude.csv](data/SubPipe-sample/SubPipeMini/DATA/Altitude.csv) | DVL(Doppler Velocity Log) beam 0–3의 높이 거리와 `DVL Filtered`. beam별 중앙값 범위 2.877–3.134 m, filtered 필드의 헤더 단위는 미확인이다. [환경 CSV](results/data_audit/stage2/environment_profile.csv) |
| [EstimatedState.csv](data/SubPipe-sample/SubPipeMini/DATA/EstimatedState.csv) | 기기 위치 `x/y/z`, 자세 `phi/theta/psi`, 선속도 `u/v/w`, `vx/vy/vz`, 각속도 `p/q/r`, 추정 `depth/alt`. `alt` 중앙값 2.995 m (P05–P95 2.867–3.148 m). [환경 CSV](results/data_audit/stage2/environment_profile.csv) |
| [Temperature.csv](data/SubPipe-sample/SubPipeMini/DATA/Temperature.csv) | 온도 메시지의 `value`. CSV 자체에는 센서 엔티티 필드가 없다. [필드 출처](results/data_audit/stage2/environment_profile.csv) |
| [WaterVelocity.csv](data/SubPipe-sample/SubPipeMini/DATA/WaterVelocity.csv) | `x/y/z (m/s)`와 위 표의 크기 통계. |
| [Pressure.csv](data/SubPipe-sample/SubPipeMini/DATA/Pressure.csv) | `value (hpa)` 헤더를 보존했다. 보정과 단위 검증 기록이 없어 이 수치를 깊이·음속 계산에 투입하지 않았다. [필드 감사](results/data_audit/stage2/environment_profile.csv) |

## Black 실측에서 계산한 것과 채널에 적용한 것

- **CIR(Channel Impulse Response, 채널 임펄스 응답)**은 짧은 신호가 경로별 지연과 복소 이득(진폭·위상)을 거쳐 도착하는 양상을 담는다. Black의 `h_hat`은 **A**, 수신소자 0의 `phi_hat` 추적을 공식 `unpack`으로 한 번 복원한 CIR와 그 통계는 **B**다. 기록 중심주파수 18 kHz와 대역폭 12.5 kHz, 스냅숏 125 Hz, 원 지연 격자 25 kHz(0.04 ms)는 서로 다른 양이다. 복원된 수신소자의 지연 bin은 197개다. [공식 포맷 로더 호출](analysis/channel_profile.py#L197) · [헤더와 원본 경로](results/channel_audit/stage3/inspect.json) · [복원 전후 통계](results/channel_audit/stage3/tracking_comparison.csv)
- **RMS delay spread**는 경로 도달 시각의 전력 가중 표준편차다. `calculate_delay_metrics()`가 CIR의 잡음 바닥을 보정하고 지연별 전력으로 계산했다. 전체 Black에서 복원 CIR의 스냅숏별 RMS 중앙값은 0.07676 ms다. **Doppler spread**는 시변 복소 응답의 주파수 퍼짐이다. `time_metrics()`에서 강한 지연 bin을 골라 `doppler_spectrum()`의 Welch PSD를 적용했다. 복원 전/후를 같은 분석 설정으로 비교한 Doppler RMS는 0.289/2.471 Hz다. 두 요약 통계의 쓰임은 Black 기록의 특성 분석(**B·E**)이다. [지연 계산](analysis/cir_metrics.py#L60) · [시간 통계](analysis/channel_profile.py#L44) · [Doppler 추정](analysis/doppler.py#L123) · [복원 전후 CSV](results/channel_audit/stage3/tracking_comparison.csv)
- 실제 채널에 들어간 **D**는 Black CIR에서 만든 **시변 복소 tap bank**다. `quantize_taps()`가 지연을 실험 제어값 2,000 symbols/s의 심볼 격자(0.5 ms)로 반올림한다. 격자 내 보정 에너지를 합하고 강한 원 지연 bin의 위상을 사용하며, 평균 에너지가 가장 강한 bin 대비 −30 dB 이내인 탭을 유지한 뒤 상대 지연과 전력을 정규화한다. `CIRBank.forward()`가 창 내부에서 프레임별 시작점을 고르고 심볼별 복소 탭을 시간 보간해 지연된 입력에 곱해 합산한다. 채널 모델은 `MEASURED-DERIVED SURROGATE`다. [양자화·정규화](analysis/channel_profile.py#L74) · [심볼 채널](src/channels/surrogate.py#L37) · [사용 프로파일](configs/measured_nominal.yaml) · [late 프로파일](configs/measured_mismatch.yaml)
- **Doppler를 잠수정 속도로 계산했는가?** 본 EXP-2는 측정 CIR에 담긴 시변 진폭·위상을 사용했다. 별도 합성 분기 `AcousticChannel.propagate()`는 설정 속력으로 `|speed_mps| × carrier_hz / sound_speed_mps`의 협대역 위상 변화 범위를 계산한다. 초기 합성 스모크에는 가정한 1.0 m/s가, Black 통계 기반 스타터 스모크에는 `B_D × c / f_c`로 환산한 유효 속력 약 0.244 m/s가 남아 있다. 둘 다 SubPipe 속력과 연결되지 않는다. 스타터 쪽의 `c=1,500 m/s`는 설정값이다. [합성 분기의 계산](src/channel.py#L164) · [스타터 변환](experiment/config_export.py#L138) · [초기 합성 평가](results/smoke/exp2_channel_mismatch/metrics.csv) · [스타터 합성 평가](results/smoke/analyzer_yaml_eval/metrics.csv)
- **수온·염분·수심으로 전파를 계산했는가?** 공개 센서의 역할은 관측 분석이다. 실제 EXP-2 프로파일이 읽는 것은 Black bank와 제어 SNR이다. 수온·염분·수압에 근거해 음속이나 흡수율을 산출한 실행, AUV 깊이와 반사면 기하로 탭을 만든 실행은 확인되지 않는다. Black의 관측 배치 기록에는 송신기/수신기/해저 깊이 8,718/6/8,720 m라는 공개 메타데이터와 MAT 헤더의 6/8,717/8,720 m 표기가 남아 있다. 두 출처의 깊이 표기는 사이트 설명에 해당한다. [실제 평가 설정](results/stage6/seed42/evaluation/config_resolved.yaml) · [Black 메타데이터 기록](docs/data_sources.md) · [MAT 헤더 감사](results/channel_audit/stage3/inspect.json) · [채널 입력](src/channels/surrogate.py#L80)

| Black 창 | 기록 시간 초 (끝 제외) | 스냅숏 수 | 원 격자 RMS 지연 중앙값 ms | 공통 Welch Doppler RMS Hz | 사용한 bank |
| --- | --- | ---: | ---: | ---: | --- |
| Train | 0.000–17.768 | 2,221 | 0.07669 | 2.076 | [surrogate_train.npz](results/channel_audit/surrogate_train.npz) |
| Validation | 18.776–23.256 | 560 | 0.07651 | 1.985 | [surrogate_val.npz](results/channel_audit/surrogate_val.npz) |
| Nominal 시험 (`matched`) | 24.264–28.736 | 559 | 0.07683 | 1.069 | [surrogate_matched.npz](results/channel_audit/surrogate_matched.npz) |
| Late 시험 (`test` bank, 평가 `mismatch`) | 29.744–36.552 | 851 | 0.07716 | 0.908 | [surrogate_test.npz](results/channel_audit/surrogate_test.npz) |

위 표는 `end_snapshot_exclusive - first_snapshot`으로 개수를 구했다. 창 사이 간격은 1.008초이며 공통 Welch bin 간격은 0.5 Hz다. 각 창의 원 격자 RMS는 비슷하지만, 양자화 bank에서 nominal 평균 전력의 99.39%는 지연 1·2심볼에, late의 94.49%는 지연 0심볼에 있다. 시간 상관이 0.5가 되는 첫 지점은 각각 0.096초와 0.552초다. 결과 차이에는 탭 분포와 시변 특성이 함께 반영돼 있다. 어느 물리량 하나가 성능을 가장 많이 바꿨는지 판단할 개별 통제 실험은 없다. [채널 창 수치·전력 분포](results/stage6/comparison/channel_windows.csv) · [시변 지연 그래프](results/channel_audit/stage3/delay_spread.png) · [Doppler 그래프](results/channel_audit/stage3/doppler.png)

Black 잡음 분석에서 공식 `noisegen`으로 생성한 65,536점 실현의 선언 대역(11.75–24.25 kHz) 적분은 0.82419 정규화 분산이다. Stage 2 환경표의 0.82135는 대역 안의 FFT bin만 적분한 값이다. Stage 3은 대역 양끝의 전력을 보간해 적분했다. 두 값은 생성 실현의 대역 전력 요약이며, 링크의 SNR은 별도로 설정했다. [Stage 2 환경표](results/data_audit/stage2/environment_profile.csv) · [Stage 2 잡음 적분 코드](analysis/noise.py#L15) · [Stage 3 경계 보간](analysis/channel_validation.py#L74) · [Stage 3 대역 전력 CSV](results/channel_audit/stage3/noise_band_power.csv) · [SNR 설정](results/stage6/seed42/evaluation/config_resolved.yaml)

[실험 전체 설명](EXPERIMENT_EXPLAINED_KO.md) · [같은 조건의 성능 비교](PERFORMANCE_COMPARISON.md) · [실행 증거 CSV](EXPERIMENT_EVIDENCE.csv)
