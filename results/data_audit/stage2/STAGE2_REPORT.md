# Stage 2 · 임무, 데이터 및 환경 감사

2026-12-23 KST에 기존 로컬 SubPipeMini 120쌍을 다시 읽고 공식 v3.0.1 전체판과 Mini의 ZIP 인덱스를 비교했다. 학습에 연결된 기존 결과의 manifest, 라벨 매핑, 샘플 overlay와 이번 산출물은 각각 바이트 단위로 일치했다. Manifest SHA-256은 59691aede6ec842dccfff22124504bbf2ecdaf0e0bd6ab43aaecba5276fd21e1이다. [로컬 감사 JSON](data_audit.json) · [분할 manifest](split_manifest.csv)

## 아카이브와 독립 평가 가능 범위

| 공식 전체판 | Cam0 항목 | 파이프 label PNG | Cam0 스템 정확 일치 |
| --- | ---: | ---: | ---: |
| Chunk0 | 16,200 | 0 | 0 |
| Chunk1 | 16,200 | 0 | 0 |
| Chunk2 | 16,170 | 647 | 560 |
| Chunk3 | 16,170 | 0 | 0 |
| Chunk4 | 13,059 | 0 | 0 |
| 합계 | 77,799 | 647 | 560 |

Chunk 경계의 마지막·첫 Cam0 타임스탬프는 33–34 ms 차이다. Mini와 전체판 Chunk2에서 정확히 정합된 560쌍의 스템·바이트 길이·ZIP CRC 목록 SHA-256이 일치했다. 나머지 라벨 87개의 최근접 Cam0 타임스탬프 차이는 절대값 4–17 ms이며 대응 영상 동일성이 미확인이다. 이 후보는 평가 분할에 넣지 않았다. 공식 전체판에는 다른 Chunk에 사용할 공개 파이프 분할 라벨이 없고, 독립 운항 성능을 확인하려면 별도 RGB–라벨 자료가 필요하다. 전체판 및 Mini 검사는 각각 14,517,774 B와 2,951,880 B의 범위 요청으로 ZIP 중앙 디렉터리를 읽었다. 이 검사에서 원격 ZIP 멤버 추출은 0개다. [전체판 ZIP 목록](archive_full_coverage.csv) · [Mini ZIP 목록](archive_mini_coverage.csv) · [정합 미확인 87개](archive_mini_unmatched_labels.csv)

## RGB·라벨·분할

로컬 표본 120쌍의 원본 해상도는 2704×1520이며 JPEG 크기의 중앙값은 316,506 B다. 배경은 코드 0, 파이프는 인덱스 1 또는 RGB #800000이었다. 파이프 양성은 118장이며 프레임별 파이프 픽셀 비율 중앙값은 18.04%였다. 5개 시간 블록에서 학습 71장·검증 23장·시험 24장을 사용하고 경계 2장을 제외했다. 세 교차 분할에서 동일 파일·디코드 픽셀 해시 및 그룹 중복은 각각 0개다. 가장 가까운 교차 분할 프레임은 검증–시험 사이 7.51 s 간격이었다. [영상 감사](subpipe_profile.csv) · [마스크 매핑](label_mapping.json) · [RGB–마스크 overlay](sample_rgb_mask_overlay.png) · [누출 검사](split_leakage_checks.csv)

## 센서 정합과 물리 해석

Depth, Altitude, EstimatedState, Temperature, WaterVelocity, Pressure에서 각각 16,170개의 공개 CSV 행을 읽었다. 감사 RGB 120장 모두 6개 파일에서 원본 Cam0 키가 일치했다. 최근접 시간 대체는 0건이다. 파일명 시각과 공개 행 시각 간 최대 절대차는 0.500 ms였다. 이 차이는 공개 자료 내부 표기에서 계산한 값이다. 원 논문은 비동기 센서 측정값을 프레임 시각에 선형 보간한다고 설명한다. 공개 값과 그 분포의 출처는 DERIVED다. CSV 행 간격은 33.375 ms이고 원시 센서 샘플링 주기는 UNAVAILABLE로 기록했다. [SubPipe 원 논문](https://publications.rwth-aachen.de/record/980063/files/980063.pdf#page=3) · [센서 정합 및 결측 CSV](telemetry_alignment.csv)

| 환경 변수 | 감사 결과 |
| --- | --- |
| 탁도 | SubPipe NTU 기록 UNAVAILABLE |
| 물리 수온 | 센서 엔티티가 없어 UNAVAILABLE. Temperature CSV에는 °C 표기 및 보간값 중앙값 21.35가 있다. |
| 염분 | SubPipe 동시 관측 UNAVAILABLE |
| 수심 | AUV Depth 보간값 중앙값 16.36 m, P05–P95 16.17–17.11 m |
| 상대속도 | 물 기준 기기 속력 중앙값 0.847 m/s, P05–P95 0.659–1.052 m/s. P99 48.080 m/s, 최대 56.756 m/s는 유효 플래그를 확인할 수 없는 원본 내보내기 값이다. |
| 주변 잡음 | 별도 Black 기록의 적합 모델 α=2 및 그 모델의 잡음 실현에서 얻은 대역 통계. SubPipe 프레임에 결합하지 않았다. |

WaterVelocity 내보내기 자료의 극단값은 원본대로 보존했다. 이를 해류나 송수신 방사 속도로 변환할 근거가 없다. Pressure의 헤더 hpa 역시 별도 단위 확인 없이는 깊이로 환산할 수 없다. [환경 변수 및 센서 분위수](environment_profile.csv)

## 메시지 규모와 주기

| 항목 | 크기 또는 주기 | 근거 |
| --- | --- | --- |
| P0 Depth / Altitude / EstimatedState | 12 / 28 / 76 B | 각 타임스탬프 8 B와 확인한 필드당 4 B 가정 |
| P1 Cam0 JPEG | 316,506 B 중앙값. Cam0 ZIP 항목 간격 33 ms, 감사 표본 간격 4.171 s | 로컬 파일 및 공식 ZIP 인덱스 |
| P2 Feature / 채널 입력 | Feature [64,16,16] float32는 65,536 B. 1,024 complex64 심볼 버퍼는 8,192 B | 제어된 표현 크기 |
| P2 airtime | payload 0.512 s | 2,000 symbols/s 가정 |
| P3 마스크 | label PNG 14,662 B 중앙값 | 학습·평가 기준 자료 |

전체판 Chunk2의 Cam0 JPEG 크기 합은 4,977,894,307 B다. 영상 시각 구간 539.637 s로 나눈 목록 기반 평균 파일량은 9.22 MB/s다. 실제 링크 처리량은 별도의 모뎀 실험으로 확인할 수 있다. [메시지 예산](message_budget.csv) · [아카이브 메타데이터](archive_full.json)
