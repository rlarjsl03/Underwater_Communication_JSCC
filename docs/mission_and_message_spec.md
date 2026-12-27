# 임무와 전송 메시지

LAUV의 Cam0 전방 RGB를 입력으로 받아 수면 게이트웨이에서 파이프 픽셀을 분할한다. 관측 자료는 SubPipe이며 실측 음향 프로파일은 별도로 취득한 Black 기록이다. 실험의 채널 계층은 유한 프레임 복소 기저대역 모델이다. 저자 A가 encoder, codec, head 및 평가를 구현하고 저자 B는 학습 목표와 결과 범위를 검토한다.

| 메시지 | 출처와 내용 | 처리 |
| --- | --- | --- |
| P0 Telemetry | 공개 CSV의 타임스탬프 및 카메라 시각에 보간한 Depth, Altitude, EstimatedState | 항법·제어 값은 신뢰성 있는 디지털 메시지로 설계한다. 공개 CSV 행 간격과 제안 payload 크기를 보고한다. 센서의 원시 생성 주기는 미확보다. |
| P1 Observation | Cam0 RGB 파일, 원본 RGB8, 리사이즈된 128×128 RGB | 파일 바이트와 디코드 표현 크기를 각각 센다. M1은 이 영상으로 복원을 학습한다. |
| P2 Task feature | RGB에서 학습한 64×16×16 float32 feature, 프레임당 메모리 65,536 B. U-Net의 병목 32채널과 축소한 두 스킵 맵 각 16채널을 연결한다. | Codec은 이 표현 전체를 k개의 복소 채널 심볼로 바꾼다. 기저대역 심볼의 메모리 표현과 물리 채널 사용 횟수를 별도로 기록한다. |
| P3 Reference mask | Cam0와 동일 타임스탬프에 대응하는 label PNG | 학습 손실, 검증·평가 및 감사에 사용한다. 송신 경로는 RGB에서 시작한다. |

마스크는 파일에서 관찰한 코드를 데이터셋의 파이프 클래스로 명시적으로 매핑한다. 시간 매칭은 Chunk 안에서만 시행하고, 정합 시간차와 유효 허용 창을 남긴다. 분할은 Chunk 우선으로 고정하며 시간상 인접하거나 바이트가 일치하는 교차 split 표본은 제외하고 manifest에 이유를 남긴다.

## Stage 2 실제 감사

공개 Cam0 출력의 프레임 간격 중앙값은 33 ms이고, 감사용 표본의 간격 중앙값은 4.171 s다. Cam0 기준으로 보간한 P0 CSV 행 간격은 약 33.375 ms다. 센서의 실제 샘플링 주기와 하드웨어 동기화 정확도는 이 파일들로 알아낼 수 없다. Payload의 timestamp64와 float32 필드는 가정이며 Depth 12 B, Altitude 28 B, EstimatedState 76 B로 계산했다. [SubPipe 원 논문](https://publications.rwth-aachen.de/record/980063/files/980063.pdf#page=3) · [P0–P3 예산 CSV](../results/data_audit/stage2/message_budget.csv)

P2의 1,024심볼 payload는 2,000 symbols/s에서 0.512 s다. 이 예산으로는 파일럿, guard 및 기타 오버헤드 계산 전 초당 약 1.95개 payload를 보낼 수 있다. Cam0의 전체 관측률에 적용하려면 프레임 선택 정책이 필요하다. [Stage 2 감사 결과](../results/data_audit/stage2/STAGE2_REPORT.md)
