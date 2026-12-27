# Underwater Acoustic DeepJSCC Experiment Summary

Generated: 2026-11-20T07:56:33.548978+00:00

> 모델 표기: **Simplified DeepJSCC Baseline**. 원 DeepJSCC 논문의 정확한 재현이 아닙니다.

## Data and Validity

- SUIM train/validation path present: `false`
- SUIM official test path present: `false`
- Synthetic 데이터는 파이프라인 진단 전용이며 아래 논문 성능 요약에서 제외합니다.
- 현재 채널은 복소 기저대역 진단 모델이며 실제 수중 음향 모뎀 구현이 아닙니다.

## EXP-0 AWGN

상태: SUIM 학습 미실행. 논문에 사용할 EXP-0 성능 수치가 없습니다.

Synthetic smoke는 완료됐으며 체크포인트 로드, metric, CSV, loss curve, 복원 그림 생성만 검증했습니다.
Synthetic 성능 수치는 의도적으로 이 보고서에 포함하지 않습니다.

## EXP-1 Channel Comparison

상태: 미실행. `metrics.csv`가 없습니다.

## EXP-2 Channel Mismatch

상태: 미실행. `metrics.csv`가 없습니다.

## Multi-Seed Status

상태: 논문용 3-seed 집계 미실행.

## Channel Assumptions and Limitations

- 초기 profile: 2,000 symbols/s, 12 kHz carrier, delays 0/4/12 ms, amplitudes 1.0/0.55/0.30.
- 위 profile은 실측값이 아닌 초기 실험 설정입니다.
- SNR은 multipath 출력의 프레임별 신호 전력을 기준으로 적용해 path loss 차이를 제거합니다.
- Residual Doppler는 경로별 위상 drift 근사이며 wideband time scaling을 포함하지 않습니다.
- pulse shaping, synchronization, pilots, equalizer, CP/guard, cross-frame ISI, link budget은 미구현입니다.

## Failure and Omission Log

- SUIM train/validation 데이터가 없어 실제 학습을 실행하지 못했습니다.
- SUIM official test 데이터가 없어 실제 EXP-1/2 평가를 실행하지 못했습니다.
