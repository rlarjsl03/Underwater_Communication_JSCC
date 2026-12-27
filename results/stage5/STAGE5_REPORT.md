# Stage 5 · Task-Oriented Semantic JSCC와 AWGN 비교

2026-12-24에 실제 SubPipeMini v3.0.1 Chunk2의 RGB·파이프 마스크로 Semantic JSCC (P)를 seed 42·43·44에서 새로 학습했다. Stage 4의 M0로 P의 인코더와 게이트웨이 헤드를 초기화하고, 새 FeatureJSCCCodec과 함께 24 epoch 동안 CE + Dice로 최적화했다. 파이프 클래스의 CE 가중치는 2였다. 검증 파이프 IoU가 가장 높은 epoch를 골랐으며 동률일 때는 태스크 손실이 낮은 쪽을 선택했다. Stage 4의 영상 MSE로 학습한 M1과 동일 seed의 고정 M0를 비교에 사용했다. [Stage 4 검증](../stage4/STAGE4_REPORT.md) · [P 학습 설정 예시](seed42/semantic/config_resolved.yaml) · [검증 epoch 및 해시](comparison/evaluation_summary.json)

## 모델 경로와 공통 조건

P 송신기는 `RGB [B,3,128,128] → SemanticEncoder → feature [B,64,16,16] → FeatureJSCCCodec.encode → complex [B,1024]` 순서로 동작한다. 복소 기저대역 채널을 통과한 심볼은 `FeatureJSCCCodec.decode → feature [B,64,16,16] → SegmentationHead → logits [B,2,128,128]`로 복원된다. GT 마스크는 태스크 손실과 평가에 사용한다. Feature의 float32 메모리 크기는 영상당 65,536 B이고 단일 프레임에서 전송하는 양은 복소 심볼 1,024개다. 2,000 symbols/s를 가정한 페이로드 시간은 0.512 s다. [인코더](../../src/models/semantic_encoder.py) · [코덱](../../src/feature_codec.py) · [헤드](../../src/models/segmentation_head.py)

| 항목 | 실험 설정 |
| --- | --- |
| 영상·라벨 | `SUBPIPE_RANGE_SAMPLE`의 실제 Cam0 RGB와 마스크. 학습 71장, 검증 23장, 시험 24장 |
| 채널 | `CONTROLLED` 복소 기저대역 AWGN. 수신 SNR 10 dB 학습 및 0·5·10·15·20 dB 시험 |
| 공통 조건 | 128×128 RGB, 복소 심볼 1,024개, 프레임 송신 평균 복소 전력 1, 같은 seed의 M0 가중치, 같은 순서의 시험 영상 24장 |
| 잡음 | 시험 seed 29437과 프레임 ID에서 결정한 동일 표준화 복소 잡음. 프레임의 평균 전력으로 원하는 수신 SNR에 맞춤 |
| 실행 환경 | Python 3.14.6, PyTorch 2.15.0+cpu, seed 42·43·44, CPU 스레드 4개/실행 |

세 seed의 실제 훈련 미니배치에서 송신 형식과 수신 logits를 확인하고 옵티마이저 업데이트 없이 역전파했다. 인코더, codec analysis, codec synthesis, 분할 헤드와 송신 심볼 모두 유한한 비영 기울기를 얻었다. 30개 전송 평가 행의 평균 송신 전력은 단위 전력과 최대 3.98×10⁻⁸ 차이가 났다. Stage 4의 M0/M1 지표 18행을 재현했고, P의 새 체크포인트 3개가 이전 `EXP-1`의 해당 가중치와 바이트 단위로 일치했다. [실제 배치 역전파](seed42/gradient_probe.json) · [프레임 및 조건 검증](comparison/evaluation_summary.json)

## 시험 결과

표는 seed 3개의 평균 ± 표본 표준편차다. IoU는 seed·조건별로 시험 프레임의 유효 픽셀 혼동 행렬을 합산해 계산했다. Δ는 같은 seed 안에서 계산한 `P − M1`의 Pipeline IoU 차이다.

| 수신 SNR | M1 Pipeline IoU | P Pipeline IoU | Δ Pipeline IoU | M1 mIoU | P mIoU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 dB | 0.0818 ± 0.0137 | 0.6353 ± 0.0544 | +0.5535 ± 0.0424 | 0.4008 ± 0.0234 | 0.7735 ± 0.0329 |
| 5 dB | 0.0686 ± 0.0117 | 0.6582 ± 0.0561 | +0.5896 ± 0.0474 | 0.4033 ± 0.0191 | 0.7877 ± 0.0339 |
| 10 dB | 0.0607 ± 0.0129 | 0.6644 ± 0.0541 | +0.6037 ± 0.0524 | 0.4027 ± 0.0148 | 0.7915 ± 0.0324 |
| 15 dB | 0.0562 ± 0.0127 | 0.6659 ± 0.0525 | +0.6097 ± 0.0548 | 0.4019 ± 0.0137 | 0.7924 ± 0.0313 |
| 20 dB | 0.0554 ± 0.0113 | 0.6663 ± 0.0517 | +0.6109 ± 0.0544 | 0.4025 ± 0.0138 | 0.7926 ± 0.0308 |

원본 RGB를 직접 분할한 M0의 Pipeline IoU는 0.6731 ± 0.0149, mIoU는 0.7938 ± 0.0107이었다. 10 dB에서 M1의 PSNR은 22.63 ± 0.17 dB, SSIM은 0.8184 ± 0.0024였다. P는 15개의 모든 seed·SNR 쌍에서 M1보다 큰 파이프 IoU를 기록했다. 두 모델은 학습 목표와 초기화, 게이트웨이 경로가 함께 다르다. 표의 변동 폭은 동일 시험 블록에서의 학습 seed 변동이다. [seed별 평가 33행](comparison/metrics.csv) · [지표 집계](comparison/seed_summary.csv) · [짝지은 차이 15행](comparison/paired_deltas.csv) · [차이의 집계](comparison/paired_summary.csv)

**Figure 3.** Pipeline intersection over union at 1,024 complex channel uses per 128×128 frame over controlled complex-baseband AWGN. Both models use the same 24 held-out Cam0 frames from one SubPipeMini acquisition and matched noise samples at each SNR. Markers and error bars show the mean and sample standard deviation across three training seeds. The dashed line is the mean clean-RGB segmentation reference. [Figure 3 PDF](comparison/iou_vs_snr.pdf) · [Figure 3 PNG](comparison/iou_vs_snr.png) · [M1 PSNR](comparison/reconstruction_psnr.png) · [M1 SSIM](comparison/reconstruction_ssim.png) · [M1 복원 예시](seed42/evaluation/reconstruction_awgn_42_10dB.png)

## 재현과 인계

학습 3회, 쌍 평가 3회 및 집계의 종료코드는 모두 0이다. Pytest는 45개 통과했고 CUDA 테스트 1개는 CPU 빌드에서 건너뛰었다. 기본 학습 래퍼는 세 seed를 순차 실행하며 이번 실행은 `--seeds 42`, `--seeds 43`, `--seeds 44`를 별도 프로세스로 호출했다. 아래 명령은 작업 루트에서 새 경로로 같은 조건을 실행한다. 프레임별 지표 720행은 seed별 평가 폴더에 있다. [seed 42 평가](seed42/evaluation/per_frame.csv) · [seed 43 평가](seed43/evaluation/per_frame.csv) · [seed 44 평가](seed44/evaluation/per_frame.csv) · [저자 B 인계](../../RESEARCH_HANDOFF.md)

```powershell
.\.venv\Scripts\python.exe scripts/run_stage5.py --stage4 results/stage4 --out results/stage5_repeat
.\.venv\Scripts\python.exe scripts/summarize_stage5.py --runs results/stage5_repeat --stage4 results/stage4
.\.venv\Scripts\python.exe -m pytest -q -rs
```

검증 범위는 단일 Chunk2의 분리된 시험 시간 구간과 제어된 AWGN이다. Stage 6에서는 동일 시험 프레임·복소 심볼 예산을 사용해 Black 실측 CIR에서 파생된 학습 및 홀드아웃 창의 surrogate를 비교한다. [측정 창과 provenance](../channel_audit/stage3/STAGE3_REPORT.md)
