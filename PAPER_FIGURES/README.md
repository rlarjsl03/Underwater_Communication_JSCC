# 원고용 그림과 영문 캡션

벡터 PDF를 원고 조판에 사용한다. PNG는 확인용 300 dpi 내보내기다. A는 구현한 신호 흐름이고, B와 C는 실제 SubPipe 시험 영상에 대한 감사된 평가 CSV에서 생성했다. 기저대역 채널의 출처, 표본 표준편차, 평가 범위는 각 캡션과 실험 설정에 있다. [최종 수치](../FINAL_RESULTS_TABLE.csv) · [설정과 지표](../EXPERIMENTAL_SETUP_FOR_PAPER.md)

## Figure A · Semantic JSCC system architecture

**Caption.** Task-oriented transmission of a SubPipe Cam0 RGB frame. The semantic encoder and feature codec map a 128 × 128 RGB frame to k complex channel uses. The modeled link is either complex-baseband AWGN or a time-varying surrogate derived from the measured Black channel impulse response (CIR). The gateway decodes the representation and predicts a binary pipeline mask. Reference masks supervise the task loss and are used for offline evaluation. [PDF](figure_a_system_architecture.pdf) · [PNG](figure_a_system_architecture.png)

## Figure B · Task performance versus channel uses

**Caption.** Pipeline intersection over union (IoU) versus complex channel uses per frame at a controlled receive SNR of 10 dB over AWGN. M1 is the image reconstruction baseline with the frozen M0 segmenter. P is the task-oriented semantic JSCC model. Markers and error bars show the mean and sample standard deviation across three training seeds on the same 24 held-out frames from one SubPipe acquisition. The dashed line is the mean clean RGB reference. [PDF](figure_b_channel_uses.pdf) · [PNG](figure_b_channel_uses.png)

## Figure C · Task performance versus SNR and channel mismatch

**Caption.** Pipeline IoU at 1,024 complex channel uses per frame across five controlled receive SNR values. Panels identify the training channel. Rows pair the M1 and P models for each test channel. Nominal and late are disjoint held-out time windows of the same measured Black CIR record, evaluated through a complex-baseband surrogate. Each cell contains a three-training-seed mean on the same 24 SubPipe frames. [PDF](figure_c_snr_and_channel_mismatch.pdf) · [PNG](figure_c_snr_and_channel_mismatch.png)

Black 파라미터 표와 센서 사용 여부는 [최종 감사](../FINAL_EXPERIMENT_AUDIT.md)에 있다. 원고의 그림·표 총량은 [공식 투고 기준](../docs/submission_requirements.md)을 참조한다.
