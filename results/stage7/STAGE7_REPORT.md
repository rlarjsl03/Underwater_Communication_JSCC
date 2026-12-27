# Stage 7 · 논문 인계와 대시보드 검증

2026-12-26 KST에 검증된 Stage 2~6 산출물을 원고 작성용으로 연결했다. [저자 B 인계](../../RESEARCH_HANDOFF.md)에는 모델별 학습 방식, 실측 자료의 출처, 비교 조건, 원고용 영문 캡션, 주장 범위와 검토 항목이 있다. 원고의 Figure 3·4는 각각 Stage 5의 AWGN과 Stage 6의 Black 채널 불일치 결과를 사용한다.

| 원고에 넣을 항목 | 확인할 파일 |
| --- | --- |
| 실제 AUV 관측, 분할 및 환경값 출처 | [Stage 2 감사](../data_audit/stage2/STAGE2_REPORT.md) · [환경 CSV](../data_audit/stage2/environment_profile.csv) · [메시지 예산](../data_audit/stage2/message_budget.csv) |
| Black 채널의 지연·Doppler·대역 및 surrogate 가정 | [Stage 3 감사](../channel_audit/stage3/STAGE3_REPORT.md) · [시간 창별 통계](../stage6/comparison/channel_windows.csv) |
| M0 참조와 M1 복원 품질 | [Stage 4 검증](../stage4/STAGE4_REPORT.md) · [M1 복원 예시](../stage4/evaluation/heldout_baseline_examples.png) |
| Figure 3 · AWGN 비교 | [벡터 PDF](../stage5/comparison/iou_vs_snr.pdf) · [집계 CSV](../stage5/comparison/seed_summary.csv) · [10 dB 심볼 예산 비교](../exp1/unet/iou_vs_channel_uses.png) |
| Figure 4 · 학습 채널과 시험 창 불일치 | [벡터 PDF](../stage6/comparison/mismatch_heatmap.pdf) · [집계 CSV](../stage6/comparison/seed_summary.csv) · [짝지은 효과 CSV](../stage6/comparison/paired_summary.csv) |

Stage 7 검증에서 Stage 4~6이 같은 split manifest 및 라벨 매핑과 같은 순서의 시험 영상 24장을 사용했음을 확인했다. Stage 5의 송신 평가 30행과 Stage 6의 공통 AWGN 대조군에서 Pipeline IoU, mIoU, PSNR, SSIM이 일치한다. Stage 6 전체 송신 평가 180행과 별도 k 스윕 60행의 출처를 확인했다. Black 원본 SHA-256, CIR bank 4개, 체크포인트 15개, 완료 로그 30개를 대조하고 원고에 필요한 산출물 58개를 색인했다. [무결성 보고 JSON](verification.json) · [산출물과 해시 CSV](artifact_manifest.csv) · [실행 로그 CSV](execution_log.csv)

## 실제 데이터 대시보드

Streamlit 1.67.0에서 서버의 로컬 상태 확인 경로가 HTTP 200을 반환했다. Edge 브라우저에서 다섯 탭을 열었고 Figure 3 PDF의 서버 응답이 원본과 일치했다. AppTest에서 실제 RGB·마스크 선택, Stage 3 Doppler 조회, late 홀드아웃의 guard 정책 전환, 실험 조건 CSV·YAML 내보내기, Stage 6 결과 선택과 PDF 내보내기 버튼을 확인했다. 합성 데이터만 주어진 경우 실제 결과 안내와 그래프 노출 여부도 검사했다. 전체 Pytest는 **48개 통과, CUDA 1개 건너뜀**이었다. [실제 대시보드 화면](dashboard_results.png)

| Streamlit 탭 | 조회와 내보내기 |
| --- | --- |
| Dataset Explorer | 실제 Cam0 RGB·마스크, 환경값·결측, 분할과 메시지 예산 CSV |
| Acoustic Channel Analyzer | CIR, PDP, RMS 지연, 주파수 상관, Doppler, 생성 잡음 PSD 및 창별 통계 |
| Parameter Recommendation | 실제 파생·AWGN·합성 프로파일 YAML, 창별 후보와 guard 정책 검사 |
| JSCC Experiment Planner | k·수신 SNR·채널·seed별 평가 조건 수와 학습 실행 수, 조건표 CSV·YAML |
| Results Dashboard | Figure 3·4, k 스윕, 복원 지표, seed별 CSV와 표본 표준편차 |

## 투고 대조와 재현

IEEE 공식 목록과 개별 공고의 마감일은 **2027-01-01**이다. 개별 공고가 가리키는 정규 원고 지침은 2단 최대 7쪽, 총 5,500단어, 그림·표 합계 6개, 참고문헌 15개다. 2019년 안내의 약 4,500단어·참고문헌 10개와 달라 현행 지침을 적용했다. [대조 기록](../../docs/submission_requirements.md) · [특집호 공고](https://www.comsoc.org/publications/magazines/ieee-communications-magazine/cfp/edge-and-network-computing-underwater-communication) · [현행 지침](https://www.comsoc.org/publications/magazines/ieee-communications-magazine/policies-guidelines)

Windows에서 아래 명령을 프로젝트 루트에서 실행한다. 새 검증 인덱스는 지정한 별도 경로에 저장된다. 모델 학습·평가 재현과 물리적 해석 범위는 프로젝트 문서에 있다. [재현 절차](../../README.md) · [한계](../../docs/limitations.md)

```powershell
.\.venv\Scripts\python.exe scripts/verify_handoff.py --out results/stage7_recheck
.\.venv\Scripts\python.exe scripts/generate_handoff.py
.\.venv\Scripts\python.exe -m pytest -q -rs
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1
```
