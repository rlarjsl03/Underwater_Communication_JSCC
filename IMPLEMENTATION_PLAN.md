# SubPipe · 수중 채널 · Semantic JSCC 구현 기록

작업 기준은 내부 계획의 2026-12-21이며, 이 환경의 확인일은 2026-12-22 (KST)이다.

## 작업 전 인벤토리

| 확인 대상 | 발견 위치와 역할 |
| --- | --- |
| Starter | `../../Downloads/UWA_JSCC_A_Starter.zip` 및 압축 해제본. 원본 `tests/test_starter.py`는 아카이브 내부에 있다. 현재 워크스페이스는 이를 확장한 버전으로, `src/model.py`, `src/feature_codec.py`, `src/channel.py`, `src/data.py`, 루트 `train.py`, `evaluate.py`, `make_splits.py` 및 기능별 pytest가 있다. |
| 기존 구현 | `analysis/`, `data_adapters/`, `recommend/`, `experiment/`, `analyze.py`, `app.py` 및 기존 `results/{smoke,parameter_analyzer,dashboard}`. 기존 복원·분석 CLI와 결과를 유지하며 분할 실험 진입점을 `scripts/`에 추가한다. |
| 선행 기획 | `../../Downloads/Codex_UWA_JSCC_AllInOne_Bundle.zip`에 통합 지시서·실험설계·파트분배·스토리라인이 들어 있다. 별도 스토리라인·파트분배는 Downloads에 있다. 개별 Parameter Analyzer/SubPipe 구현 프롬프트 이름은 검색 경로에서 발견되지 않았다. SUIM과 저자 B 구현을 전제한 옛 실행 구조는 이번 명세의 SubPipe/A 담당 방식으로 갱신한다. |
| 관련 PDF | 사용자 Desktop 연구실 폴더에서 *Underwater acoustic communications*, *Deep Joint Source-Channel Coding for Wireless Image Transmission*, *Joint Source–Channel Coding: Fundamentals and Recent Progress in Practical Designs*를 찾았다. 폴더 열람과 서지 확인 범위는 `docs/data_sources.md`에 기록한다. |
| 음향 데이터 | `.cache/uwa_data/black.mat` (161,710,585 B)와 `black_noise.mat` (104,793 B) 필드 및 MD5 실확인. 인접 `black.corrupt.e42d6256.mat`는 입력에서 제외한다. |
| 영상 데이터 | 초기 로컬 검색에서 기성 RGB–분할 마스크 폴더가 없었다. 공식 SubPipeMini 6,078,303,615 B ZIP은 부분 읽기 HTTP 206을 반환했으며 전체 압축 파일은 내려받지 않는다. |
| 실행 환경 | Windows 11 Pro 10.0.26300, Ryzen 5 9600 (6C/12T), RAM 약 31.1 GiB, 작업 드라이브 여유 약 360 GiB. RTX 5070 Ti 16,303 MiB/드라이버 617.14를 확인했다. 기존 `.venv`는 Python 3.14.6 및 torch 2.15.0+cpu이고 CUDA 런타임과 PyTorch GPU 접근이 없다. |
| 재현성 | 워크스페이스의 Git 메타데이터가 없어 단계별 커밋을 생성할 수 없다. 변경 전 기존 pytest는 27/27 통과했다. 설치된 공식 UWA Python은 0.10.0이다. |

## 순서와 상태

| 단계 | 상태 | 확인 기준 |
| --- | --- | --- |
| 1. 파일·환경·출처 | DONE | 원본 Starter, API, 로컬 실측 음향 파일, 공식 CFP 확인 |
| 2. 임무·데이터·환경 | DONE | 원 ZIP 일부로 RGB–label 120쌍 및 CSV 6개 확보. 원본 Chunk2에서 71/23/24 및 경계 제외 2를 기록했다. |
| 3. 음향 채널 | DONE | 공식 unpack, PDP/지연/주파수/Doppler/PSD, receiver 0의 4개 시간 창과 2 ksym/s surrogate YAML을 생성했다. |
| 4. Clean/M1 | DONE | 소형 U-Net 기반 Clean과 M1을 학습했다. U-Net의 120-step 한 배치 IoU는 0.8957로 기준 0.80을 통과했다. |
| 5. Semantic/AWGN | DONE | M1/P, seed 42·43·44, 5개 SNR, k=512/1024/2048에서 90개 평가 행을 생성했다. |
| 6. Black surrogate 불일치 | DONE | 두 학습 채널, 두 모델, 세 평가 조건, 다섯 SNR, 세 seed에서 180개 평가 행을 생성했다. |
| 7. 논문 인계·UI | DONE | 연구 인계, 재현 명령, 원본·집계 CSV, 시각화 및 Streamlit 다섯 탭 제공. |
| 8. 물리 통과대역 replay | PARTIAL | Black 실측 기반 18 kHz 실수 톤 replay 및 noisegen 경로 확인. 패킷 타이밍 복구 및 JSCC 성능 평가 미실행. |

## 실행 중 확인된 차이

- SubPipeMini는 파일 구조 예시의 여러 Chunk와 달리 단일 DATA 경로였다. 실제 CSV의 원본 경로는 모두 Chunk2를 가리킨다. 정확한 원본 RGB–label 타임스탬프 조합은 560쌍이며, 120쌍 채택분에서 P/L/RGB 마스크가 혼재했다.
- 같은 Black 기록의 시간 창으로 domain mismatch를 구성했다. 독립 해역 평가나 같은 날짜의 AUV/음향 결합은 이번 분석 범위에 포함되지 않는다.
- RTX 5070 Ti 드라이버는 인식됐으나 검증은 CPU 빌드에서 실행했다. 전용 CUDA pytest는 조건부 skip이다.
- 구현 경로는 현재 프로젝트의 data_adapters, analysis, recommend, experiment를 재사용해 기존 src/data.py 및 루트 CLI를 보존했다. src/models, src/channels, scripts는 새 태스크 진입점이다.
- 스킵 없는 초기 CNN 비교를 먼저 실행했다. 그 가중치와 결과는 파일럿으로 보존했다. 원고용 U-Net에서는 스킵 두 개를 64×16×16 송신 feature 안으로 넣는 구조로 바꾸고 EXP-0/1/2를 처음부터 재학습했다.
- 기존 기획서의 A/B 구현 분담과 SUIM 선택은 이번 지시에 따라 갱신했다. 기존 스토리라인의 Figure 3/4 배치는 사용자 지시의 Figure 3 AWGN 비용·정확도 및 Figure 4 mismatch 순서로 통일했다.

## 최종 검사 기록

| 명령 또는 재검증 | 종료 결과 |
| --- | --- |
| `scripts/fetch_subpipe_sample.py --pairs-per-chunk 24 --max-mib 300 --workers 6` | 0. 247개 ZIP 항목 CRC와 SHA-256 확인. |
| `scripts/audit_data.py --subpipe-root data/SubPipe-sample --out results/data_audit --temporal-blocks --channel-profile results/channel_audit/channel_profile.json` | 0. 120/120 파일쌍, 6개 센서 로그, split READY. |
| `scripts/analyze_channel.py --channel .cache/uwa_data/black.mat --noise .cache/uwa_data/black_noise.mat --out results/channel_audit` | 0. 별도 경로에서 통계와 bank SHA-256 재현. |
| `scripts/export_config.py --channel-profile results/channel_audit/channel_profile.json --out configs/measured_nominal.yaml` | 0. Nominal/mismatch YAML 생성. |
| `scripts/evaluate.py --config configs/exp2_mismatch.yaml --out .cache/recheck_unet_mismatch` | 0. 경과 시간을 제외한 seed 42 평가 60행 재현. |
| `scripts/plot_results.py --results-dir results`, `scripts/generate_handoff.py` | 각각 0. U-Net 273행, Figure 3/4 및 seed 요약 생성. |
| `python -m pytest -q` | 0. 40 passed, 1 CUDA skipped. 기존 합성 채널 CLI 검사도 통과. |
| `python -m streamlit run app.py` | 로컬 health 응답 ok. Streamlit AppTest로 다섯 탭 렌더링 검사 통과. |
| `scripts/diagnose_replay.py --channel .cache/uwa_data/black.mat --noise .cache/uwa_data/black_noise.mat --out results/channel_audit/replay_diagnostic.json` | 0. 96 kHz 실수 톤 입력에서 유한 수신 배열 [8360, 1] 확인. |

U-Net 관련 39개 실행을 종료코드 0으로 확인했다. 모델 체크포인트 27개 및 평가에 쓰인 파일의 해시를 검증했으며 두 모델에서 같은 순서의 test 이미지 ID 24개와 평균 복소 송신 전력 1을 확인했다. [실행 기록 CSV](results/execution_log.csv)

## 2026-12-23 Stage 2 후속 검증

전체판 및 Mini 공식 ZIP 중앙 디렉터리 감사, 120쌍 로컬 재감사, CSV 보간 provenance 수정과 독립 평가 가능성 확인을 완료했다. 두 ZIP의 정확 정합 레지스트리, 기존 학습 manifest, 라벨 매핑 및 overlay를 바이트 또는 해시로 대조했다. [Stage 2 결과](results/data_audit/stage2/STAGE2_REPORT.md)

## 2026-12-23 Stage 3 후속 검증

검증 전용 경로에서 공식 Black unpack과 noisegen을 실행했다. 배열 정규화, 추적 복원, 직접 주파수 상관, 창별 0.5 Hz 공통 Welch 분석, 프레임별 surrogate 지연 오차 및 guard 제약을 확인했다. 실험에 사용한 기존 CIR bank 4개와 동일 시드의 기저대역 출력이 재계산 결과와 바이트 단위로 일치했다. 추천 YAML과 패킷 검사표 24행을 새 경로에 저장했다. Pytest 45개 통과, CUDA 1개 조건부 skip이다. [Stage 3 결과](results/channel_audit/stage3/STAGE3_REPORT.md)

## 2026-12-23 Stage 4 재학습 · DONE

Stage 2 분할의 실제 SubPipeMini에서 Clean U-Net과 영상 복원 ConvDeepJSCC를 seed 42·43·44별로 각각 24 epoch 재학습했다. 한 배치 진단의 최종 Pipeline IoU는 0.8957이었다. 같은 시험군 24장으로 Clean 및 AWGN 다섯 조건을 평가했으며, 기존 체크포인트 6개의 SHA-256과 평가 지표 18행을 재현했다. 새 가중치와 실행 기록, 검증 곡선, 복원 예시를 별도 폴더에 저장했다. Pytest 45개 통과, CUDA 1개 건너뜀. [Stage 4 결과](results/stage4/STAGE4_REPORT.md)

## 2026-12-24 Stage 5 AWGN 비교 · DONE

Stage 4 M0로 초기화한 Semantic JSCC 세 모델에서 실제 학습 배치의 기울기를 확인하고 24 epoch씩 재학습했다. 동일 Stage 4 M1과 복소 심볼 1,024개, 시험 24장, AWGN 5점에서 짝지어 평가했다. 재학습한 P 체크포인트 SHA-256 3개와 Stage 4 지표 18행을 재현했다. Seed별 평가와 Figure 3 PDF, 원본 및 집계 CSV를 저장했다. Pytest 45개 통과, CUDA 1개 건너뜀. [Stage 5 결과](results/stage5/STAGE5_REPORT.md)

## 2026-12-26 Stage 6 채널 불일치 재현 · DONE

Black 원본 MAT와 학습·검증·nominal·late bank 4개의 SHA-256을 검증했다. 복소 심볼 1,024개와 Stage 5의 시험 영상 24장을 유지하면서 Black surrogate에서 M1/P를 seed 42·43·44로 재학습했다. AWGN 학습 쌍도 함께 세 채널·수신 SNR 5점에 평가했다. 기존 Black 체크포인트 6개와 본 지표 180행 및 프레임별 CSV 4,320행을 재현했다. Figure 4와 짝지은 효과 240행 및 시험 패킷의 CIR snapshot 범위를 저장했다. Pytest 46개 통과, CUDA 1개 건너뜀. [Stage 6 결과](results/stage6/STAGE6_REPORT.md)

## 2026-12-26 Stage 7 연구 인계와 UI · DONE

공식 ComMag 공고와 투고 지침을 재확인하고, Stage 2~6 자료에 연결된 인계 문서와 Figure 3·4를 정리했다. 원고 인계 검증에서 실제 시험 영상 24장, 가중치 15개, 완료 로그 30개와 산출물 58개를 확인했다. Streamlit 실제 데이터 탐색과 창별 guard 선택, 조건표 내보내기, Stage 5·6 결과 조회를 확인했다. Pytest 48개 통과, CUDA 1개 건너뜀. [Stage 7 결과](results/stage7/STAGE7_REPORT.md)

## 2026-12-27 제출 전 최종 감사 · DONE

원고 경로의 체크포인트 27개·지표 273행·프레임 기록 6,552행을 대조하고 새 학습 없이 seed 42를 재추론했다. 원고용 81행 표와 Figure A–C를 생성했다. 이전 파일럿의 동일 시험 블록 사용을 확인해 결과의 범위를 단일 운항 탐색적 비교로 명시했다. 학습·평가와 분리된 공식 Black replay는 톤 진단으로 기록했다. [최종 감사](FINAL_EXPERIMENT_AUDIT.md) · [인계](RESEARCH_HANDOFF.md)
