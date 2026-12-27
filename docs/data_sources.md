# 데이터 출처와 확인 범위

공식 페이지, 로컬 파일, 실행 환경 확인일은 2026-12-22 KST이다. 실험 경로와 원본 SHA-256은 데이터 감사 및 음향 분석 결과에 함께 기록했다.

2026-12-26 KST에 SubPipe v3.0.1과 Underwater Acoustic Channel Repository v1.0의 DataCite 레코드에서 DOI·버전·CC BY 4.0을 재확인했다. SubPipe 영상이나 마스크를 원고에 사용할 때는 Zenodo의 OceanScan-MST 및 H2020 REMARO 귀속 문구를 원문에서 확인한다. Black 실험의 공식 페이지는 자료 제공 기관으로 JAMSTEC에 감사한다. [SubPipe DataCite](https://api.datacite.org/dois/10.5281/zenodo.12666132) · [SubPipe 귀속 안내](https://zenodo.org/records/12666132) · [Black 저장소 DataCite](https://api.datacite.org/dois/10.5281/zenodo.21287414) · [Black 실험](https://uwa-channels.github.io/channels/black/)

## SubPipeMini RGB

2026-12-23 Stage 2에서 SubPipe 전체판과 Mini의 ZIP 중앙 디렉터리를 따로 확인했다. 전체판은 순차 시각의 Chunk 5개와 Cam0 항목 77,799개이며, 파이프 분할 라벨 647개는 모두 Chunk2에 있다. 원본 Cam0 스템이 정확히 일치하는 560쌍의 파일 크기·ZIP CRC 레지스트리는 Mini와 전체판에서 일치했다. 전체판에서 영상·센서 파일을 추출하지 않았다. [전체판 목록](../results/data_audit/stage2/archive_full_coverage.csv) · [Mini 목록](../results/data_audit/stage2/archive_mini_coverage.csv)

공개 센서 CSV의 Cam0 스템 연결은 저자가 비동기 센서 기록을 프레임 시각에 선형 보간한 결과다. 실제 파일에서 image 키를 확인했고 공개 행의 출처를 DERIVED로 분류했다. Temperature의 센서 엔티티와 원시 샘플 간격은 여전히 미확보다. [보간 방법](https://publications.rwth-aachen.de/record/980063/files/980063.pdf#page=3) · [센서 정합 CSV](../results/data_audit/stage2/telemetry_alignment.csv)

- Álvarez-Tuñón, Ribeiro Marnet, Antal, Aubard, Costa, Brodskiy의 **SubPipe**, Zenodo v3.0.1, DOI 10.5281/zenodo.12666132. DataCite 라이선스 CC BY 4.0. GitHub 소프트웨어 저장소는 GPL-3.0을 게시한다. 원 논문 DOI는 10.1109/OCEANS51537.2024.10682150이다. [공식 저장소](https://github.com/remaro-network/SubPipe-dataset) · [Zenodo](https://zenodo.org/records/12666132) · [DataCite](https://api.datacite.org/dois/10.5281/zenodo.12666132) · [저자본](https://publications.rwth-aachen.de/record/980063/files/980063.pdf)
- 실제 획득 위치는 data/SubPipe-sample/SubPipeMini/다. 크기 6,078,303,615 B인 ZIP의 중앙 디렉터리와 지정한 Cam0 JPEG 120개, 대응 label PNG 120개, 센서 CSV 6개, config.yaml 1개를 HTTP 206으로 획득했다. 성공한 247개 파일은 압축 해제 시 ZIP CRC로 확인했다. 원본 파일 합은 53,085,398 B다. 최초 요청은 HTTP 403/timeout, 초기 추출은 일부 범위 timeout이 있었고 동일 항목을 재시도해 계획한 247개를 모두 검증했다. 전체 ZIP, Cam1 이미지, SubPipeMini2와 소나 자료는 다운로드 범위 밖이다. [추출 항목과 SHA-256](../data/SubPipe-sample/sample_acquisition.json)
- ZIP의 Mini 경로는 DATA/Cam0_images 및 DATA/Segmentation으로 평탄하다. 로컬 CSV의 image 열은 원본 Chunk2로 연결한다. Cam0 목록 16,170개 중 라벨 목록 647개와 스템이 정확히 겹친 항목은 560개다. 나머지 87개의 최근접 Cam0 타임스탬프 차이는 4–17 ms다. 대응 영상의 동일성이 미확인이므로 정확히 맞는 560개에 한해 고정 시간 블록별로 표본을 선택했다. Porto, Portugal은 데이터 논문 위치를 사용했다. [SubPipe 저자본](https://publications.rwth-aachen.de/record/980063/files/980063.pdf#page=2) · [미정합 목록](../results/data_audit/stage2/archive_mini_unmatched_labels.csv)
- 표본 원본 해상도는 2704×1520이다. 마스크 114개는 팔레트, 4개는 RGB, 2개는 그레이스케일이다. 팔레트의 1과 RGB의 적갈색 #800000을 파이프로 매핑했다. config.yaml에 기재된 Cam0 출력 주파수는 30 Hz이며 ZIP 항목 타임스탬프 사이의 중앙값 33 ms와 대응한다.
- 배포처 요청 귀속 문구. SubPipe is a public dataset of a submarine outfall pipeline, property of Oceanscan-MST. It was acquired using an Oceanscan-MST LAUV during H2020 REMARO Challenge Camp 1. [데이터 저작권 안내](https://zenodo.org/records/12666132)

## Black 음향 기록과 잡음

- Li, Chitre, Cuji, Preisig, Singer, Stojanovic 및 van Walree의 UWA Acoustic Channel Repository v1.0, DOI 10.5281/zenodo.21287414, CC BY 4.0. Black은 2024년 10월 마리아나 해구의 계류 수직 링크, 약 8.7 km, 중심 18 kHz, 대역 12.5 kHz, 8소자 배열이다. 공개 설명의 Tx/Rx/해저 수심은 8,718/6/8,720 m다. MAT 내부 meta.description에는 6m/8717m/8720m의 다른 Tx/Rx 순서 및 값이 있어 geometry는 공식 실험 페이지의 공개 값으로 인용하고 원문 헤더도 보존했다. [Black 실험](https://uwa-channels.github.io/channels/black/) · [채널 목록](https://uwa-channels.github.io/channels/) · [데이터 라이선스](https://api.datacite.org/dois/10.5281/zenodo.21287414)
- 기존 캐시의 MATLAB 7.3 .cache/uwa_data/black.mat 161,710,585 B, MD5 16307b935cac01d02902e04a265f08cd, black_noise.mat 104,793 B, MD5 75f955908bfa7bf3261b0f855e8b0bbe를 읽고 재해시했다. 두 파일은 이 실행에서 새로 다운로드하지 않았다. 손상본 black.corrupt.e42d6256.mat는 입력에서 제외했다. [공식 데이터 DOI](https://doi.org/10.5281/zenodo.21287414) · [파일별 크기·MD5 게시본](https://huggingface.co/datasets/UWA-CP/Underwater-Acoustic-Channel-Repository/viewer) · [SHA-256 및 필드](../results/channel_audit/channel_profile.json)
- 설치된 공식 Python 패키지 uwa-channels 0.10.0의 API와 실제 데이터 입출력을 확인했다. 공식 로더는 HDF5와 MAT-v5를 동일한 축 계약으로 제공한다. Black의 h_hat은 MATLAB [delay, receiver, time]이며 Python에서 [4569, 8, 176]이다. fs_delay=25,000 Hz, fs_time=125 Hz, fc=18,000 Hz, phi_hat [913800, 8], theta_hat/f_resamp 없음, 파일 버전 1.0이다. Noise 모델은 Fs=96,000 Hz, R=12,500 Hz, alpha=2, beta canonical [8, 8, 129]다. [공식 Python](https://github.com/uwa-channels/python) · [사용자 가이드](https://uwa-channels.github.io/docs/) · [파일 사양](https://uwa-channels.github.io/docs/file_specifications/) · [Noise 모델](https://uwa-channels.github.io/noises/)

| 함수 | 설치된 0.10.0 시그니처 |
| --- | --- |
| load_channel / load_noise | (path) |
| unpack | (fs, array_index, channel, buffer_left=None, buffer_right=None) |
| replay | (input, fs, array_index, channel, start=None) |
| noisegen | (input_shape, fs, array_index=(0,), noise=None) |

## 환경 보완 자료

이 자료는 모두 메타데이터만 확인했다. 로컬 파일, 실데이터 분석, 버전·파일 해시는 없다. SubPipe 이미지나 Black CIR에 값을 결합하지 않았다.

| 자료 | 적용 범위와 사용 조건 |
| --- | --- |
| USGS AUV Water Quality | Delaware River near Philadelphia, 2021, 조석 영향을 받는 하천/상부 하구 조사. AUV/별도 CTD 수온·전도도·수심 및 AUV 수질·탁도 범위는 공식 항목에서 확인했다. 염분은 후처리 계산 항목이다. 미국 정부 공개 배포 기록과 파일별 사용 제약은 ScienceBase를 참조한다. [USGS](https://www.usgs.gov/data/autonomous-underwater-vehicle-water-quality-and-sonar-measurements-alongside-conductivity) · [DOI](https://doi.org/10.5066/P9LSDCX7) |
| NOAA WOD | 관측 플랫폼별 해양 수온·염분·수직 프로파일 선택 서비스. 제품을 고르면 NCEI 기여 원자료 인용 및 명시 조건을 확인한다. [WOD Select](https://www.ncei.noaa.gov/access/world-ocean-database-select/dbsearch.html) |
| Copernicus Marine | 해류·수온·염분 제품 목록. 관측·재분석·예측 구분은 제품 단위로 이루어지고 선택 시 서비스 인용 및 재사용 조건을 확인한다. [제품 카탈로그](https://data.marine.copernicus.eu/) |
| FFI Watermark | 독립 실측 채널 리플레이 벤치마크. 선택 시 FFI 패키지의 인용/배포 조건을 확인한다. [FFI](https://www.ffi.no/en/research/watermark) |
| Bellhop / arlpy | 관측 데이터 소스와 별개의 수치 전파 도구. 수층, 환경 좌표 및 송수신 배치 조건이 확보된 경우에만 이 프로젝트에서 다룬다. [arlpy 전파 문서](https://arlpy.readthedocs.io/en/latest/uwapm.html) |

## 로컬 논문 검토

Desktop 연구실 폴더의 아래 네 PDF는 첫 페이지와 서지를 직접 열었다. DOI는 출판사 또는 등록 메타데이터로 대조했다. PDF 파일을 작업 폴더로 복제하거나 재배포하지 않았다.

- Milica Stojanovic, *Underwater Acoustic Communications*, Electro/International 1995, DOI 10.1109/ELECTR.1995.471021. [IEEE DOI](https://doi.org/10.1109/ELECTR.1995.471021)
- Naveed Ur Rehman Junejo, Mariyam Sattar, Saifullah Adnan, Haixin Sun, Abuzar B. M. Adam, Ahmad Hassan, Hamada Esmaiel, *A Survey on Physical Layer Techniques and Challenges in Underwater Communication Systems*, DOI 10.3390/jmse11040885. [출판사](https://www.mdpi.com/2077-1312/11/4/885)
- Eirina Bourtsoulatze, David Burth Kurka, Deniz Gündüz, *Deep Joint Source-Channel Coding for Wireless Image Transmission*, DOI 10.1109/TCCN.2019.2919300. [저자 기관 최종본](https://discovery.ucl.ac.uk/id/eprint/10089480/)
- Deniz Gündüz, Michèle A. Wigger, Tze-Yang Tung, Ping Zhang, Yong Xiao, *Joint Source–Channel Coding: Fundamentals and Recent Progress in Practical Designs*, DOI 10.1109/JPROC.2024.3477331. [저자 최종본](https://perso.telecom-paristech.fr/wigger/JS_Proc.pdf)
