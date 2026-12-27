# SubPipe dataset audit

Data scope **SUBPIPE_RANGE_SAMPLE**.
Read 120 Cam0 images, 120 matching label PNGs, and 0 orphan labels.
Observed mask codes and counts {0: 411476649, 1: 79242474, 8388608: 2490477}.
Split status **READY** with {'train': 71, 'excluded': 2, 'val': 23, 'test': 24}.
Manifest SHA-256 `59691aede6ec842dccfff22124504bbf2ecdaf0e0bd6ab43aaecba5276fd21e1`.
Telemetry alignment compares camera filenames with exported CSV rows. SubPipe camera-aligned values are interpolated from asynchronous sensor recordings.
Native sensor sampling cadence and synchronization accuracy are unavailable from this export.
Cross-split separation and duplicate hashes are reported in split_leakage_checks.csv.
The local frame cadence reflects the input subset. Archive cadence is reported separately when available.

The flat SubPipeMini acquisition is one mission. Five contiguous time blocks are controlled groups, with a timestamp exclusion gap between splits.

Overlay sample Chunk2/1693573935.916. SubPipe is a public dataset of a submarine outfall pipeline, property of Oceanscan-MST. Acquired by an Oceanscan-MST LAUV during Challenge Camp 1 of H2020 REMARO.
