Zipformer, from https://github.com/k2-fsa/icefall at commit
`bd32d395254517c309a018aab07fcef529167980`, `egs/librispeech/ASR/zipformer/`.
Apache License 2.0; see `LICENSE`. Copyright Xiaomi Corp. and the authors
named in each file.

`zipformer.py`, `scaling.py`, `subsampling.py`, `optim.py`,
`encoder_interface.py`, `fast_kernels.py` and `check_fast_kernels.py` (there
`test_fast_kernels.py`) are as published. `k2.py`, `icefall/` and `lhotse/`
are ours: stand-ins for the few functions those files take from packages that
are otherwise not needed here.
