# Project 3: Multimodal representation learning

`src/project3` retains ECG/demographic and image/text encoders, supervised fusion, contrastive/cross-prediction training, retrieval/classification evaluation, feature caching, planning/review, and reporting. `integration.py` provides the numerical interface used by Project 4.

Use `python main.py --help`. Final configuration templates in `configs/` expand `BIOS774_DATA_ROOT` in input paths; CLI arguments can override them. Set this variable to an absolute external data root. Install the shared root requirements; optional pretrained backbones additionally require `requirements-pretrained.txt`, matching torch/torchvision, and separately obtained weights. The original pinned `requirements.txt` is preserved as a historical preparation specification; the root installer uses `requirements-agent.txt` for the shared environment.

Run `python -m pytest -q` for lightweight retained tests. Neural fitting is excluded from preparation validation and should run in an appropriate compute allocation. Dataset archives, waveform arrays, feature caches and weights are not distributed.
