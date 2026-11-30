# Project 4: Integrated biomedical agent

From this directory, the offline examples in `examples/` run on a small authored synthetic CSV. `--plan-file` supplies an offline planning fixture, not a live autonomous decision. The code loads sibling Projects 1–3 automatically; `--runtime path/to/runtime.local.json` can override `project1_root`, `project2_root`, `project3_root`, and their Python interpreters. Defaults use the active interpreter.

Final templates in `configs/final/` retain the original experimental settings and scientific objectives. Only external input locations and output directories are changed. They use this configurable layout:

```text
$BIOS774_DATA_ROOT/
├── prepared/ptbxl_v1/             # ecg.npy, demographics.npy, ids.csv, metadata.csv, manifest.json
├── prepared/ptbxl_waveform_v1/    # source_waveform_ids.csv, manifest.json
├── ptbxl_processed/              # original unnormalized 100 Hz waveform cache and identity metadata
├── annotations/ptbxl_evaluation/ # metadata.csv with age/sex/missingness, joined by sample_id
├── final_inputs/                 # prepared roco_* and mimic_* files named in the requests
├── rocov2/                       # original captions, image ZIPs, concepts, CUI mapping and licenses
├── compatible_frozen_features/  # identity-checked task-independent backbone feature cache
└── pretrained_cache/            # torch/ and huggingface/ pretrained weights
```

Set `export BIOS774_DATA_ROOT=/absolute/path/to/external/data`. Symlinks within that external directory can reuse existing Longleaf data without duplication. Alternatively, edit a private copy of the request to point directly to your files. Never put data or credentials into the repository. Dataset manifests may contain original absolute source paths and fingerprints; use freshly generated manifests when relocating raw inputs rather than silently changing their provenance.

## Preparation and execution

`python scripts/data/prepare_final_inputs.py --help` documents explicit paths for the three datasets. This tool retains the original deterministic preparation rules: PTB-XL descriptors and development partitions; MIMIC earliest-admission reconstruction and seeded patient partitions; ROCOv2 aligned frozen image/text arrays, caption groups, and evaluation-only multilabel concepts. It performs no fitting, downloads, or API calls. Run substantive preparation on an appropriate compute node.

PTB-XL preparation requires the existing validated unnormalized 100 Hz cache (`dataset.json`, `COMPLETE.json`, `waveforms.npy`, `recording_ids.npy`, `labels.csv`) and raw metadata/checksums. `scripts/data/prepare_waveform_option.py --cache ... --data-root ...` writes the waveform identity manifest without copying signals. Its configured waveform location must match the final request. The optional evaluation metadata CSV must be supplied separately or set `evaluation_metadata_path` to null and `evaluation_group_columns` to an empty list; doing so omits the subgroup analyses.

ROCOv2 preparation requires previously extracted task-independent frozen backbone caches; it does not fabricate or download these. Fresh extraction is available through Project 3's `python scripts/extract_features.py --help` wrapper, using an explicit compatible frozen-backbone plan and external cache path. Cache identities include source fingerprints; historical caches can require fresh extraction after source/environment changes. The original one-off compatibility migration and its historical dependencies are deliberately omitted. Supply a compatible cache or update `frozen_feature_cache_root` to a new external cache location; fresh extraction requires weights and compute.

MIMIC preparation takes explicit `--mimic-raw` and `--mimic-processed` directories, verifies the processed rows against the raw tables, and writes the three `mimic_*` files. Project 2's CLI provides the initial deterministic preprocessing. No patient records are distributed here.

Once data and resources are configured, an explicit new run uses:

```bash
python -B main.py --request configs/final/ptbxl_request.json --inspect-only
# Omitting --inspect-only and --plan-file enables live planning and review.
```

For Slurm use `--submit --partition ... --account ... --python /path/to/python`, with QOS configured as needed. Outputs remain under this Project 4 checkout and are ignored by Git. Model aliases and cost estimates in final requests are historical experimental settings, not current availability/pricing guarantees.

Set `orchestration.mode` to `hierarchical` to enable the retained module-specific planners. They use the same call ledger, bounded response schemas and central review. Offline tests inject planner/reviewer responses to verify these paths without network calls.

Reports for **new runs** are produced by the orchestration/reporting pipeline; final PDF rendering needs Pandoc/XeLaTeX. Exact regeneration of the three supplied publication PDFs also requires original retained run artifacts/figures, which are not distributed. Read the existing PDFs directly; this preparation never regenerates them.
