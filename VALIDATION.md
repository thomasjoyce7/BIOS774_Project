# Submission validation — November 29, 2026

The repository was prepared by copying files into this independent directory. No original development source or final PDF was modified. SHA256 checks verified all **223 copied source files** against their original locations; `SOURCE_MANIFEST.json` records source and submitted hashes. Source locations in that manifest and report provenance are archival references, not runtime dependencies.

## Retained implementation

| Project | Python source modules | Contents |
| --- | ---: | --- |
| 1 | 18 | EDA agent, inspection/loading, preprocessing, linear/manifold methods, geometry/evaluation, planning/review, figures and reports |
| 2 | 46 | Original reusable package, table/image VAE/GAN models, conditional imputation, diagnostics, planning/review, reports and generic integration |
| 3 | 32 | Original reusable package, multimodal encoders/objectives, training, feature caches, evaluation, planning/review, reports and generic integration |
| 4 | 57 | Central planner/reviewer/orchestrator, optional hierarchy, contracts, isolated workers, Projects 1–3 adapters, analytical modules, input preparation and reports |

Text line endings are normalized to LF in the copy. The copy adapts sibling runtime roots to `Project_1`–`Project_3`, expands environment variables in Project 3/4 input paths, removes the excluded dataset's dedicated preparation function and Project 1 built-in shortcut/report wording, and skips an archive-specific test when its external dataset is absent. Generic H5AD, sparse-count and explicit annotation functionality remains. Final request templates preserve analytical/resource/planning settings while changing data paths and output locations. Portable preparation wrappers replace campaign-specific scripts that depended on historical artifacts or pasted prompts.

## Executed checks

All tests used the existing Python 3.11 environment, blank API credentials, single CPU thread settings, and no live network/API transports. No full experiments, neural fitting, downloads or GPU work were initiated.

| Check | Result |
| --- | --- |
| Project 2 retained tests | **36 passed, 1 skipped** (excluded external image archive) |
| Project 3 retained tests | **19 passed, 1 skipped** (compute-gated encoder check on login host) |
| Project 4 original retained suite, `-m 'not compute'` | **140 passed, 3 skipped, 8 deselected** |
| Project 4 added portability checks | **6 passed** |
| Project 4 relocated waveform-script checks | **10 passed**, already included in the 140-test suite; rerun after script adaptation |
| Added synthetic ROCOv2/MIMIC preparation checks | **2 passed** |
| Python source parsing | All retained Python files parsed successfully |
| CLI entry points | Help commands passed for Projects 1–4 and all three preparation/extraction wrappers |
| Project 1 standalone smoke | Offline numerical EDA completed successfully on 30 synthetic rows |
| Project 3 path resolution | Real CLI config loading expanded the external data root correctly, with execution replaced by a local assertion |
| PDFs | SHA256 equality to originals, dataset text, expected page counts, and every-page rasterization all passed |
| Git exclusions | Data, waveform/image archives, model weights, outputs and credentials ignored; three PDFs and required synthetic fixture included |
| Credential audit | No API-key/token/private-key pattern matches in retained files or extracted PDF text |

Distinct passing tests total **203**, with **5 skipped** and **8 compute tests excluded**. Project 4's three skips cover optional H5AD tests when `anndata` is unavailable. Existing estimator/convergence and intentional malformed-contract serializer warnings were observed; no test failed in the final checks. Integration checks executed all eight retained Project 1 reduction methods, general predictive/statistical workflows, native Project 2/3 planning interfaces, centralized scientific review, bounded revision, and optional hierarchical delegation. Live LLM behavior and neural optimization were not revalidated.

To repeat the lightweight regression suites from the repository root:

```bash
python scripts/validate.py
```

Tests create ignored output under `Project_4/outputs/`. This preparation removed those test artifacts after validation.

## Final reports

All originals are under:

`/work/users/t/j/tjoyce7/BIOS774/Project4/outputs/phase12b/20261129T172513Z/deliverables/`

| Submission file | Dataset | Original filename | Pages | Retained experiment |
| --- | --- | --- | ---: | --- |
| `generated_report_1.pdf` | PTB-XL | `generated_report_2_phase_12b.pdf` | 9 | Phase 9, round 0 |
| `generated_report_2.pdf` | ROCOv2 | `generated_report_3_phase_12b.pdf` | 10 | Phase 11, round 1 |
| `generated_report_3.pdf` | MIMIC-IV Demo | `generated_report_4_phase_12b.pdf` | 11 | Phase 11, round 0 |

The development README, Phase 12B completion record, verification manifest and newest deliverable timestamps agree on this selection. The PDFs were copied without regeneration. Full absolute paths and hashes are in `AI_Generated_Reports/provenance.json`. ROCOv2's acceptance with limitations and MIMIC's unresolved scientific review remain part of the final reports.

## Exclusions and reproduction limits

- No raw/processed biomedical data, patient tables, waveform/image archives, pretrained weights, numerical caches, fitted checkpoints, Slurm logs, earlier reports, duplicate submission packages or development environments are included. Only an authored synthetic CSV is retained.
- The excluded dataset's experiments, configurations, reports and dedicated preparation/annotation utilities are omitted. General-purpose numerical, H5AD and sparse-data tools remain available.
- The dataset roots are configurable; no runtime path requires the author's home directory. External manifests and feature caches may still contain original provenance paths and source-code fingerprints. Relocate/reprepare them explicitly; incompatible cache identities can require fresh extraction.
- Full final experiments require separately obtained data, pretrained weights where applicable, an appropriate compute allocation, and explicit live API credentials/settings. They were not rerun. The data preparation wrappers were checked on synthetic fixtures, not rerun on the excluded biomedical cohorts.
- Exact regeneration of the existing publication PDFs requires historical retained results, figures and supplements, deliberately omitted here. The reporting code remains available for new runs; PDF rendering additionally requires Pandoc/XeLaTeX. Existing PDFs open independently.
- No fresh dependency installation was attempted. The root requirement ranges are combined for a shared environment; original per-project dependency files remain. GPU/pretrained setups need compatible PyTorch/torchvision/CUDA packages. Project 3's pinned preparation file is archival; the root installation uses its agent requirements.
- Models/prices in experiment configurations are historical settings. Review availability, estimates and resource budgets before a new live experiment. Scientific review limitations and prior test exposure are disclosed rather than repaired by repository packaging.

## Git preparation

A local repository on branch `main` is initialized, with submission files staged for review and the initial commit. No commit, remote, push or publication was made. The three final PDFs are included in the index. Repository size and largest files are reported in the preparation summary accompanying this repository.
