# Project 2: Generative modeling and imputation

`src/Project2` retains mixed-table VAE/GAN generation, conditional VAE imputation, image generation, preprocessing, diagnostics, planning/review, and reports. `integration.py` exposes dataset-independent methods to Project 4. The actual source project focuses on generation/imputation; supervised classification/regression is integrated in Project 4.

Use `python main.py --help`; specify `--raw_dir`, `--processed_dir` or `--bloodmnist_path` for external inputs. `configs/examples/` contains lightweight grouping configurations. Install root shared dependencies and run `python -m pytest -q` here for the retained synthetic/no-training tests. The optional archive-fingerprint test skips when the external archive is absent. Do not include raw/processed tables, images, fitted models or run outputs in Git.
