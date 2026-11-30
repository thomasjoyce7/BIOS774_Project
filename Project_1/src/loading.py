"""Dataset adapters; numerical planning does not depend on dataset names."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


@dataclass
class Dataset:
    X: object
    name: str = "dataset"
    labels: object = None
    metadata: dict = field(default_factory=dict)
    observation_names: object = None

    def __post_init__(self):
        if not hasattr(self.X, "shape") or len(self.X.shape) not in (2, 3, 4):
            raise ValueError("Expected a 2D table/matrix or a batch of images (3D/4D).")
        if any(d == 0 for d in self.X.shape) or self.X.shape[0] < 3:
            raise ValueError("Dataset requires at least three samples and nonempty features.")
        if self.labels is not None:
            self.labels = np.asarray(self.labels).reshape(-1)
            if len(self.labels) != self.X.shape[0] or pd.isna(self.labels).any():
                raise ValueError("Labels must be nonmissing and match the number of samples.")


def load_dataset(dataset=None, *, path=None, data_dir="data/raw", split="train", label_column=None):
    """Load H5AD, MedMNIST/generic NPZ, NPY, or CSV; never infer label columns."""
    if split not in ("train", "val", "test"):
        raise ValueError("split must be train, val, or test")
    if path is None:
        paths = {"bloodmnist": "bloodmnist/bloodmnist.npz"}
        if dataset not in paths:
            raise ValueError("Provide a supported dataset name or --path.")
        path = Path(data_dir) / paths[dataset]
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset: {path}. Supply an existing input via --path.")
    labels, metadata = None, {"source": str(path), "split": None}
    observation_names = None
    if path.suffix == ".h5ad":
        import anndata
        adata = anndata.read_h5ad(path)
        X = adata.X
        observation_names = adata.obs_names.copy()
        metadata["observation_metadata_columns"] = list(map(str, adata.obs.columns))
        metadata["feature_metadata_columns"] = list(map(str, adata.var.columns))
        if label_column is not None:
            if label_column not in adata.obs:
                raise ValueError(f"Missing observation label column: {label_column}")
            labels = adata.obs[label_column].to_numpy()
    elif path.suffix == ".csv":
        X = pd.read_csv(path)
        if label_column is not None:
            if label_column not in X:
                raise ValueError(f"Missing label column: {label_column}")
            labels = X.pop(label_column).to_numpy()
    elif path.suffix == ".npy":
        X = np.load(path, allow_pickle=False, mmap_mode="r")
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "format" in archive.files:
                X = sparse.load_npz(path)
            else:
                key = f"{split}_images" if f"{split}_images" in archive else "X"
                if key not in archive:
                    raise ValueError("NPZ must contain X or the requested split_images array.")
                X = archive[key]
                label_key = f"{split}_labels" if key != "X" else "y"
                labels = archive[label_key] if label_key in archive else None
                if key != "X":
                    metadata["split"] = split
    else:
        raise ValueError("Supported formats: .csv, .npy, .npz, .h5ad")
    return Dataset(X, dataset or path.stem, labels, metadata, observation_names)


def align_cell_types(barcodes, annotations):
    """Left-align a barcode-indexed Series without filtering or reordering cells."""
    barcodes = pd.Index(barcodes)
    if not barcodes.is_unique or barcodes.isna().any() or (barcodes == "").any():
        raise ValueError("Raw cell barcodes must be unique and nonempty.")
    if not annotations.index.is_unique or annotations.index.isna().any() or (annotations.index == "").any():
        raise ValueError("Annotation barcodes must be unique and nonempty.")
    if not barcodes.isin(annotations.index).any():
        raise ValueError("No annotation barcodes match the input cells.")
    return annotations.astype("string").replace("", pd.NA).reindex(barcodes).fillna("Unannotated").rename("cell_type")


def resolve_cell_type_annotations(data, path=None):
    """Resolve explicitly supplied visualization-only annotations."""
    return Path(path) if path is not None else None


def load_cell_types(path, data):
    """Load visualization-only annotations, independently of Dataset.labels."""
    if data.observation_names is None:
        raise ValueError("Cell-type annotations require an H5AD input with cell barcodes.")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"barcode", "cell_type"}.issubset(frame.columns):
        raise ValueError("Annotation CSV must contain barcode and cell_type columns.")
    return align_cell_types(data.observation_names, frame.set_index("barcode")["cell_type"]).to_numpy()
