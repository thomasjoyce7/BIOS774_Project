"""Split-preserving BloodMNIST adapter, adapted from the Project 1 loader."""
from pathlib import Path
import numpy as np

DEFAULT_PATH = Path(__file__).resolve().parents[2] / 'data/raw/bloodmnist/bloodmnist.npz'
CLASS_NAMES = ['basophil', 'eosinophil', 'erythroblast', 'immature granulocyte',
               'lymphocyte', 'monocyte', 'neutrophil', 'platelet']


def load_bloodmnist(path=DEFAULT_PATH, *, split='train'):
    """Read the local NPZ without downloading, keeping original images and labels."""
    if split not in ('train', 'val', 'test'):
        raise ValueError('split must be train, val, or test')
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Existing BloodMNIST archive missing: {path}; supply --bloodmnist_path.')
    with np.load(path, allow_pickle=False) as archive:
        keys = [f'{split}_images', f'{split}_labels']
        if not all(k in archive for k in keys):
            raise ValueError(f'BloodMNIST archive requires {keys}; generic X fallback is disabled.')
        images, labels = (archive[k] for k in keys)
    labels = labels.reshape(-1)
    if images.ndim != 4 or images.shape[1:] != (28, 28, 3) or not len(images):
        raise ValueError('Expected nonempty NHWC 28 x 28 RGB images.')
    if images.dtype != np.uint8:
        raise ValueError('Expected original uint8 pixels in [0,255].')
    if len(labels) != len(images) or not np.isin(labels, np.arange(8)).all():
        raise ValueError('Expected matching labels in 0..7.')
    return images, labels


class BloodMNISTDataset:
    """PyTorch-compatible map dataset; normalize each item only when requested.

    Labels remain available for later diagnostics, outside generative inputs.
    Use train for fitting, val for tuning, test for final evaluation only.
    """
    def __init__(self, path=DEFAULT_PATH, *, split='train', normalization='vae'):
        if normalization not in ('vae', 'gan'):
            raise ValueError('normalization must be vae ([0,1]) or gan ([-1,1])')
        self.images, self.labels = load_bloodmnist(path, split=split)
        self.split, self.normalization = split, normalization

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        import torch
        image = torch.from_numpy(self.images[index].copy()).permute(2, 0, 1).float() / 255
        if self.normalization == 'gan':
            image = image * 2 - 1
        return image, int(self.labels[index])
