"""Training-only mixed feature transformations with explicit observed masks."""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Encoded:
    inputs: np.ndarray
    continuous: np.ndarray
    continuous_mask: np.ndarray
    categorical: np.ndarray
    categorical_mask: np.ndarray
    unknown_counts: dict


class MixedPreprocessor:
    def __init__(self, feature_types, los_transform='identity', category_grouping=()):
        from .category_grouping import CategoryGrouper
        self.grouper = CategoryGrouper(feature_types, category_grouping)
        self.feature_types = dict(feature_types)
        self.continuous = [c for c, kind in feature_types.items() if kind == 'continuous']
        self.categorical = [c for c, kind in feature_types.items() if kind == 'categorical']
        self.los_transform = los_transform

    def _numeric(self, frame, column):
        values = pd.to_numeric(frame[column], errors='raise').to_numpy(dtype=float)
        if np.isinf(values).any():
            raise ValueError(f'Infinite input in {column}.')
        if column == 'length_of_stay_days' and self.los_transform == 'log1p':
            if np.any(values < 0):
                raise ValueError('log1p LOS requires nonnegative values.')
            values = np.log1p(values)
        return values

    def fit(self, train):
        train = self.grouper.fit(train).transform(train)
        self.statistics, self.vocabularies, self.frequencies = {}, {}, {}
        for column in self.continuous:
            values = self._numeric(train, column)
            observed = values[np.isfinite(values)]
            if not len(observed):
                raise ValueError(f'No observed training values for {column}.')
            self.statistics[column] = {'mean': float(observed.mean()), 'scale': float(observed.std()) or 1.0}
        for column in self.categorical:
            observed = train[column].dropna().astype(str)
            vocab = sorted(observed.unique().tolist())
            if not vocab:
                raise ValueError(f'No observed training categories for {column}.')
            self.vocabularies[column] = vocab
            counts = observed.value_counts()
            self.frequencies[column] = [float(counts[v] / len(observed)) for v in vocab]
        return self

    def group_frame(self, frame):
        return self.grouper.transform(frame)

    def transform(self, frame):
        frame = self.group_frame(frame)
        n = len(frame)
        cont = np.zeros((n, len(self.continuous)), dtype=np.float32)
        cont_mask = np.zeros_like(cont)
        cats = np.zeros((n, len(self.categorical)), dtype=np.int64)
        cat_mask = np.zeros_like(cats, dtype=np.float32)
        inputs, unknown = [], {}
        for i, column in enumerate(self.continuous):
            values = self._numeric(frame, column)
            stats = self.statistics[column]
            valid = np.isfinite(values)
            cont[valid, i] = ((values[valid] - stats['mean']) / stats['scale']).astype(np.float32)
            cont_mask[:, i] = valid
        inputs.append(cont)
        for i, column in enumerate(self.categorical):
            lookup = {v: j for j, v in enumerate(self.vocabularies[column])}
            encoded = frame[column].astype('string').map(lookup)
            valid = encoded.notna().to_numpy()
            cats[valid, i] = encoded[valid].to_numpy(dtype=np.int64)
            cat_mask[:, i] = valid
            onehot = np.zeros((n, len(lookup)), dtype=np.float32)
            onehot[np.flatnonzero(valid), cats[valid, i]] = 1
            inputs.append(onehot)
            unknown[column] = int((frame[column].notna().to_numpy() & ~valid).sum())
        # Missing/unknown inputs use zero fill plus masks, never a decoder category.
        inputs.extend([cont_mask, cat_mask])
        return Encoded(np.concatenate(inputs, axis=1), cont, cont_mask, cats, cat_mask, unknown)

    @property
    def input_dim(self):
        return 2 * len(self.continuous) + len(self.categorical) + sum(map(len, self.vocabularies.values()))

    def inverse(self, continuous_values, categorical_indices):
        frame = pd.DataFrame(index=range(len(continuous_values)))
        for i, column in enumerate(self.continuous):
            stats = self.statistics[column]
            values = continuous_values[:, i] * stats['scale'] + stats['mean']
            if column == 'length_of_stay_days' and self.los_transform == 'log1p':
                # Let the finite-output safeguard reject numerical overflow.
                with np.errstate(over='ignore'):
                    values = np.expm1(values)
            frame[column] = values
        for i, column in enumerate(self.categorical):
            frame[column] = np.asarray(self.vocabularies[column])[categorical_indices[:, i]]
        return frame[list(self.feature_types)]

    def to_dict(self):
        return {'feature_types': self.feature_types, 'los_transform': self.los_transform,
                'category_grouping': self.grouper.to_dict(),
                'statistics': self.statistics, 'vocabularies': self.vocabularies, 'frequencies': self.frequencies,
                'missing_policy': 'Zero-filled values plus observed masks; VAE masks reconstruction, while tabular GAN models the encoded values and mask distribution.',
                'rare_policy': 'Only explicitly selected variables use train-fitted grouping; generation retains the grouped representation.',
                'unknown_policy': 'Categories still unrepresented after selected grouping are masked from reconstruction, counted, and retained in grouped distribution comparisons.'}

    @classmethod
    def from_dict(cls, data):
        instance = cls(data['feature_types'], data['los_transform'])
        from .category_grouping import CategoryGrouper
        instance.grouper = CategoryGrouper.from_dict(data.get('category_grouping', {}), data['feature_types'])
        instance.statistics = data['statistics']
        instance.vocabularies = data['vocabularies']
        instance.frequencies = data['frequencies']
        return instance
