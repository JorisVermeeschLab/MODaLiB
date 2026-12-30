from typing import List, Optional

import numpy as np
import pandas as pd

from .io import load_profiles
from .stages import Annotation
from .modalities.base import MultimodalData


# Data that are not sample-specific
REFERENCE_KEYS = {
    'CpG Methylation (deconvolution, reference)',
    'FragDeconv-genes',
    'FragDeconv-gene-idx',
    'FragDeconv-R',
    'FragDeconv-Z',
    'FragDeconv-cell-types',
    'FragDeconv-origins',
}


class Dataset(object):

    def __init__(
            self,
            filepaths: List[str],
            annotations: List[Annotation],
            groups: np.ndarray,
            data: Optional[MultimodalData] = None
    ) -> None:
        self.filepaths: List[str] = list(filepaths)
        self.annotations: List[Annotation] = list(annotations)
        self.groups: np.ndarray = np.asarray(groups)
        self.meta: Optional[pd.DataFrame] = None

        self.data: MultimodalData = load_profiles(filepaths) if (data is None) else data

    @property
    def y(self) -> np.ndarray:
        return np.asarray([annot.is_cancer for annot in self.annotations], dtype=int)

    # Labels are always derived from the annotations
    @y.setter
    def y(self, value) -> None:
        pass

    @property
    def sample_ids(self) -> np.ndarray:
        if self.meta is not None:
            return np.asarray(self.meta['sample_id'])
        return np.asarray(self.filepaths, dtype=object)

    # Access to the metadata columns (e.g. dataset.stage, dataset.msi, dataset.tf)
    def __getattr__(self, name: str):
        if name in {'meta', 'data', 'annotations'}:
            raise AttributeError(name)
        meta = self.__dict__.get('meta')
        if (meta is not None) and (name in meta.columns):
            return meta[name].to_numpy()
        raise AttributeError(name)

    @staticmethod
    def subset_data(data: MultimodalData, key: np.ndarray, n: Optional[int] = None) -> MultimodalData:
        new_data = {}
        for mod in data.keys():
            value = data[mod]
            if mod in REFERENCE_KEYS:
                new_data[mod] = value
            elif isinstance(value, np.ndarray) and (value.ndim >= 1) and ((n is None) or (value.shape[0] == n)):
                new_data[mod] = value[key]
            elif isinstance(value, list) and ((n is None) or (len(value) == n)):
                # None is appended to get a one-dimensional array of objects
                new_data[mod] = list(np.asarray(value + [None], dtype=object)[:-1][key])
            else:
                new_data[mod] = value
        return new_data

    def __getitem__(self, key: np.ndarray) -> 'Dataset':
        key = np.asarray(key)
        if key.dtype == bool:
            key = np.where(key)[0]
        dataset = Dataset(
            list(np.asarray(self.filepaths, dtype=object)[key]),
            list(np.asarray(self.annotations, dtype=object)[key]),
            self.groups[key],
            data=Dataset.subset_data(self.data, key, n=len(self))
        )
        if self.meta is not None:
            dataset.meta = self.meta.iloc[key].reset_index(drop=True)
        return dataset

    def __len__(self) -> int:
        return len(self.annotations)

    def __add__(self, other: 'Dataset') -> 'Dataset':

        keys = set(self.data.keys()).intersection(set(other.data.keys()))
        if len(keys) < max(len(set(self.data.keys())), len(set(other.data.keys()))):
            print('Warning: Some modalities are incompatible between datasets')
        data = {}
        for key in keys:
            if key in REFERENCE_KEYS:
                data[key] = self.data[key]
            elif isinstance(self.data[key], list):
                data[key] = self.data[key] + other.data[key]
            else:
                data[key] = np.concatenate((self.data[key], other.data[key]), axis=0)

        dataset = Dataset(
            self.filepaths + other.filepaths,
            self.annotations + other.annotations,
            np.concatenate((self.groups, other.groups), axis=0),
            data=data
        )
        if (self.meta is not None) and (other.meta is not None):
            dataset.meta = pd.concat([self.meta, other.meta], ignore_index=True)
        return dataset
