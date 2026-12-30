import os
from typing import Dict, List

import numpy as np


def load_profiles(filepaths: List[str]) -> Dict[str, np.ndarray]:
    if len(filepaths) == 0:
        return {}

    not_found = []
    for filepath in filepaths:
        if not os.path.exists(filepath):
            not_found.append(filepath)
    if not_found:
        raise FileNotFoundError(str(not_found))

    data = [np.load(filepath) for filepath in filepaths]
    keys = list(data[0].keys())
    out = {}
    for key in keys:

        invalid = []
        for filepath, d in zip(filepaths, data):
            if key not in d:
                invalid.append(filepath)
        #if invalid:
        #    raise KeyError(f'Key "{key}" missing in {invalid}')
        if not invalid:
            try:
                out[key] = [d[key] for d in data]
                out[key] = np.asarray(out[key])
            except ValueError:
                pass
    return out
