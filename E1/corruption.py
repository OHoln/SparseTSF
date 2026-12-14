import numpy as np
import pandas as pd
from torch.utils.data import Subset

LEVELS = {
    "sample": (0.05, 0.50),
    "noise": (0.1, 0.5),
    "missing": (0.10, 0.30),
    "outliers": (0.01, 0.05),
}


def corrupt(train, kind, level, seed):
    from copy import copy

    if kind == "clean":
        return train

    rng = np.random.default_rng(seed)
    if kind == "sample":
        count = max(1, round(len(train) * level))
        indices = rng.permutation(len(train))[:count]
        return Subset(train, indices.tolist())

    result = copy(train)
    values = train.data_x.copy()
    if kind == "noise":
        values += rng.normal(0, level, values.shape)
    elif kind in ("missing", "outliers"):
        count = round(values.size * level)
        indices = rng.choice(values.size, size=count, replace=False)
        if kind == "missing":
            values.flat[indices] = np.nan
        else:
            values.flat[indices] += rng.choice([-5, 5], size=count)
    else:
        raise ValueError(f"Unknown E1 condition: {kind}")

    if kind == "missing":
        values = pd.DataFrame(values).ffill().fillna(0).to_numpy()
    result.data_x = values
    return result
