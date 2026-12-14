"""Compatibility for the unmodified official entry point on local Python."""

import numpy as np
import torch

if not hasattr(np, "Inf"):
    np.Inf = np.inf

if not torch.cuda.is_available():
    official_load = torch.load

    def load_on_cpu(*args, **kwargs):
        if kwargs.get("map_location") == "cuda:0":
            kwargs["map_location"] = "cpu"
        return official_load(*args, **kwargs)

    torch.load = load_on_cpu
