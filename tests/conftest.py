"""Test bootstrap: make `src` importable and keep the tests independent of heavy libraries.

PyTorch is only needed by the LSTM code path, which these tests do not exercise,
but `src.training.model_inference` imports it at module level. If torch is not
installed, a tiny stub is registered so the import succeeds. (scipy/statsmodels/
sklearn are imported first because they probe for torch while importing.)
"""

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import scipy.stats  # noqa: E402,F401
import sklearn.linear_model  # noqa: E402,F401
import statsmodels.tsa.statespace.sarimax  # noqa: E402,F401

try:
    import torch  # noqa: F401
except ImportError:
    torch = types.ModuleType("torch")
    torch.Tensor = type("Tensor", (), {})
    torch.nn = types.ModuleType("torch.nn")
    torch.nn.Module = object
    torch.utils = types.ModuleType("torch.utils")
    torch.utils.data = types.ModuleType("torch.utils.data")
    torch.utils.data.DataLoader = torch.utils.data.TensorDataset = object
    sys.modules.update({"torch": torch, "torch.nn": torch.nn, "torch.utils": torch.utils, "torch.utils.data": torch.utils.data})
