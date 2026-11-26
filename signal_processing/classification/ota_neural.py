"""Optional TorchScript estimator for short, complete IQ frames."""

from io import BytesIO

import numpy as np


class TorchIQScores:
    def __init__(self, network, classes):
        self.network = network
        self.classes_ = np.asarray(classes)
        self._module = None

    def __getstate__(self):
        return dict(network=self.network, classes_=self.classes_, _module=None)

    def predict_iq_proba(self, iq):
        import torch

        if self._module is None:
            self._module = torch.jit.load(BytesIO(self.network), map_location="cpu").eval()
        scale = np.maximum(np.abs(iq.real), np.abs(iq.imag)).max(axis=1, keepdims=True)
        normalized = iq / np.where(scale > 0, scale, 1)
        parts = np.stack((normalized.real, normalized.imag), axis=1).astype(np.float32)
        with torch.inference_mode():
            return self._module(torch.from_numpy(parts)).softmax(dim=1).numpy()
