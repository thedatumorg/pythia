from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Sequence
import numpy as np


@dataclass
class RollingSampler:
    """
    Sampler for rolling-window arrays (shape: N,...).

    Modes:
      - none:    keep all
      - even:    step evenly through windows
      - random:  pick random subset
      - indices: use explicit indices
    """
    mode: str = "none"                          # "none" | "even" | "random" | "indices"
    sampling_rate: Optional[float] = None       # fraction in (0,1]
    sampling_number: Optional[int] = None       # exact number of samples (highest priority)
    stride: Optional[int] = None                # step for even mode
    indices: Optional[Sequence[int]] = None     # explicit indices
    keep_order: bool = True
    random_state: Optional[int] = None

    def choose_indices(self, N: int) -> np.ndarray:
        """Compute sampled indices (shape M,)."""
        if N <= 0:
            return np.array([], dtype=int)

        mode = self.mode.lower()

        if mode == "none":
            idx = np.arange(N, dtype=int)

        elif mode == "even":
            if self.sampling_number is not None:
                stride = max(1, int(np.floor(N / self.sampling_number)))
            elif self.sampling_rate is not None:
                k = max(1, int(np.floor(N * float(self.sampling_rate))))
                stride = max(1, int(np.floor(N / k)))
                # stride = int(1/self.sampling_rate) # original implementation
            elif self.stride is not None:
                stride = max(1, int(self.stride))
            else:
                stride = 1
            idx = np.arange(0, N, stride, dtype=int)

        elif mode == "random":
            rng = np.random.default_rng(self.random_state)
            if self.sampling_number is not None:
                k = max(1, min(N, int(self.sampling_number)))
            elif self.sampling_rate is not None:
                k = max(1, min(N, int(np.floor(N * float(self.sampling_rate)))))
            else:
                k = max(1, int(np.ceil(N / 2)))  # default: half
            idx = rng.choice(N, size=k, replace=False)
            if self.keep_order:
                idx = np.sort(idx)

        elif mode == "indices":
            if self.indices is None:
                raise ValueError("mode='indices' requires `indices`.")
            idx = np.asarray(self.indices, dtype=int)
            idx = idx[(idx >= 0) & (idx < N)]
            if self.keep_order:
                idx = np.unique(idx)  # sorted unique
            else:
                _, pos = np.unique(idx, return_index=True)
                idx = idx[np.sort(pos)]

        else:
            raise ValueError("Unknown mode. Choose from {'none','even','random','indices'}.")

        return idx

    def sample(self, arr: np.ndarray) -> np.ndarray:
        """Return sampled subset of arr (shape M,...)."""
        N = arr.shape[0]
        idx = self.choose_indices(N)
        return arr[idx]
