# This file includes code adapted from the toto Time-Series Foundation Model
# (https://github.com/DataDog/toto)
# 
# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# 
# Modified by the pythia authors.
# Changes: merged selected routines from toto modules and refactored 
# for further integration with custom forecasting API.

import torch
import torch.nn.functional as F


class SwiGLU(torch.nn.Module):
    """
    https://arxiv.org/abs/2002.05202
    NOTE: x should be 2x the size you want
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Note this ordering is unusual, but is done so to match xFormers
        gate, x = x.chunk(2, dim=-1)
        return F.silu(gate) * x
