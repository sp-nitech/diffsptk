# ------------------------------------------------------------------------ #
# Copyright 2022 SPTK Working Group                                        #
#                                                                          #
# Licensed under the Apache License, Version 2.0 (the "License");          #
# you may not use this file except in compliance with the License.         #
# You may obtain a copy of the License at                                  #
#                                                                          #
#     http://www.apache.org/licenses/LICENSE-2.0                           #
#                                                                          #
# Unless required by applicable law or agreed to in writing, software      #
# distributed under the License is distributed on an "AS IS" BASIS,        #
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. #
# See the License for the specific language governing permissions and      #
# limitations under the License.                                           #
# ------------------------------------------------------------------------ #

import numpy as np
import torch

from ..typing import Callable
from ..utils.private import (
    TAU,
    check_size,
    filter_values,
    pack_zeroth,
    to,
    unpack_zeroth,
)
from .base import BaseFunctionalModule, Precomputed


class LineSpectralPairsToLinearPredictiveCoefficients(BaseFunctionalModule):
    """See `this page <https://sp-nitech.github.io/sptk/latest/main/lsp2lpc.html>`_
    for details.

    Parameters
    ----------
    lpc_order : int >= 0
        The order of the LPC, :math:`M`.

    log_gain : bool
        If True, assume the input gain is in logarithmic scale.

    sample_rate : int >= 1 or None
        The sample rate in Hz.

    in_format : ['radian', 'cycle', 'khz', 'hz']
        The input format.

    device : torch.device or None
        The device of this module.

    dtype : torch.dtype or None
        The data type of this module.

    """

    _takes_input_size = True

    def __init__(
        self,
        lpc_order: int,
        log_gain: bool = False,
        sample_rate: int | None = None,
        in_format: str | int = "radian",
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()

        self.in_dim = lpc_order + 1

        self._register_precomputed(self._precompute(**filter_values(locals())))

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        """Convert LSP to LPC.

        Parameters
        ----------
        w : Tensor [shape=(..., M+1)]
            The LSP frequencies.

        Returns
        -------
        out : Tensor [shape=(..., M+1)]
            The LPC coefficients.

        Examples
        --------
        >>> import diffsptk
        >>> lsp2lpc = diffsptk.LineSpectralPairsToLinearPredictiveCoefficients(3)
        >>> w = diffsptk.ramp(3)
        >>> a = lsp2lpc(w)
        >>> a
        tensor([ 0.0000,  0.8658, -0.0698,  0.0335])

        """
        check_size(w.size(-1), self.in_dim, "dimension of LSP")
        return self._call_forward(w)

    @staticmethod
    def _func(w: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        _p = LineSpectralPairsToLinearPredictiveCoefficients._precompute(
            w.size(-1) - 1, *args, **kwargs, device=w.device, dtype=w.dtype
        )
        return LineSpectralPairsToLinearPredictiveCoefficients._apply_precomputed(
            _p, w=w
        )

    @staticmethod
    def _check(
        lpc_order: int, log_gain: bool, sample_rate: int | None, in_format: str | int
    ) -> None:
        if lpc_order < 0:
            raise ValueError("lpc_order must be non-negative.")
        if in_format in (2, 3, "hz", "khz") and (
            sample_rate is None or sample_rate <= 0
        ):
            raise ValueError("sample_rate must be positive.")

    @staticmethod
    def _precompute(
        lpc_order: int,
        log_gain: bool,
        sample_rate: int | None,
        in_format: str | int,
        device: torch.device | None,
        dtype: torch.dtype | None,
    ) -> Precomputed:
        LineSpectralPairsToLinearPredictiveCoefficients._check(
            lpc_order, log_gain, sample_rate, in_format
        )

        if in_format in (0, "radian"):
            formatter = lambda x: x
        elif in_format in (1, "cycle"):
            formatter = lambda x: x * TAU
        elif in_format in (2, "khz"):
            if sample_rate is None:
                raise ValueError(
                    "sample_rate must be specified when in_format is 'khz'."
                )
            formatter = lambda x: x * (TAU / sample_rate * 1000)
        elif in_format in (3, "hz"):
            if sample_rate is None:
                raise ValueError(
                    "sample_rate must be specified when in_format is 'hz'."
                )
            formatter = lambda x: x * (TAU / sample_rate)
        else:
            raise ValueError(f"in_format {in_format} is not supported.")

        # The LPC coefficients are computed from the values of A(z) = (P(z) + Q(z)) / 2
        # at z = exp(j * theta), theta = 2 * pi * n / (M + 1), by the inverse DFT.
        # On the unit circle, each second-order factor of P(z) and Q(z) becomes
        # exp(-j * theta) * 2 * (cos(theta) - cos(w)) and the remaining factor is
        # given in closed form. This avoids the accumulation of rounding errors in
        # the multiplication of polynomials.
        M = lpc_order
        theta = np.arange((M + 1) // 2 + 1) * (2 * np.pi / (M + 1))
        sign = 0.5 * (-1) ** np.arange(len(theta))
        if M % 2 == 0:
            weight_p = sign * 2 * np.sin(0.5 * theta)  # From 1 - z^{-1}.
            weight_q = sign * 2 * np.cos(0.5 * theta)  # From 1 + z^{-1}.
        else:
            weight_p = sign * 2 * np.sin(theta)  # From 1 - z^{-2}.
            weight_q = sign

        params = {"device": device, "dtype": dtype}
        return Precomputed(
            values={"log_gain": log_gain, "formatter": formatter},
            tensors={
                "cos_theta": to(np.cos(theta), **params),
                "weight_p": to(weight_p, **params),
                "weight_q": to(weight_q, **params),
            },
        )

    @staticmethod
    def _forward(
        w: torch.Tensor,
        *,
        log_gain: bool,
        formatter: Callable,
        cos_theta: torch.Tensor,
        weight_p: torch.Tensor,
        weight_q: torch.Tensor,
    ) -> torch.Tensor:
        M = w.size(-1) - 1
        K, w = unpack_zeroth(w)
        if log_gain:
            K = torch.exp(K)

        if M == 0:
            return K

        w = formatter(w)
        x = torch.cos(w).unsqueeze(-1)
        p = torch.prod(2 * (cos_theta - x[..., 1::2, :]), dim=-2)
        q = torch.prod(2 * (cos_theta - x[..., 0::2, :]), dim=-2)
        A = torch.complex(weight_q * q, weight_p * p)
        a = torch.fft.irfft(A, n=M + 1)[..., 1:]
        a = pack_zeroth(K, a)
        return a
