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

import warnings

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..utils.private import next_power_of_two, to
from .base import BaseNonFunctionalModule


def make_prototype_filter(
    n_band: int,
    filter_order: int,
    alpha: float = 100,
    n_iter: int = 100,
    step_size: float = 1e-2,
    decay: float = 0.5,
    eps: float = 1e-6,
) -> tuple[np.ndarray, bool]:
    """Make the prototype filter of a cosine-modulated filter bank.

    Parameters
    ----------
    n_band : int >= 1
        The number of subbands, :math:`K`.

    filter_order : int >= 2
        The order of the filters, :math:`M`.

    alpha : float > 0
        The stopband attenuation in dB.

    n_iter : int >= 1
        The number of iterations to find optimal filter-bank coefficients.

    step_size : float > 0
        The step size of optimization.

    decay : float > 0
        The decay factor of the step size.

    eps : float >= 0
        The convergence criterion.

    Returns
    -------
    prototype_filter : ndarray [shape=(M + 1,)]
        The prototype filter coefficients.

    is_converged : bool
        Whether the optimization is converged.

    """
    if n_band <= 0:
        raise ValueError("n_band must be positive.")
    if filter_order <= 1:
        raise ValueError("filter_order must be greater than or equal to 2.")
    if n_iter <= 0:
        raise ValueError("n_iter must be positive.")
    if alpha <= 0:
        raise ValueError("alpha must be positive.")
    if step_size <= 0:
        raise ValueError("step_size must be positive.")
    if decay <= 0:
        raise ValueError("decay must be positive.")
    if eps < 0:
        raise ValueError("eps must be non-negative.")

    def alpha_to_beta(alpha):
        if alpha <= 21:
            return 0
        elif alpha <= 50:
            a = alpha - 21
            return 0.5842 * np.power(a, 0.4) + 0.07886 * a
        else:
            a = alpha - 8.7
            return 0.1102 * a

    w = np.kaiser(filter_order + 1, alpha_to_beta(alpha))
    x = np.arange(filter_order + 1) - 0.5 * filter_order

    fft_length = next_power_of_two(filter_order + 1)
    index = fft_length // (4 * n_band)

    omega = np.pi / (2 * n_band)
    best_abs_error = np.inf

    is_converged = False
    for _ in range(n_iter):
        with np.errstate(invalid="ignore"):
            h = np.sin(omega * x) / (np.pi * x)
        if filter_order % 2 == 0:
            h[filter_order // 2] = omega / np.pi

        prototype_filter = h * w
        H = np.fft.rfft(prototype_filter, n=fft_length)

        error = np.square(np.abs(H[index])) - 0.5
        abs_error = np.abs(error)
        if abs_error < eps:
            is_converged = True
            break

        if abs_error < best_abs_error:
            best_abs_error = abs_error
            omega -= np.sign(error) * step_size
        else:
            step_size *= decay
            omega -= np.sign(error) * step_size

    return prototype_filter, is_converged


def make_cosine_modulation(
    n_band: int, filter_order: int, mode: str = "analysis"
) -> np.ndarray:
    """Make the cosine modulation of a cosine-modulated filter bank.

    Parameters
    ----------
    n_band : int >= 1
        The number of subbands, :math:`K`.

    filter_order : int >= 2
        The order of the filters, :math:`M`.

    mode : ['analysis' or 'synthesis']
        Analysis or synthesis.

    Returns
    -------
    modulation : ndarray [shape=(K, M + 1)]
        The cosine modulation.

    """
    if mode == "analysis":
        sign = 1
    elif mode == "synthesis":
        sign = -1
    else:
        raise ValueError("analysis or synthesis is expected.")

    x = np.arange(filter_order + 1) - 0.5 * filter_order
    modulation = []
    for k in range(n_band):
        a = ((2 * k + 1) * np.pi / (2 * n_band)) * x
        b = (-1) ** k * (np.pi / 4) * sign
        modulation.append(np.cos(a + b))
    modulation = np.asarray(modulation)

    return modulation


class BasePseudoQuadratureMirrorFilterBank(BaseNonFunctionalModule):
    """Base class for PQMF and IPQMF."""

    def __init__(
        self,
        n_band: int,
        filter_order: int,
        mode: str,
        alpha: float,
        learnable: bool | str,
        device: torch.device | None,
        dtype: torch.dtype | None,
        **kwargs,
    ) -> None:
        super().__init__()

        if not (isinstance(learnable, bool) or learnable == "prototype_filter"):
            raise ValueError("learnable must be boolean or 'prototype_filter'.")

        self.n_band = n_band
        self.filter_order = filter_order

        # Make prototype filter and (fixed) cosine modulation.
        prototype_filter, is_converged = make_prototype_filter(
            n_band, filter_order, alpha=alpha, **kwargs
        )
        if not is_converged:
            warnings.warn("Failed to find PQMF coefficients.")
        modulation = make_cosine_modulation(n_band, filter_order, mode=mode)
        modulation = np.expand_dims(modulation, 1 if mode == "analysis" else 0)

        if learnable == "prototype_filter":
            # Only the first half is kept since the prototype filter is symmetric.
            # This keeps the filters linear phase even after learning.
            prototype_filter = prototype_filter[: filter_order // 2 + 1].copy()
            prototype_filter = to(prototype_filter, device=device, dtype=dtype)
            self.prototype_filter = nn.Parameter(prototype_filter)
            modulation = to(modulation, device=device, dtype=dtype)
            self.register_buffer("modulation", modulation, persistent=False)
        else:
            filters = np.flip(2 * prototype_filter * modulation, -1).copy()
            filters = to(filters, device=device, dtype=dtype)
            if learnable:
                self.filters = nn.Parameter(filters)
            else:
                self.register_buffer("filters", filters, persistent=False)

    def share_prototype_filter(
        self, other: "BasePseudoQuadratureMirrorFilterBank"
    ) -> None:
        """Share the learnable prototype filter with another filter bank.

        This method must be called before creating an optimizer.

        Parameters
        ----------
        other : PQMF or IPQMF
            The filter bank whose prototype filter is used in this module.

        Examples
        --------
        >>> import diffsptk
        >>> pqmf = diffsptk.PQMF(2, 10, learnable="prototype_filter")
        >>> ipqmf = diffsptk.IPQMF(2, 10, learnable="prototype_filter")
        >>> ipqmf.share_prototype_filter(pqmf)
        >>> ipqmf.prototype_filter is pqmf.prototype_filter
        True

        """
        if not isinstance(other, BasePseudoQuadratureMirrorFilterBank):
            raise TypeError("other must be PQMF or IPQMF.")
        if not (
            hasattr(self, "prototype_filter") and hasattr(other, "prototype_filter")
        ):
            raise ValueError("Both prototype filters must be learnable.")
        if self.n_band != other.n_band or self.filter_order != other.filter_order:
            raise ValueError("n_band and filter_order must be the same.")
        if (
            self.prototype_filter.device != other.prototype_filter.device
            or self.prototype_filter.dtype != other.prototype_filter.dtype
        ):
            raise ValueError("device and dtype must be the same.")
        self.prototype_filter = other.prototype_filter

    def _get_filters(self) -> torch.Tensor:
        """Get filter-bank coefficients.

        Returns
        -------
        out : Tensor [shape=(K, 1, M + 1) or (1, K, M + 1)]
            The flipped filter-bank coefficients for convolution.

        """
        if not hasattr(self, "prototype_filter"):
            return self.filters

        h = self.prototype_filter
        h = torch.cat([h, h[: self.filter_order + 1 - h.size(0)].flip(0)])
        filters = 2 * h * self.modulation
        return filters.flip(-1)


class PseudoQuadratureMirrorFilterBankAnalysis(BasePseudoQuadratureMirrorFilterBank):
    """See `this page <https://sp-nitech.github.io/sptk/latest/main/pqmf.html>`_
    for details.

    Parameters
    ----------
    n_band : int >= 1
        The number of subbands, :math:`K`.

    filter_order : int >= 2
        The order of the filters, :math:`M`.

    alpha : float > 0
        The stopband attenuation in dB.

    decimated : bool
        If True, the subband waveforms are decimated by :math:`K`. This is faster than
        decimating the output afterwards.

    learnable : bool or str
        Indicates whether the parameters are learnable. If True, all filter-bank
        coefficients are learnable. If "prototype_filter", only the prototype filter is
        learnable while the cosine modulation is kept fixed. In this case, the prototype
        filter is kept symmetric and can be shared with IPQMF by
        ``share_prototype_filter``.

    device : torch.device or None
        The device of this module.

    dtype : torch.dtype or None
        The data type of this module.

    **kwargs : additional keyword arguments
        The parameters to find optimal filter-bank coefficients.

    References
    ----------
    .. [1] T. Q. Nguyen, "Near-perfect-reconstruction pseudo-QMF banks," *IEEE
           Transactions on Signal Processing*, vol. 42, no. 1, pp. 65-76, 1994.

    .. [2] F. Cruz-Roldan et al., "An efficient and simple method for designing
           prototype filters for cosine-modulated filter banks," *IEEE Signal
           Processing Letters*, vol. 9, no. 1, pp. 29-31, 2002.

    """

    def __init__(
        self,
        n_band: int,
        filter_order: int,
        alpha: float = 100,
        decimated: bool = False,
        learnable: bool | str = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        **kwargs,
    ) -> None:
        super().__init__(
            n_band,
            filter_order,
            mode="analysis",
            alpha=alpha,
            learnable=learnable,
            device=device,
            dtype=dtype,
            **kwargs,
        )

        self.decimated = decimated

        # Make padding module.
        if filter_order % 2 == 0:
            delay_left = filter_order // 2
            delay_right = filter_order // 2
        else:
            delay_left = (filter_order + 1) // 2
            delay_right = (filter_order - 1) // 2
        self.pad = nn.Sequential(
            nn.ConstantPad1d((delay_left, 0), 0),
            nn.ReplicationPad1d((0, delay_right)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Decompose waveform into subband waveforms.

        Parameters
        ----------
        x : Tensor [shape=(B, 1, T) or (B, T) or (T,)]
            The input waveform.

        Returns
        -------
        out : Tensor [shape=(B, K, T) or (B, K, T/K)]
            The subband waveforms. The latter shape is for ``decimated=True``.

        Examples
        --------
        >>> import diffsptk
        >>> pqmf = diffsptk.PQMF(2, 10)
        >>> x = diffsptk.ramp(0, 1, 0.25)
        >>> y = pqmf(x)
        >>> y
        tensor([[[ 0.1605,  0.4266,  0.6927,  0.9199,  1.0302],
                 [-0.0775, -0.0493, -0.0211, -0.0318,  0.0743]]])

        """
        if x.dim() == 1:
            x = x.view(1, 1, -1)
        elif x.dim() == 2:
            x = x.unsqueeze(1)
        if x.dim() != 3:
            raise ValueError("Input must be 1D tensor.")

        stride = self.n_band if self.decimated else 1
        y = F.conv1d(self.pad(x), self._get_filters(), stride=stride)
        return y
