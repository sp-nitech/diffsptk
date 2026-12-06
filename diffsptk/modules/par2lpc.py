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

import torch

from ..utils.private import check_size, filter_values, pack_zeroth, unpack_zeroth
from .base import BaseFunctionalModule, Precomputed
from .lpc2par import LinearPredictiveCoefficientsToParcorCoefficients


class ParcorCoefficientsToLinearPredictiveCoefficients(BaseFunctionalModule):
    """See `this page <https://sp-nitech.github.io/sptk/latest/main/par2lpc.html>`_
    for details.

    Parameters
    ----------
    lpc_order : int >= 0
        The order of the LPC, :math:`M`.

    gamma : float in [-1, 1]
        The gamma parameter, :math:`\\gamma`.

    c : int >= 1 or None
        The number of filter stages.

    """

    _takes_input_size = True

    def __init__(self, lpc_order: int, gamma: float = 1, c: int | None = None) -> None:
        super().__init__()

        self.in_dim = lpc_order + 1

        self._register_precomputed(self._precompute(**filter_values(locals())))

    def forward(self, k: torch.Tensor) -> torch.Tensor:
        """Convert PARCOR to LPC.

        Parameters
        ----------
        k : Tensor [shape=(..., M+1)]
            The PARCOR coefficients.

        Returns
        -------
        out : Tensor [shape=(..., M+1)]
            The LPC coefficients.

        Examples
        --------
        >>> import diffsptk
        >>> lpc = diffsptk.LPC(5, 2)
        >>> lpc2par = diffsptk.LinearPredictiveCoefficientsToParcorCoefficients(2)
        >>> par2lpc = diffsptk.ParcorCoefficientsToLinearPredictiveCoefficients(2)
        >>> x = diffsptk.ramp(1, 5) * 0.1
        >>> a = lpc(x)
        >>> a
        tensor([ 0.5054, -0.8140,  0.1193])
        >>> a2 = par2lpc(lpc2par(a))
        >>> a2
        tensor([ 0.5054, -0.8140,  0.1193])

        """
        check_size(k.size(-1), self.in_dim, "dimension of PARCOR")
        return self._call_forward(k)

    @staticmethod
    def _func(k: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        _p = ParcorCoefficientsToLinearPredictiveCoefficients._precompute(
            k.size(-1) - 1, *args, **kwargs
        )
        return ParcorCoefficientsToLinearPredictiveCoefficients._apply_precomputed(
            _p, k=k
        )

    @staticmethod
    def _check(*args, **kwargs) -> None:
        raise NotImplementedError

    @staticmethod
    def _precompute(*args, **kwargs) -> Precomputed:
        return LinearPredictiveCoefficientsToParcorCoefficients._precompute(
            *args, **kwargs
        )

    @staticmethod
    def _forward(k: torch.Tensor, *, gamma: float) -> torch.Tensor:
        K, k1 = unpack_zeroth(k)
        a1 = k1 / gamma
        for m in range(1, k1.size(-1)):
            km = k1[..., m : m + 1]
            am = a1[..., :m]
            a1[..., :m] = am + km * am.flip(-1)
        a = pack_zeroth(K, a1)
        return a
