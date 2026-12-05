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

import pytest

import diffsptk
import tests.utils as U


@pytest.mark.parametrize("module", [False, True])
def test_compatibility(device, dtype, module, M=9, B=2):
    par2lpc = U.choice(
        module,
        diffsptk.ParcorCoefficientsToLinearPredictiveCoefficients,
        diffsptk.functional.par2lpc,
        {"lpc_order": M},
    )

    U.check_compatibility(
        device,
        dtype,
        par2lpc,
        [],
        f"nrand -l {B * (M + 1)}",
        f"par2lpc -m {M}",
        [],
        dx=M + 1,
        dy=M + 1,
    )

    U.check_differentiability(device, dtype, par2lpc, [B, M + 1])


@pytest.mark.parametrize("gamma", [0.5, -0.5])
def test_inverse(device, dtype, gamma, L=32, M=9, B=2):
    par2lpc = diffsptk.ParcorCoefficientsToLinearPredictiveCoefficients(M, gamma)

    tmp1 = "par2lpc.tmp1"
    tmp2 = "par2lpc.tmp2"
    U.check_compatibility(
        device,
        dtype,
        par2lpc,
        [
            f"nrand -l {B * L} | lpc -l {L} -m {M} > {tmp1}",
            f"lpc2par -m {M} -g {gamma} {tmp1} > {tmp2}",
        ],
        f"cat {tmp2}",
        f"cat {tmp1}",
        [f"rm {tmp1} {tmp2}"],
        dx=M + 1,
        dy=M + 1,
    )
