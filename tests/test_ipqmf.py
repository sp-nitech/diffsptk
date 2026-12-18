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


@pytest.mark.parametrize("M", [10, 11])
@pytest.mark.parametrize("a", [10, 50, 100])
@pytest.mark.parametrize("decimated", [False, True])
def test_compatibility(device, dtype, M, a, decimated, tau=0.01, eps=0.01, K=4, T=20):
    ipqmf = diffsptk.IPQMF(
        K,
        M,
        alpha=a,
        decimated=decimated,
        step_size=tau,
        eps=eps,
        device=device,
        dtype=dtype,
    )

    opt = f"interpolate -l {K} -p {K} | sopr -m {K} |" if decimated else ""

    U.check_compatibility(
        device,
        dtype,
        ipqmf,
        [],
        f"nrand -l {K * T}",
        f"transpose -r {K} -c {T} | {opt} ipqmf -k {K} -m {M} -a {a} -s {tau} -d {eps}",
        [],
        dx=T,
    )

    U.check_differentiability(device, dtype, ipqmf, [K, T], opt={"keepdim": False})


@pytest.mark.parametrize("learnable", [True, "prototype_filter"])
def test_learnable(learnable, K=4, M=10, T=20):
    ipqmf = diffsptk.IPQMF(K, M, learnable=learnable)
    U.check_learnable(ipqmf, (K, T))
