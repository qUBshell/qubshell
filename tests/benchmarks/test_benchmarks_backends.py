# Copyright 2026 qUBshell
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

import pytest
pytest.importorskip("qibo")

import numpy as np

from qubshell import sd_Hamiltonian
from qubshell.circuit import QiboCircuitBackend, allowed_backends, ClassicalCircuitBackend
from qubshell.circuit.encodings import jordan_wigner
from qubshell.operators import FermionicOperator

# Common hamiltonian to reuse

O18_HAMILTONIAN = sd_Hamiltonian(2,0,0)



###########################
#### CONVERT OPERATORS ####
###########################

def convert_operator(bk, op):
    return bk.convert_operator(op)

@pytest.mark.parametrize("backend", allowed_backends)
@pytest.mark.benchmark(
    group="Convert Operators",
    min_rounds=2,
)
def test_benchmark_convertO18(benchmark, backend):
    if backend.__name__ == "ClassicalCircuitBackend":
        bk = backend(O18_HAMILTONIAN.get_basis())
        encoding = bk.get_encoding()
    else:
        bk = backend()
        encoding = jordan_wigner
    converted_op = benchmark(convert_operator, bk, encoding(O18_HAMILTONIAN.get_fermionic()))

#########################
##### ENERGY TESTS ######
#########################

# NOTICE OUR OPERATORS ARE SWAPPED WITH RESPECT TO REFERENCE / THIS IS DUE TO CONVENTION FOR OPERATORS!!!
# (EQUIVALENT TO OPPOSITE SIGN FOR ANGLES)
Tab_cd = lambda a, b, c, d: 1* (FermionicOperator(f"{a}^ {b}^ {d} {c}") -  FermionicOperator(f"{d}^ {c}^ {a} {b}"))
T05_23 = Tab_cd(0,5,2,3)
T05_910 = Tab_cd(0,5,9,10)
T05_14 = Tab_cd(0,5,1,4)
T05_67 = Tab_cd(0,5,6,7)
T05_811 = Tab_cd(0,5,8,11)
OPERATORS = list(reversed([T05_23, T05_910, T05_14, T05_67, T05_811]))
ANGLES = np.array([-1.573e-01, -4.372e-01,  6.046e-01,  2.144e-01, -7.854e-01])


def measure_energy(bk, circ, ham):
    return bk.expectation(circ, ANGLES, ham)

@pytest.mark.benchmark(group="Measuring Expectation")
@pytest.mark.parametrize("backend", allowed_backends)
def test_benchmark_expectationO18(benchmark, backend):
    O18_EXP = -11.931788303270174
    # BENCHMARK FROM PAPER arxiv:2302.03641
    
    if backend.__name__ == "ClassicalCircuitBackend":
        bk = backend(O18_HAMILTONIAN.get_basis())
        encoding = bk.get_encoding()
    else:
        bk = backend()
        encoding = jordan_wigner
    
    # circuit
    circ = bk.create_circuit(12)

    bk.set_initial_state(circ,[0,5])
    for excitation in OPERATORS:
        bk.exp_pauli_str_staircase(circ, encoding(excitation))

    encoded_ham = encoding(O18_HAMILTONIAN.get_fermionic())
    res_energy = benchmark(measure_energy, bk, circ, encoded_ham)

    assert res_energy == pytest.approx(O18_EXP)
