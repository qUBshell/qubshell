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

from qubshell.circuit import ADAPTVQE, allowed_backends
from qubshell.circuit.encodings import jordan_wigner
from qubshell.models import p_Hamiltonian
from qubshell.operators import FermionicOperator


@pytest.mark.parametrize("backend", allowed_backends)
def test_sample_he6_0312_circuit(backend):
    init_energy = 1.5679299999999998
    final_energy = 2.445659969543269
    
    he6 = p_Hamiltonian(N_protons=2,N_neutrons=0, total_twoM=0)
    
    if backend.__name__ == "ClassicalCircuitBackend":
        backend = backend(he6.get_basis())
        encoding = backend.get_encoding()
    else:
        backend = backend()
        encoding = jordan_wigner
    
    ham = encoding(he6.get_fermionic(prune=True))

    circ = backend.create_circuit(6)
    backend.set_initial_state(circ, [0,3])

    # CHECKING INITIAL ENERGIES ARE CLOSE
    assert backend.expectation(circ, [], ham, copy=True) == pytest.approx(init_energy)
    
    generator = encoding(FermionicOperator("0^ 3^ 1 2") - FermionicOperator("1^ 2^ 0 3"))

    # Same gate with a fixed angle, which must give the same energy without parameters
    fixed_circ = backend.create_circuit(6)
    backend.set_initial_state(fixed_circ, [0,3])
    backend.exp_pauli_str_staircase(fixed_circ, generator, theta=0.5)

    backend.exp_pauli_str_staircase(circ, generator)

    # CHECKING FINAL ENERGIES ARE CLOSE
    assert backend.expectation(circ, [0.5], ham) == pytest.approx(final_energy)
    assert backend.expectation(fixed_circ, [], ham) == pytest.approx(final_energy)


@pytest.mark.parametrize("backend", allowed_backends)
def test_sample_he6_adaptvqe(backend):
    HE6_GS = -3.0487950454525032
    
    he6 = p_Hamiltonian(N_protons=2,N_neutrons=0, total_twoM=0)
    
    if backend.__name__ == "ClassicalCircuitBackend":
        backend = backend(he6.get_basis())
        encoding = backend.get_encoding()
    else:
        backend = backend()
        encoding = jordan_wigner
    
    solver = ADAPTVQE(backend=backend, encoding=encoding)

    solver.load_nucleus(he6)

    _, final_energy = solver.run()

    # CHECKING FINAL ENERGIES ARE CLOSE
    assert HE6_GS == pytest.approx(final_energy)






    