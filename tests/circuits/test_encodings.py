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
from qubshell.operators import FermionicOperator, QubitOperator
from qubshell.circuit.encodings import jordan_wigner

def test_jordan_wigner_annihilation():
    # a_0 -> 0.5 * (X_0 + i Y_0)
    term = ((0, 0),)
    ferm_op = FermionicOperator(term, 1.0)
    qubit_op = jordan_wigner(ferm_op)
    
    assert len(qubit_op.terms) == 2
    assert qubit_op.terms[((0, 'X'),)] == pytest.approx(0.5)
    assert qubit_op.terms[((0, 'Y'),)] == pytest.approx(0.5j)

def test_jordan_wigner_creation():
    # a^dagger_1 -> Z_0 * 0.5 * (X_1 - i Y_1)
    term = ((1, 1),)
    ferm_op = FermionicOperator(term, 1.0)
    qubit_op = jordan_wigner(ferm_op)
    
    assert len(qubit_op.terms) == 2
    assert qubit_op.terms[((0, 'Z'), (1, 'X'))] == pytest.approx(0.5)
    assert qubit_op.terms[((0, 'Z'), (1, 'Y'))] == pytest.approx(-0.5j)

def test_jordan_wigner_number_operator():
    # a^dagger_0 a_0 -> 0.5 * (I - Z_0)
    term = ((0, 1), (0, 0))
    ferm_op = FermionicOperator(term, 1.0)
    qubit_op = jordan_wigner(ferm_op)
    
    # 0.5 * I - 0.5 * Z_0
    assert len(qubit_op.terms) == 2
    assert qubit_op.terms[()] == pytest.approx(0.5)
    assert qubit_op.terms[((0, 'Z'),)] == pytest.approx(-0.5)
