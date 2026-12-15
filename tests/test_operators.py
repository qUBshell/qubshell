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
import numpy as np
from qubshell.operators import BaseOperator, FermionicOperator, QubitOperator

def test_base_operator_addition():
    op1 = BaseOperator(((1, 1),), 2.0)
    op2 = BaseOperator(((1, 1),), 3.0)
    op3 = op1 + op2
    assert op3.terms[((1, 1),)] == pytest.approx(5.0)
    
def test_base_operator_scalar_multiplication():
    op = BaseOperator(((0, 'X'),), 2.0)
    op2 = op * 3.0
    assert op2.terms[((0, 'X'),)] == pytest.approx(6.0)
    op3 = 4.0 * op
    assert op3.terms[((0, 'X'),)] == pytest.approx(8.0)

def test_base_operator_compression():
    op = BaseOperator(((1, 0),), 1e-13)
    op.compress()
    assert len(op.terms) == 0

def test_qubit_operator_multiplication():
    # X_0 * Y_0 = i Z_0
    op1 = QubitOperator(((0, 'X'),), 1.0)
    op2 = QubitOperator(((0, 'Y'),), 1.0)
    
    op3 = op1 * op2
    
    expected_term = ((0, 'Z'),)
    assert expected_term in op3.terms
    assert op3.terms[expected_term] == pytest.approx(1.0j)

def test_qubit_operator_commutation():
    # X_0 Y_1 * Z_0 X_1
    op1 = QubitOperator(((0, 'X'), (1, 'Y')), 1.0)
    op2 = QubitOperator(((0, 'Z'), (1, 'X')), 1.0)
    
    op3 = op1 * op2
    
    # X_0 * Z_0 = -i Y_0
    # Y_1 * X_1 = -i Z_1
    # (-i) * (-i) = -1.0
    # Expected: -1.0 * Y_0 Z_1
    expected_term = ((0, 'Y'), (1, 'Z'))
    assert expected_term in op3.terms
    assert op3.terms[expected_term] == pytest.approx(-1.0)

def test_fermionic_operator_multiplication():
    op1 = FermionicOperator(((0, 1),), 1.0)  # a^\dagger_0
    op2 = FermionicOperator(((1, 0),), 1.0)  # a_1
    
    op3 = op1 * op2
    
    expected_term = ((0, 1), (1, 0))
    assert expected_term in op3.terms
    assert op3.terms[expected_term] == pytest.approx(1.0)

def test_fermionic_operator_string():
    op = FermionicOperator("0^ 1^ 3 4 ", 1.0)  # a_0^\dagger a_1^\dagger a_3 a_4

    expected_term = ((0, 1), (1, 1), (3, 0), (4, 0))
    assert expected_term in op.terms
