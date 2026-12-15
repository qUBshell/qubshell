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

import pathlib
import qubshell as pyn

DATA_DIR = pathlib.Path(pyn.__file__).parent / "data"

def test_usdb_antoine_equal_bigstick():
    space = pyn.Space([0, 1, 0], [2, 0, 2], [2.5, 0.5, 1.5])
    op1 = pyn.Operator.from_coupled_file(space, str(DATA_DIR / "usdb.int"))
    op2 = pyn.Operator.from_coupled_file(space, str(DATA_DIR / "usdb"))


    assert op1.ops == op2.ops

def test_usdb_equal_antonio():
    space = pyn.Space([0, 1, 0], [2, 0, 2], [2.5, 0.5, 1.5])
    opH_bs = pyn.Operator.from_coupled_file(space, str(DATA_DIR / "usdb.int"))

    opTBME_an = pyn.Operator.from_file(str(DATA_DIR / "h2b_sd.txt"))
    opSPE_an = pyn.Operator.from_file(str(DATA_DIR / "h1b_sd.txt"))

    opH_an = opTBME_an + opSPE_an


    assert set(opH_bs.ops) == set(opH_an.ops)