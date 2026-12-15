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

"""Tools for studying nuclear shell model Hamiltonians with quantum computers.

Provides an interface with quantum computing backends: qibo, qiskit, pennylane

These backends are not installed by default, they need to be added with
    pip install qubshell[qibo] or pip install qubshell[qiskit]"""

import qubshell.circuit.backends

from . import encodings, solvers
from .backends import *
from .encodings import hardware_efficient, identity, jordan_wigner
from .solvers import ADAPTVQE, VQE

allowed_encodings = ["jordan_wigner", "identity", "hardware_efficient"]
