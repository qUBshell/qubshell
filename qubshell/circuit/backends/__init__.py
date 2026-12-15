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

"""Backends for quantum circuit implementations.

An abstract :py:class:`CircuitBackend` class implements the generic frontend,
while concrete backends provide the specific implementations for different quantum computing frameworks."""

import importlib

from .abstract import CircuitBackend
from .classical_backend import ClassicalCircuitBackend

allowed_backends = [ClassicalCircuitBackend]
if importlib.util.find_spec("qibo") is not None:
    HAS_QIBO = True
    from .qibo_backend import QiboCircuitBackend
    allowed_backends.append(QiboCircuitBackend)

if importlib.util.find_spec("qiskit") is not None:
    HAS_QISKIT = True
    from .qiskit_backend import QiskitCircuitBackend
    allowed_backends.append(QiskitCircuitBackend)

if importlib.util.find_spec("pennylane") is not None:
    HAS_PENNYLANE = True
    from .pn_backend import PennyLaneCircuitBackend
    allowed_backends.append(PennyLaneCircuitBackend)