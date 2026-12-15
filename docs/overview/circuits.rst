.. _circuits:

Quantum Circuits
==================

`qubshell` allows to easily implement quantum algorithms
for solving the nuclear shell model. It does so by providing structures and facilities
for translating the problem and algorithms into a quantum circuit framework.

The overview of how this works is separated in the following components:

* A :py:class:`~qubshell.Operator` and a :py:class:`~qubshell.Basis` define our system.
  This can be found grouped as a :py:class:`qubshell.models.Hamiltonian`. This is deferred to its own documentation.
* An encoding :py:mod:`qubshell.circuit.encodings` allows mapping the fermionic description to a qubit description.
* A :py:class:`~qubshell.circuit.backends.abstract.CircuitBackend` defines an interface to implement basic operations with a Quantum Circuit library.
* A :py:class:`~qubshell.circuit.solvers.Solver` takes all of the previous components and implements the complex quantum algorithms such as ADAPT-VQE.



Currently we implement encodings such as **Jordan-Wigner**, **parity** and **hardware-efficient**, 
and provide multiple backends for representing quantum circuits: **Qibo**, **Qiskit** and **PennyLane**. 
Furthermore, we include an
efficient classical backend :py:class:`~qubshell.circuit.backends.classical_backend.ClassicalCircuitBackend`.

Encodings
----------
The encodings map our problem from the fermionic representation to the qubit representation
**A limitation of our code is that we only deal with one-body and two body Fermionic operators**.
This is a specialized code for nuclear-shell model type calculations, and this limitation allows
to factor neutron and proton spaces.

Jordan-Wigner
^^^^^^^^^^^^^^
The Jordan-Wigner map is defined as follows:

.. math::
    
    \hat{a_i}^\dagger = \prod_{j<i} Z_j \frac{1}{2}(X_i + iY_i)

    \hat{a_i} = \prod_{j<i} Z_j \frac{1}{2}(X_i - iY_i)


Circuits
^^^^^^^^^

Circuits can be run using Qibo or Qiskit, but an important thing is
the logical to physical mapping of parameters. For instance, a gate of the form
:math:`R(\theta) = \exp(-i \theta (P_1+P_2))` may be trotterized into steps such as
:math:`R(\theta) \approx \exp(-i \theta P_1) \exp(-i \theta P_2 )`.
The two gates should have the same logical parameter, but implementation wise, some
backends such as Qibo identify different parameters for each. This is why 
the circuits built using the ``Backend`` may enrich them with custom
parameter mappings to take  this into account.

Parameters are dealt with functionally, a circuit is not expected in general to hold
the parameter values, these are passed when calling `expectation` or `state`.
If there are no parameters, an empty list should still be passed.

