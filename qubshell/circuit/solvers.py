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

"""Helper classes to define and run variational quantum algorithms

A simple VQE and a simple ADAPT-VQE routines are implemented here. By providing a backend and an
encoding, these can be used to run variational quantum algorithms to minimize the energy of a given Hamiltonian.
They are simple and not meant to compete with more sophisticated backend specific implementations, but they
showcase how full routines can be built from the package and also how these circuits can also be efficiently run
with the classical fermionic simulator.
"""
from __future__ import annotations

import warnings
from typing import Callable

import numpy as np
import scipy.optimize as opt

from qubshell.models import Hamiltonian
from qubshell.operators import FermionicOperator, QubitOperator

from .backends.abstract import CircuitBackend


def _random_params(n: int, seed=None) -> np.ndarray:
    """Random initial parameters, uniform in [-pi, pi).

    The range covers a period for standard rotation gates, but may fall short for
    more complex gates."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-np.pi, np.pi, size=n)


class Solver:
    def __init__(self, backend: CircuitBackend, encoding: Callable[[FermionicOperator], QubitOperator] | None = None ):
        """
        Parameters
        ----------
        backend : CircuitBackend
            Backend to use for the quantum computations. It can also correspond to the
            classical fermionic simulator (ClassicalCircuitBackend)
        encoding : callable or None
            Maps a FermionicOperator to a QubitOperator the backend can work with
            (e.g. ``jordan_wigner``). Ignored, with a warning, if the backend provides
            its own encoding through ``get_encoding`` (the case of the classical backend).
        """
        self.backend = backend
        self._circuit = None

        if hasattr(backend, 'get_encoding'):
            if encoding is not None:
                warnings.warn(
                    f"{type(backend).__name__} provides its own encoding; the given encoding is ignored. "
                    "Pass encoding=None to silence this warning.",
                    stacklevel=3,
                )
            encoding = backend.get_encoding()
        elif encoding is None:
            raise ValueError(f"{type(backend).__name__} requires an encoding (e.g. jordan_wigner).")
        self.encoding = encoding

        self._reset_results()

        self.observable = None
        self._observable_backend = None
        self.op_pool = None


    @property
    def circuit(self):
        return self._circuit

    @circuit.setter
    def circuit(self, circuit):
        if circuit is not None:
            self._circuit = circuit
            self.nqubits = self.backend.num_qubits(circuit)

    def load_nucleus(self, ham: Hamiltonian, load_hf=True, prune=True):
        self.ham = ham

        if ham.N_protons == 0:
            shift = ham.get_space().half_space
            self.nqubits = ham.get_space().half_space
        elif ham.N_neutrons == 0:
            shift = 0
            self.nqubits = ham.get_space().half_space
        else:
            shift = 0
            self.nqubits = 2*ham.get_space().half_space

        # Instantiate the quantum circuit and set the initial Hartree-Fock state vector
        self.circuit = self.backend.create_circuit(self.nqubits)

        # FIXME: Holding basis implies exponential cost
        if load_hf:
            hf_state = [int(q)-shift for q in self.ham._basis.mb()[0]]
            self.backend.set_initial_state(self.circuit, hf_state)

        self.observable = self.encoding(ham.get_fermionic(prune=prune))
        self._observable_backend = self.backend.convert_operator(self.observable, nqubits=self.nqubits)

        self.op_pool_ferm = ham.operator_pool()
        self.op_pool = [self.encoding(op) for op in self.op_pool_ferm]

        self._reset_results()

    def _reset_results(self):
        """Clear the results of the previous run."""
        self.final_circuit = None
        self.params = None
        self.energy_history = []
        self.cost_history = []
        self.iteration_count = 0

    def _check_ready(self):
        if self.circuit is None:
            raise RuntimeError("Circuit not initialized. Call load_nucleus() first.")

    def _optimize(self, circuit, x0, observable, optimizer, tol, optimize_options, callback, copy=None):
        """Minimize the expectation value of an observable over the circuit parameters.

        Appends every cost evaluation to ``cost_history`` (and counts it in
        ``iteration_count``) and the energy after each optimizer iteration to
        ``energy_history``.

        Parameters
        ----------
        circuit : object
            Backend circuit to evaluate.
        x0 : array_like
            Initial parameters.
        observable : object
            Observable in backend format.
        optimizer : str
            Method passed to ``scipy.optimize.minimize``.
        tol : float or None
            Tolerance passed to ``scipy.optimize.minimize``.
        optimize_options : dict or None
            Options passed to ``scipy.optimize.minimize``.
        callback : callable or None
            Called after each optimizer iteration with the object SciPy provides
            (see ``VQE.run``).
        copy : bool or None, optional
            If not None, passed as ``copy`` to ``backend.expectation`` in the cost
            function; otherwise the backend default is used.

        Returns
        -------
        scipy.optimize.OptimizeResult
        """
        expectation_kwargs = {} if copy is None else {"copy": copy}

        def cost_function(params):
            self.iteration_count += 1
            cost = self.backend.expectation(circuit, params, observable, **expectation_kwargs)
            self.cost_history.append(cost)
            return cost

        # SciPy passes an OptimizeResult, but it may break for older scipy versions.
        # Note it must be named `intermediate_result`
        def scipy_callback(intermediate_result):
            if isinstance(intermediate_result, opt.OptimizeResult):
                self.energy_history.append(intermediate_result.fun)
            else:
                self.energy_history.append(self.backend.expectation(circuit, intermediate_result, observable))
            if callback is not None:
                callback(intermediate_result)

        options = {}
        if optimize_options:
            options.update(optimize_options)

        return opt.minimize(cost_function, x0, method=optimizer, tol=tol, callback=scipy_callback, options=options)


class VQE(Solver):

    def run(self, observable=None, initial_params=None, tol=None, optimizer="L-BFGS-B", callback=None, optimize_options=None, seed=None, verbose=True):
        """VQE routine: minimizes the energy over the parameters of ``self.circuit``.

        Parameters
        ----------
        observable : QubitOperator, optional
            Observable to minimize. Defaults to the loaded Hamiltonian. A
            ``QubitOperator`` is converted to the backend format.
        initial_params : array_like, optional
            Initial parameters. If None, they are drawn uniformly from [-pi, pi)
            using ``seed``.
        tol : float, optional
            Tolerance passed to ``scipy.optimize.minimize``.
        optimizer : str, optional
            Method passed to ``scipy.optimize.minimize``.
        callback : callable, optional
            Called after each optimizer iteration with the object SciPy provides: an
            ``OptimizeResult``. It may only pass the parameter array in older Scipy versions.
        optimize_options : dict, optional
            Options passed to ``scipy.optimize.minimize``.
        seed : int or numpy.random.Generator, optional
            Seed for the random initial parameters.
        verbose : bool, optional
            If True, print the initial and final energies.

        Returns
        -------
        res : scipy.optimize.OptimizeResult
            Result of the minimization.
        energy : float
            Final energy.

        Notes
        -----
        The results of a previous run are overwritten.
        """
        log = print if verbose else (lambda *args, **kwargs: None)
        self._check_ready()
        self._reset_results()

        if self.backend.num_parameters(self.circuit) == 0:
            raise ValueError("Circuit has no parameters to optimize.")

        if observable is None:
            observable = self._observable_backend
        else:
            if isinstance(observable, QubitOperator):
                observable = self.backend.convert_operator(observable, nqubits=self.backend.num_qubits(self.circuit))

        if initial_params is None:
            initial_params = _random_params(self.backend.num_parameters(self.circuit), seed)

        circuit = self.circuit.copy()

        current_energy = self.backend.expectation(circuit, initial_params, observable)
        log(f"Initial energy: {current_energy:.6f}")

        res = self._optimize(circuit, initial_params, observable, optimizer, tol, optimize_options, callback, copy=False)

        current_energy = res.fun
        log(f"Optimized energy: {current_energy:.6f}")

        self.final_circuit = circuit
        self.params = res.x
        return res, current_energy


class ADAPTVQE(Solver):
    """Class to generate circuits from the nuclear operators.

    Attributes
    ----------
    layer_history : list of dict
        Filled by ``run``, one entry per added operator, with keys ``op_index`` (index
        in the pool), ``gradient``, ``energy`` (after optimization) and ``result``
        (``scipy.optimize.OptimizeResult``).
    converged : bool or None
        Set by ``run``: True if it stopped because the largest absolute gradient was
        below ``grad_tol``, False if it stopped after ``max_iter`` layers.
    """
    def __init__(self, backend: CircuitBackend, encoding: Callable[[FermionicOperator], QubitOperator] | None = None):
        super().__init__(backend, encoding)

        self.commutators = None
        self._commutators_backend = None

    def _reset_results(self):
        """Clear the results of the previous run."""
        super()._reset_results()
        self.layer_history = []
        self.converged = None

    @staticmethod
    def _commutators(observable, op_pool) -> list:
        """Commutators [H, A_i] = H A_i - A_i H, in the encoding's operator type."""
        return [observable@op - op@observable for op in op_pool]

    def load_nucleus(self, ham: Hamiltonian, load_hf: bool = True, prune: bool = True):
        super().load_nucleus(ham, load_hf, prune)

        self.commutators = self._commutators(self.observable, self.op_pool)
        self._commutators_backend = [self.backend.convert_operator(comm, nqubits=self.nqubits) for comm in self.commutators]

    def run(self, op_pool=None, observable=None, initial_params=None, max_iter=10, grad_tol=1e-4, optimizer="L-BFGS-B", callback=None, optimize_options=None, seed=None, verbose=True):
        """ADAPT-VQE routine.

        Evolves the circuit by choosing operators from the pool,
        minimizing the parameters, adding the next operator, and iterating.

        Parameters
        ----------
        op_pool : list, optional
            Operator pool in the encoding's output type (``QubitOperator`` for
            quantum-circuit backends; the backend's own type for the classical backend).
            Defaults to ``self.op_pool``. If given, the commutators are computed for
            this run only; the stored ones are not modified.
        observable : optional
            Observable in the encoding's output type, like ``self.observable``, which
            is the default. Same remark as ``op_pool`` for the commutators.
        initial_params : array_like, optional
            Initial parameters of the circuit. If None and the circuit already has
            parameters, they are drawn uniformly from [-pi, pi) using ``seed``.
        max_iter : int, optional
            Maximum number of operators to add.
        grad_tol : float, optional
            Stop when the largest absolute gradient is below this value.
        optimizer : str, optional
            Method passed to ``scipy.optimize.minimize`` at every layer.
        callback : callable, optional
            Called after each optimizer iteration, as in ``VQE.run``.
        optimize_options : dict, optional
            Options passed to ``scipy.optimize.minimize`` at every layer.
        seed : int or numpy.random.Generator, optional
            Seed for the random initial parameters.
        verbose : bool, optional
            If True, print the progress of each layer.

        Returns
        -------
        res : scipy.optimize.OptimizeResult
            Result of the last optimization. If no operator is added (``max_iter=0``,
            or the first gradient is already below ``grad_tol``), a result built from
            the initial parameters and energy.
        energy : float
            Final energy.

        Notes
        -----
        ``self.circuit`` is the initial circuit and is not modified: operators are added
        to a copy, stored in ``self.final_circuit``, with optimal parameters
        ``self.params``. The results of a previous run are overwritten.
        """
        log = print if verbose else (lambda *args, **kwargs: None)
        self._check_ready()
        self._reset_results()

        if initial_params is None:
            initial_params = _random_params(self.backend.num_parameters(self.circuit), seed)

        if observable is None and op_pool is None:
            commutators_backend = self._commutators_backend
        else:
            commutators_backend = [
                self.backend.convert_operator(comm, nqubits=self.nqubits)
                for comm in self._commutators(
                    self.observable if observable is None else observable,
                    self.op_pool if op_pool is None else op_pool,
                )
            ]

        if observable is None:
            observable = self._observable_backend
        else:
            observable = self.backend.convert_operator(observable, nqubits=self.nqubits)

        if op_pool is None:
            op_pool = self.op_pool
            op_pool_view = self.op_pool_ferm
        else:
            op_pool_view = op_pool

        circuit = self.circuit.copy()

        if self.backend.requires_copying:
            temp_circuit = circuit.copy()

        else:
            temp_circuit = circuit

        current_energy = self.backend.expectation(temp_circuit, initial_params, observable)
        log(f"Initial energy: {current_energy:.6f}")

        converged_params = list(initial_params) # no need to copy?

        # Returned as is if no operator gets added.
        res = opt.OptimizeResult(
            x=np.array(converged_params, dtype=float), fun=current_energy, nit=0, nfev=1,
            success=False, message="ADAPT-VQE: no operator added (max_iter=0).",
        )
        self.converged = False

        for step in range(max_iter):
            log(f"\n------------ LAYER {step} ------------ ")

            log("Finding maximal gradient: ")
            max_ind, max_gradient = self.find_op_circuit(temp_circuit, converged_params, commutators_backend)

            # ADAPT-VQE convergence criterion: max absolute gradient below tolerance
            if abs(max_gradient) < grad_tol:
                log(f"Converged at step {step+1}. Max gradient absolute value {abs(max_gradient)} < {grad_tol}")
                self.converged = True
                if step == 0:
                    res.success = True
                    res.message = "ADAPT-VQE converged before adding any operator: max |gradient| < grad_tol. "\
                                  "Note this can mean the operator pool cannot escape an initial local minimum, "\
                                  "or the initial state is already done"
                break

            op_to_add = op_pool[max_ind]
            log(f"  Chose operator:\n {op_pool_view[max_ind]}\n  with gradient: {max_gradient:.6f}")

            # Add the selected operator to the circuit
            self.backend.exp_pauli_str_staircase(circuit, op_to_add)


            if self.backend.requires_copying:
                temp_circuit = circuit.copy()

            else:
                temp_circuit = circuit

            # Minimize parameters
            # TODO: Add options for optimization
            # (optimize only new param? / start from random instead of previous converged? / etc)
            res = self._optimize(temp_circuit, converged_params+[0.], observable, optimizer, None, optimize_options, callback)

            converged_params = list(res.x)
            current_energy = res.fun
            log(f"Optimized energy: {current_energy:.6f}")

            self.layer_history.append(
                {"op_index": max_ind, "gradient": max_gradient, "energy": current_energy, "result": res}
            )

        self.final_circuit = circuit
        self.params = np.array(converged_params, dtype=float)
        return res, current_energy

    def find_op_circuit(self, circuit, params, commutators_backend=None):
        """Finds next operator to add to the circuit in the ADAPT-VQE routine.

        Measures the gradient of each pool operator as the expectation value of its
        commutator with the Hamiltonian, and returns ``(index, gradient)`` of the one with
        the largest absolute gradient (the first one in case of ties).

        ``commutators_backend`` are the commutators in backend format, one per pool
        operator; by default those computed in ``load_nucleus``."""
        if commutators_backend is None:
            if self._commutators_backend is None:
                raise RuntimeError("Commutators not initialized. Call load_nucleus() first.")
            commutators_backend = self._commutators_backend

        grads = [self.backend.expectation(circuit, params, comm) for comm in commutators_backend]
        max_ind = int(np.argmax(np.abs(grads)))

        return max_ind, grads[max_ind]

