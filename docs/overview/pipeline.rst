Pipeline
=========

.. _pipeline:


The following figure illustrates the pipeline for nuclear shell model calculations. 
In this section, we will provide an overview of the relevant code to perform each of the steps.

.. We will start with a total overview, and then, a description for each step.



.. figure:: ../qubshell_pipeline_picture.png
   :alt: qUBshell Pipeline
   :width: 1200px
   :align: center

   Diagram showcasing the `qUBshell` pipeline. Standard packages only allow taking
   an input nuclear shell model description and obtaining relevant eigenvalues/expectation
   values. `qUBshell` provides a flexible python interface for the full process
   and allows diverging at any of the intermediate steps, with a focus on providing
   a connection with quantum computing methods and packages.


Just as is common in other fields as quantum chemistry, our focus is on fermionic
systems described by a second quantization Hamiltonian

.. math::

   \hat{H}_{\text{NSM}} = 
   \sum_{\alpha}\varepsilon_\alpha \had_\alpha\ha_\alpha + 
   \frac14 \sum_{\alpha \beta \gamma \delta} \bV_{\alpha\beta\gamma\delta} \had_\alpha \had_\beta \ha_\delta \ha_\gamma

Here the greek indices such as :math:`\alpha` run over the single-particle states,
each described by a set of quantum numbers :math:`n, l, j, m, t_z`, :math:`t_z`
indicating proton or neutron. The basis of our space can then be built out of slater
determinants, one for each possible occupation of the different single-particle states.
The final goal is then to obtain the ground and excited energies of the system, and more
interestingly to obtain other properties from the corresponding eigenstates.
Given such a Hamiltonian, and using many available programs for second quantization
computations, one could do everything, including quantum computations.

However, such nuclear descriptions have symmetries and factoring strategies
that can be heavily exploited, and at the same time
they are seldom given directly in this second quantized form (they are given in a coupled basis).

To work with these systems, then, one needs to be able to read and uncouple
interaction files, and ideally exploit the efficient computation strategies
that can be applied. Standard shell model codes do both things, but usually go
directly to the results. ``qubshell`` also provides both things, but allows
interfacing with Python and diverging at any step to perform
whatever the user wants, including quantum computations.


Onto the M-scheme
------------------
The first step of the pipeline is obtaining a description for our system
and expressing it in second quantization, in uncoupled (M-scheme) form.

This requires defining the single-particle space and the interaction operators.
This is respectively done with 
the :py:class:`~qubshell.Space` and :py:class:`~qubshell.Operator` classes.
See :ref:`Interactions <interactions-docs>` for more details.

The space indicates the shells (n, l, j) available, for instance sd shell which
is composed of the :math:`0d_{5/2}`, :math:`1s_{1/2}`, and :math:`0d_{3/2}` orbitals, can be defined as.

.. code-block:: python

   from qubshell import Space
   sd_space = Space( [0  , 1  , 0  ],  # n
                     [2  , 0  , 2  ],  # l
                     [2.5, 0.5, 1.5])  # j


Most interactions are provided as phenomenological or EFT hamiltonians, and these are
usually provided as reduced operators, exploiting rotational invariance.
This has two complications, the first is the format itself in which they are provided
and the second is decoupling these operators to work in the M-scheme.

This is easy to deal with using ``qubshell``.

Decoupling standard formats 
^^^^^^^^^^^^^^^^^^^^^^^^^^^^
We can read input files in formats BIGSTICK (NUSHELLX), with extension `.int`, and ANTOINE, 
with no extension. To do this, we can simply construct the operator using 
:py:func:`~qubshell.Operator.from_coupled_file`, and they are automatically
decoupled. For example

.. code-block:: python

   from qubshell import Operator
   op_sd = Operator.from_coupled_file("usdb.int")


Direct creation of operators
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
We can also create operators manually, such as using :py:func:`~qubshell.Operator.from_file` or
:py:func:`~qubshell.Operator.from_uncoupled`. Or even obtain
the single particle operators, given
the single particle energies, using :py:func:`~qubshell.Operator.from_sp`

Finally, all of this can be streamlined using a :py:class:`~qubshell.models.Hamiltonian`,
which is built from the space and the operator, with pre-made templates such as
the :py:class:`~qubshell.models.sd_Hamiltonian` 

At this point, having the Hamiltonian and space, one can diverge into
many workflows and/or expand things into efficient matrix representations
for performing classical computations.

Quantum Computing
------------------
An example built in workflow enabled by the flexibility of the program is that we can
export the hamiltonian and system to study it using quantum computers. The simplest
way is by directly mapping fermions to qubits, and simulating 
second quantization operators using quantum gates. 
See more details in :ref:`Circuits <circuits>`.

As an intermediate step, we can work with operators in an OpenFermion-like format,
managed by the :py:class:`~qubshell.operators.FermionicOperator` and 
:py:class:`~qubshell.operators.QubitOperator` classes. We can create
operators manually or convert get a hamiltonian using
:py:class:`qubshell.models.Hamiltonian.get_fermionic()`.

To convert an operator into a qubit operator, we can use an **encoding** such as
:py:func:`qubshell.circuit.encodings.jordan_wigner`.

Backends and Templates
^^^^^^^^^^^^^^^^^^^^^^^
We can use quantum computers through many quantum computing libraries, here
Qibo, Qiskit and PennyLane. We provide templates for creating common circuits and
a common interface for using these libraries via
a :py:class:`~qubshell.circuit.backends.abstract.CircuitBackend`.

For instance, we can create a circuit and a double givens rotation in Qiskit as

.. code-block:: python

   qiskitBK = qs.circuit.QiskitBackend()
   circ = qiskitBK.create_circuit(6)
   qiskitBK.givens_double(circ, [0,1,2,4])

Solvers
^^^^^^^^
We also provide more complete workflows via a solver :py:class:`~qubshell.circuit.solvers.Solver`.
We implement, for instance, an ADAPT-VQE routine :py:class:`~qubshell.circuit.solvers.ADAPTVQE`.

We can pass a Hamiltonian and find its ground state with the simple lines:

.. code-block:: python
   
   adaptvqe = ADAPTVQE(backend=QiskitCircuitBackend(), encoding=jordan_wigner)
   adaptvqe.load_nucleus(H_20Ne)
   adaptvqe.run()

In fact, there is also a :py:class:`~qubshell.circuit.backends.classical_backend.ClassicalCircuitBackend`
for simulating quantum circuits, which exploits efficient classical calculations
of the nuclear shell model to simulate the circuit. This connects with the next section.


Matrix multiplication
----------------------
To perform classical simulations, we can restrict computations to the optimized
many body space restricted to some number of neutrons, protons and total Jz (M).
This is implicit when building a Hamiltonian, as we need to construct a
:py:class:`~qubshell.Basis`.

.. code-block:: python

   basis_20Ne = qs.Basis(space, N, Z, 2xJz)

Then we can define a :py:class:`~qubshell.Simulator` which provides matrix-vector functions,
including exponentiation. A :py:class:`~qubshell.models.Hamiltonian` already
serves as a simulator, or it can be built manually from
an operator and a basis as :code:`simH = qs.Simulator(basis)`.

These can be exported as a `SciPy <https://scipy.org/>`__ 
`LinearOperator <https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.LinearOperator.html>`__
to operate with simple pythonic expressions. In code, this is done as

.. code-block:: python

   simulator_20Ne = Simulator(basis_20Ne)
   lin_H = simulator_20Ne.to_lin_op(H_20Ne)
   # We can apply it to initial state
   state_0 = basis_20Ne.set_state([0,3, 12, 15])
   # we can now use simple matvec operations
   new_state = lin_H @ state_0

