.. qubshell documentation master file, created by
   sphinx-quickstart on Tue Mar 10 19:38:40 2026.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

qUBshell documentation
========================

This is the documentation for ``qUBshell``, a Python+C library for easily performing
nuclear shell model calculations and bridging them with quantum computing algorithms.
It can be of interest both to nuclear physicists and quantum practitioners.

.. figure:: qubshell_pipeline_picture.png
   :alt: qUBshell Pipeline
   :width: 1200px
   :align: center

   Diagram showcasing the `qUBshell` pipeline. Standard packages only allow taking
   an input nuclear shell model description and obtaining relevant eigenvalues/expectation
   values. `qUBshell` provides a flexible python interface for the full process
   and allows diverging at any of the intermediate steps, with a focus on providing
   a connection with quantum computing methods and packages.


For an overview of the package, following the previous diagram, see 
:ref:`Overview <overview-docs>`; for examples and use cases see 
:ref:`Examples <examples-docs>`; and for the full API see :ref:`API <api-docs>`.
Next, you will find simple installation instructions and a quick-start example.


Installation
-------------

To install ``qubshell`` you can use your preferred package manager, but we recommend
using a virtual environment to avoid versioning conflicts. For instance, with pip you would run:

.. code-block:: bash

    pip install qubshell

To install a specific quantum computing backend, you may pass it as an optional argument

.. code-block:: bash

    pip install qubshell[qiskit, qibo]


this is recommended to ensure compatibility. The currently available options are
`qiskit <https://www.ibm.com/quantum/qiskit>`__, `qibo <https://qibo.science/>`__, and
`pennylane <https://pennylane.ai/>`__.


Quick Start
------------
Here we provide a quick sketch of the use and workflow of ``qubshell``,
so you can get started. For a more detailed example, see the :doc:`introduction notebook <examples/intro>`.

We will find the ground state of :math:`^{18}`\ O
using a quantum computer and following ADAPT-VQE, as you can find in detail
in `this article <https://www.nature.com/articles/s41598-023-39263-7>`__ [1]_.


We can do all of that in the following lines. First we obtain our :py:class:`~qubshell.models.Hamiltonian` for
:math:`^{18}`\ O, corresponding to the *sd* shell


.. code-block:: python

   from qubshell import sd_Hamiltonian
   O18 = sd_Hamiltonian(N_protons=0, N_neutrons=2, total_twoM=0)


We can obtain the :py:class:`~qubshell.Space` and check we are indeed in the *sd* shell

.. code-block:: python

   sd_space = O18.get_space()
   sd_space.print_space()

.. raw:: html

   <details>
   <summary><a><b>See output</b></a></summary>

.. code-block:: text

  0d₃/₂          11    10     9     8                    23    22    21    20         
                ----- ----- ----- -----                 ----- ----- ----- -----       

  1s₁/₂                 7     6                                19    18               
                      ----- -----                             ----- -----             

  0d₅/₂     5     4     3     2     1     0        17    16    15    14    13    12   
          ----- ----- ----- ----- ----- -----     ----- ----- ----- ----- ----- ----- 

           -5    -3    -1     1     3     5        -5    -3    -1     1     3     5   


.. raw:: html

   </details>

Then we can use a Jordan-Wigner encoding to prepare states and measure the hamiltonian
in a quantum computer using Qiskit, using ADAPT-VQE to find the ground state.

.. code-block:: python

   from qubshell.circuit import jordan_wigner, QiskitCircuitBackend, ADAPTVQE

   solver = ADAPTVQE(backend=QiskitCircuitBackend(), encoding=jordan_wigner) # use Aer by default
   
   solver.load_nucleus(O18)
   
   res, energy = solver.run() 
   # Converges to energy = -11.932 MeV

In fact, such calculations can be performed much more efficiently via efficient
classical fermionic simulation, as provided by the package. And this can be
automated for circuit simulation by just swapping the backend to
:py:class:`~qubshell.circuit.backends.classical_backend.ClassicalCircuitBackend`.


.. code-block:: python

   from qubshell.circuit import ClassicalCircuitBackend

   backend = ClassicalCircuitBackend(O18.get_basis())

   # REPEAT OTHER CALCULATIONS BUT MUCH MORE EFFICIENTLY

This allows simulating these quantum computing strategies thousands of times faster
as long as all operations are defined via the backend interface and respecting 
particle conservation and rotational symmetry.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   overview/overview_index
   examples/examples_index
   api
   contributing


.. [1] Pérez-Obiol, A., Romero, A.M., Menéndez, J. et al. Nuclear shell-model simulation in digital quantum computers. Sci Rep 13, 12291 (2023). https://doi-org.10.1038/s41598-023-39263-7
