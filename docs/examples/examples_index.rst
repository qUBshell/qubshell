.. _examples-docs:

Examples
=========

To help users get familiar with the package, we provide many examples
in increasing level of difficulty. Some are more elementary,
showcasing the basic operations one can perform with the package,
while others are full workflows, in some cases reproducing previous articles.

All examples are themselves provided as python notebooks, which can be found in the
`"./examples"` directory at `GitHub <https://github.com/NucQuantum/qubshell/tree/main/examples>`__. 
You can also download them from here by clicking the first symbol in the top right.
As a **first step**, we recommend starting with :doc:`this introductory notebook <intro>`
Other notebooks are indexed and presented next.


Simple examples
----------------

.. Obtaining Hamiltonians
.. ^^^^^^^^^^^^^^^^^^^^^^^
.. To work with the nuclear shell model we require 

.. State Manipulation
.. ^^^^^^^^^^^^^^^^^^^^
.. In progress

See :doc:`this introduction notebook <intro>` for a full overview. 

To Quantum Circuits
^^^^^^^^^^^^^^^^^^^^
There is a :doc:`notebook for interfacing with Quantum Circuits <circuits>`



Complex examples
-----------------

Ni58
^^^^^
There is a :doc:`notebook for finding ground and excited states of Nickel 58 <58Ni>`
using hardware-efficient givens rotations.


Hard Core Boson
^^^^^^^^^^^^^^^^
There is a :doc:`notebook for finding the ground state of a Hard Core Boson <quasiparticle>`
encoding.



Tree of notebooks
------------------

.. Hidden or not toctree so Sphinx builds the notebooks without rendering the list


.. toctree::
    :caption: Basic

    intro
    circuits

.. toctree::
    :caption: Elaborated

    58Ni
    quasiparticle
    quantum_quasi
    quantum_krylov
