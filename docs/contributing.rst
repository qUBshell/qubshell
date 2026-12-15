Contributing
=============
This code originates from combining previous codes of the
Nuclear Physics Group at the Universitat de Barcelona.


The primary developers and their contacts are:

- Kerman Gallego Lizarribar: kgallego@fqa.ub.edu
- Joan Ainaud Fondevila: joan.ainaud@fqa.ub.edu

.. - Arnau Rios Huguet: arnau.rios@fqa.ub.edu

The management of the code is done through 
|github|, and you can report issues or improvements there.

.. |github| replace:: `GitHub <https://github.com/qUBshell/qubshell>`__

- Issue Tracker: https://github.com/qUBshell/qubshell/issues
- Source Code: https://github.com/qUBshell/qubshell


Pull Requests
--------------
To directly contribute with changes, follow the GitHub pull request process:

1. Fork the repository

2. Create a new branch from the main branch

3. Implement your changes on your new branch

4. Push your changes

5. You should now see the Pull Request option in the |github| repo
   (or your own fork).

Your changes will be reviewed, so you should provide a description
of the changes and the issue or improvement they address. Ideally, this should
address a previously opened Issue.


Testing
--------
When we commit changes, we perform tests to ensure the code remains consistent.
The current standard is to perform **Tests** via `pytest <https://pytest.org/>`__. 
If you contribute with new code, please consider also adding corresponding tests
in the ``tests/`` directory.

We also perform benchmarks using `pytest-benchmark <https://pytest-benchmark.readthedocs.io/en/latest/>`__.

You can perform these tests locally on your changes by running ``pytest`` in
the root directory of the code. You can install the testing dependencies using 

.. code-block:: bash

    pip install qubshell[test]

To automate the process, you may also use the provided Makefile to run
tests via running ``make test`` in the root directory of the code.

Documenting
------------

Documentation is generated with `sphinx <https://www.sphinx-doc.org/>`__,
and you should document your methods/classes following `numpy docs style <https://numpydoc.readthedocs.io/en/latest/format.html>`__,
with an Attributes section too for classes if applicable.
Together with manual documentation, such as this one, they are stored in the 
``docs/`` directory. The syntax for writing the documentation is
reStructuredDocs, similar in spirit to Markdown, and a simple guide can be found 
`here <https://www.sphinx-doc.org/en/master/usage/restructuredtext/basics.html>`__.

The documentation requirements can be installed with 

.. code-block:: bash

    pip install qubshell[docs]

or better, for local editing, running in the code source directory

.. code-block:: bash

    make dev

To generate the documentation, one can then just run

.. code-block:: bash

    make docs

The results will be stored in ``docs/_build/html/``, and you can browse
the local documentation opening ``docs/_build/html/index.html``.
