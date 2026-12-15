Usage
=======

This section shows a simple example of how the workflow goes when running the program. 
We can start by doing the necessary imports 

.. code-block:: python

    from qubshell import Space, Basis, Hamiltonian

We can use :py:func:`~qubshell.Space` to generate our problem space, for instance an sd shell:

.. code-block:: python

    sd = Space([0  ,1  ,0  ],
               [2  ,0  ,2  ],
               [2.5,0.5,1.5])

Then we can get the basis with occupations

.. code-block:: python

    basis = Basis(sd, N_protons = 6, N_neutrons = 6, total_twoM = 0)


Read our Hamiltonian data, combining couple and uncoupled elements

.. code-block:: python

    H_1b = Operator.from_file('hamiltonian_1b.txt')
    H_2b = Operator.from_uncoupled('hamiltonian_2b.txt', [scaling ...]

    H = H_1b + H_2b


And finally we can convert it into a scipy linear operator and use it as any standard numpy matrix to compute the energies

.. code-block:: python

    H_mat = H.linear_op()
    eigvals = eigsh(H_mat, k=5, ...)
