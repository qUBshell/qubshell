.. _interactions-docs:

Interactions
=============

To use operators such as the effective hamiltonian that describes a shell, it is possible to read them
from a file. These can be given either in the **coupled** or **uncoupled** basis, as the program implicitly
converts to the **uncoupled** basis. 

.. note::
    In the usual conventions of the literature, the two body term :math:`V_{abcd}` corresponds to the
    fermionic term :math:`\hat{a}^\dagger_a \hat{a}^\dagger_b \hat{a}_d \hat{a}_c`.
    However, in the program, the coefficient corresponding to terms ``(a,b,c,d)``
    is that which accompanies :math:`\hat{a}^\dagger_a \hat{a}^\dagger_b \hat{a}_c \hat{a}_d`, and
    so it is minus the literature value.

.. warning::
    Some example files are provided, but it is the responsibility of the user to check
    the format and content of new files before using them. In particular, one needs to be careful the indexing of the
    single particle space is consistent with the used :py:class:`qubshell.Space`.


Coupled
--------
The function to implement them is :py:func:`qubshell.Operator.from_coupled_file`. 
The accepted formats are BIGSTICK (NUSHELLX), with extension `.int`, and ANTOINE, 
with no extension. For example,
`usdb.int` and `usdb` are already provided. 

It is assumed that the **coupled matrix elements** are normalized. This means that a :math:`\sqrt{2}` factor appears in some
matrix elements to obtain the correct uncoupled version.

**RESTRICTIONS:** Currently, coupled interactions are limited to cases where the shell of neutrons and protons is the same and
with isospin symmetry for interactions and single particle energies.


Uncoupled
----------
The function to implement them is :py:func:`qubshell.Operator.from_file`.
The format for uncoupled matrix elements is a file full of lines of the form: ::

    V1 a1 b1 c1 d1
    V2 a2 b2 c2 d2
    ...

Indicating the non zero coefficients and the corresponding single particle states (4 for two body matrix elements and 2 for one body matrix elements)
