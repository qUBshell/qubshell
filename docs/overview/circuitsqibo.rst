Qibo
------

Qibo is one of the allowed backends for building and running Quantum Circuits.
Here, we give an explaination of how the interfacing with `qubshell` works.
As with other backends, you may manage the circuits yourself if familiar with qibo,
or you may directly use the :py:class:`QiboCircuitBackend` for some operations.

.. important::

    There is an implementation difference between the circuit that the backend
    uses by default and the basic Qibo :py:class:`Circuit`. Qibo does not offer logical
    parameter handling by default. This means that one logical parameter which is meant to be shared in
    different gates and with possibly different factors, correspond to distinct physical parameters in Qibo.

    If you create and modify circuits manually, it is also then your responsibility to map
    these parameters. You may use our :py:class:`MappedCircuit` wrapper to facilitate this process.


The Wrapper
^^^^^^^^^^^^

To perform a logical mapping between parameters and gates, a mapping must be provided.
The form of a mapping must be a list that maps each logical parameter index
to the corresponding tuple indicating physical parameter and function.
For instance, in a Givens rotation, a logical parameter :math:`\theta` appears twice, 
as :math:`\theta/2` and :math:`-\theta/2`.

Currently, we only allow factors (-1/2, 1/2, etc.), not generic functions.