# qUBshell
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25330738.svg)](https://doi.org/10.5281/zenodo.25330738)
[![Tests](https://github.com/qUBshell/qubshell/actions/workflows/tests.yml/badge.svg)](https://github.com/qUBshell/qubshell/actions/workflows/tests.yml)

qUBshell is a Python+C library for easily performing
nuclear shell model calculations and bridging them with quantum computing algorithms.

The `q` stands for Quantum, `UB` for [Universitat de Barcelona](https://ub.edu) and `shell` for nuclear shell model.

The main attractives it provides are
- Python interface for nuclear shell model hamiltonians and states
- Flexibility to pass objects to Scipy or Quantum Computing workflows
- Templates for quantum circuits and algorithms in [qibo](https://qibo.science/), [qiskit](https://www.ibm.com/quantum/qiskit) and [pennylane](https://pennylane.ai/)
- An efficient classical simulator for quantum circuits exploiting proton neutron factoring

## Documentation

For more details on `qUBshell`, use cases, and example notebooks;
see the [documentation](https://qUBshell.github.io/qubshell/). The example notebooks are found in the `examples/` directory.


## Installation

It is recommended to use a virtual/conda environment. It can be installed from
the PyPi repository with

    pip install qubshell

To install specific quantum computing backends, ensuring compatibility, install
them as optional dependencies

    pip install qubshell[qiskit, qibo]

Currently available backends are [qibo](https://qibo.science/), [qiskit](https://www.ibm.com/quantum/qiskit) and [pennylane](https://pennylane.ai/)


## Support

But if you have any issues, doubts or want to contribute, it is best if you refer 
to the 
- Email: qubshell@icc.ub.edu
- Issue Tracker: https://github.com/qUBshell/qubshell/issues
- Source Code: https://github.com/qUBshell/qubshell

Find more details and guidelines in the documentation.

## Authors
This code originates from combining previous codes of the Nuclear Physics Group at the Universitat de Barcelona. The primary developers and their contacts are:
- Kerman Gallego Lizarribar: kgallego@fqa.ub.edu
- Joan Ainaud Fondevila: joan.ainaud@fqa.ub.edu
- Arnau-Rios-Huguet: arnau.rios@fqa.ub.edu

## How to cite

If you use qUBshell for your research, please cite the following reference [arXiv:26XX.xxxxx](https://about:blank).

## License

qUBshell is **free** and **open source**, released under the Apache license, Version 2.0.
