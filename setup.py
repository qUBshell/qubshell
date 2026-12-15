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

from setuptools import setup, Extension, find_packages
from Cython.Build import cythonize
import numpy
import os
import sys
import subprocess

include_dirs = ["qubshell/linalg", numpy.get_include()]
library_dirs = []

def _find_libomp():
    """Find libomp include and lib dirs on macOS."""
    candidates = [
        "/opt/homebrew/opt/libomp",   # Homebrew on Apple Silicon
        "/usr/local/opt/libomp",      # Homebrew on Intel
        "/opt/local",                 # MacPorts
        os.environ.get("LIBOMP_PREFIX", ""),
    ]
    for prefix in candidates:
        if prefix and os.path.isfile(os.path.join(prefix, "include", "omp.h")):
            return os.path.join(prefix, "include"), os.path.join(prefix, "lib")

    raise RuntimeError(
        "\n\nCould not find libomp, which is required to build on macOS.\n"
        "Install it with:  brew install libomp\n"
    )

def get_compile_args():
    if sys.platform == "win32":
        return ["/O2", "/openmp"]
    elif sys.platform == "darwin":
        include_dir, _ = _find_libomp()
        return [
            "-O3", 
            "-Xpreprocessor", 
            "-fopenmp", 
            f"-I{include_dir}"
        ]
    else:  # Linux / POSIX
        return ["-O3", "-fopenmp"]

def get_link_args():
    if sys.platform == "win32":
        return []
    elif sys.platform == "darwin":
        _, lib_dir = _find_libomp()
        return [
            "-lomp", 
            f"-L{lib_dir}", 
            f"-Wl,-rpath,{lib_dir}"
        ]
    else:  # Linux / POSIX
        return ["-fopenmp"]

# Define the extension module
extensions = [
    Extension(
        name="qubshell.linalg.core",
        sources=[
            "qubshell/linalg/core.pyx", 
            "qubshell/linalg/_core.c",
            "qubshell/linalg/_uncouple.c"
        ],
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        extra_compile_args=get_compile_args(),
        extra_link_args=get_link_args(),
    )
]

setup(
    use_scm_version=True,
    ext_modules=cythonize(
        extensions,
        compiler_directives={'language_level': "3"}
    ),
    packages=find_packages(),
)