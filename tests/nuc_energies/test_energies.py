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

import numpy as np
from scipy.sparse.linalg import eigsh

import qubshell as qs


def test_usdb():
    H = qs.USDB_Hamiltonian(2,2,0)
    assert np.isclose(H.get_eigvals(3)[0],-40.4723308, atol=1e-4)

def test_KB3G():
    H = qs.KB3G_Hamiltonian(2,2,0)
    assert np.isclose(H.get_eigvals(3)[0],-13.66719, atol=1e-4)

def test_jun45():
    H = qs.JUN45_Hamiltonian(2,2,0)
    assert np.isclose(H.get_eigvals(3)[0],-50.425847, atol=1e-4)

def test_cki():
    H = qs.p_Hamiltonian(2,0,0)
    print(H.get_eigvals(3)[0])
    assert np.isclose(H.get_eigvals(3)[0],-3.04879, atol=1e-4)

def test_cki2():
    H = qs.CKI_Hamiltonian(2,0,0)
    print(H.get_eigvals(3)[0])
    # CKI uses slight different coefficients
    assert np.isclose(H.get_eigvals(3)[0],-3.0431, atol=1e-4)

def test_USDB_ANTOINE():
    
    space_sd = qs.Space([0,1,0],[2,0,2],[2.5,0.5,1.5])
    basis_Ne20 = qs.Basis(space_sd, 2, 2, 0)
    H = qs.Operator.from_coupled_file(space_sd,'qubshell/data/usdb')
    H_sim = qs.Simulator(basis_Ne20)
    w,v = eigsh(H_sim.to_csr(H), k = 3, which='SA', return_eigenvectors=True)

    assert np.isclose(np.sort(w)[0],-40.4723308, atol=1e-4)

    J2 = qs.utils.J2(space_sd, basis_Ne20)
    T2 = qs.utils.T2(space_sd, basis_Ne20)

    assert np.isclose(J2.on_state(v[:,0]), 0, atol=1e-4)

    assert np.isclose(J2.on_state(v[:,1]), 2, atol=1e-4)

    assert np.isclose(T2.on_state(v[:,0]), 0, atol=1e-4)


def test_USDB_reordering():
    
    space_sd = qs.Space([0,1,0],[2,0,2],[2.5,0.5,1.5])
    space_sd.set_mapping([7,5,1,4,2,3,6,0,8,11,9,10,12,17,13,16,14,15,18,19,20,23,21,22])

    basis_Ne20 = qs.Basis(space_sd, 2, 2, 0)
    H = qs.Operator.from_coupled_file(space_sd,'qubshell/data/usdb')
    H_sim = qs.Simulator(basis_Ne20)
    w = eigsh(H_sim.to_csr(H), k = 3, which='SA', return_eigenvectors=False)

    assert np.isclose(np.sort(w)[0],-40.4723308, atol=1e-4)

    space_sd = qs.Space([0,1,0],[2,0,2],[2.5,0.5,1.5])
    space_sd.set_mapping([7,5,1,4,2,3,6,0,8,11,9,10,12,17,13,16,14,15,18,19,20,23,21,22])

    basis_Ne20 = qs.Basis(space_sd, 2, 2, 0)
    H = qs.Operator.from_coupled_file(space_sd,'qubshell/data/usdb.int')
    H_sim = qs.Simulator(basis_Ne20)
    w = eigsh(H_sim.to_csr(H), k = 3, which='SA', return_eigenvectors=False)

    assert np.isclose(np.sort(w)[0],-40.4723308, atol=1e-4)

def test_USDB_np():

    space_sd = qs.Space([0,0,1],[2,2,0],[1.5,2.5,0.5])

    basis_Ne20 = qs.Basis(space_sd, 2,2,0)

    H = qs.Operator._from_coupled_file_bigstick_np(space_sd, 'qubshell/data/usdb_np.int')
    
    H_sim = qs.Simulator(basis_Ne20)

    w = eigsh(H_sim.to_csr(H), k = 3, which='SA', return_eigenvectors=False)

    assert np.isclose(np.sort(w)[0],-40.4723308, atol=1e-4)

def test_USDB_from_coupled():

    space_sd = qs.Space([0,1,0],[2,0,2],[2.5,0.5,1.5])

    basis_Ne20 = qs.Basis(space_sd, 2,2,0)
    ind_list = []
    val_list = []

    with open('qubshell/data/usdb.int', 'r') as file:
        line = file.readline()
        while line.split()[0][0]=='!':
            line = file.readline()
        line = line.split()
        
        sp = [ float(line[1]),float(line[2]), float(line[3])]
        scaling = [float(line[4]), float(line[5]), float(line[6])]
        n_lines = int(line[0])
        if n_lines < 0 :
            n_lines *=-1
        for i in range(n_lines):
            line = file.readline()
            line = line.split()
            ind_list.append([int(line[0]),int(line[1]),int(line[2]),int(line[3]),int(line[4]),int(line[5])])
            val_list.append(float(line[6]))

    H = qs.Operator.from_sp(space_sd, sp)
    H += qs.Operator.from_coupled(space_sd, ind_list, val_list, scaling)
    
    H_sim = qs.Simulator(basis_Ne20)

    w = eigsh(H_sim.to_csr(H), k = 3, which='SA', return_eigenvectors=False)

    assert np.isclose(np.sort(w)[0],-40.4723308, atol=1e-4)