"""
creates a full single-ion Hamiltonian
"""

# add HOME_DIR/src to sys.path, and define HOME_DIR
import sys
from pathlib import Path
SRC_DIR = Path(__file__).resolve().parent
while SRC_DIR.name != "src":
	SRC_DIR = SRC_DIR.parent
	if SRC_DIR == SRC_DIR.parent:
		raise RuntimeError("Could not find 'src' in path hierarchy.")
sys.path.insert(0, str(SRC_DIR))
HOME_DIR = str(SRC_DIR.parent)

import numpy as np
import qutip as qt

from quantum.crystal_field_hamiltonian import get_H_cf
from quantum.zeeman_hamiltonian import get_H_zeeman
from quantum.hyperfine_hamiltonian import get_H_hyper
from quantum.ising_projection import get_ising_basis, project_operator, pauli_decomposition

def get_single_ion_hamiltonian(
	mat_param,
	b_ext=None,
	ising_flag=False,
	nuclear_flag=False,
	n_states_ising=2
):
	"""
	creates a full single-ion hamiltonian from a MaterialsParameters class instance

	args:
		mat_param: MaterialsParameters class instance
		b_ext: optional external magnetic field vector in [T] to include Zeeman interaction
		ising_flag: optional flag to project down to the low-energy subspace
		nuclear_flag: optional flag to include the hyperfine interaction
		n_states_ising: number of states to project down to
	returns:
		H_tot: full single-ion hamiltonian
	"""

	j_ops, i_ops, ising_coeff = None, None, None

	# define electronic angular momentum operators
	j_ops = {}
	for ax in ["x", "y", "z"]:
		j_ops[ax] = qt.jmat(mat_param.get_j_electronic(), ax)

	# get single ion crystal field hamiltonian
	H_cf = get_H_cf(
		cf_coeff=mat_param.get_cf_coeff(),
		j_electronic=mat_param.get_j_electronic()
	)
	H_tot = H_cf

	# optionally add a zeeman field to the Hamiltonian
	if not b_ext is None:
		H_zeeman = get_H_zeeman(
			b_ext=b_ext, 
			g_factor=mat_param.get_g_factor(),
			j_electronic=mat_param.get_j_electronic()
		)
		H_tot = H_tot + H_zeeman

	# optionally project down to low-energy subspace
	if ising_flag:

		# diagonalize H and get low-energy states
		_, full_electronic_eigenstates = H_tot.eigenstates()
		basis = full_electronic_eigenstates[:n_states_ising]

		# project operators down to subspace
		H_tot = project_operator(H_tot, basis)
		for ax in ["x", "y", "z"]:
			j_ops[ax] = project_operator(j_ops[ax], basis)

		# calculate Ising coefficients C_uv
		ising_coeff = {}
		for u in ["x", "y", "z"]:
			coeff = pauli_decomposition(j_ops[u])
			for v in coeff.keys():
				ising_coeff[f"{u}{v}"] = coeff[v]

	# optionally include hyperfine interaction
	i_ops = None
	if nuclear_flag:

		# define hyperfine Hamiltonian
		H_hyper = get_H_hyper(
			a_hyper=mat_param.get_a_hyper(),
			i_nuclear=mat_param.get_i_nuclear(),
			j_ops=j_ops
		)

		# define identity matrices for electronic and nuclear parts of Hilbert space separately
		qeye_electronic = qt.qeye(n_states_ising)
		qeye_nuclear = qt.qeye(int((2 * mat_param.get_i_nuclear()) + 1))

		# tensor current operators with identity matrix
		H_tot = qt.tensor([H_tot, qeye_nuclear])
		for ax in ["x", "y", "z"]:
			j_ops[ax] = qt.tensor([j_ops[ax], qeye_nuclear])

		# add hyperfine interaciton to total Hamiltonian
		H_tot = H_tot + H_hyper

		# define angular momentum operators
		i_ops = {}
		for ax in ["x", "y", "z"]:

			i_ops[ax] = qt.tensor([qeye_electronic, qt.jmat(mat_param.get_i_nuclear(), ax)])

	# return Hamiltonian with corresponding angular momentum operators
	return H_tot, j_ops, i_ops, ising_coeff








