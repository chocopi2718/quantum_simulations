"""
takes the doubly-degenerate ground state, and rotates the basis following Chakraborty 2004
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

def get_low_energy_subspace(

):
	"""
	gets the low-energy subspace from an existing hamiltonian
	"""

	pass

def get_ising_basis(
	basis,
	op_phase=None,
	op_moment=None
):
	"""
	gets the Ising basis following Charkrabory PRB 2004 given two degenerate ground-states

	args:
		basis: list of ground states
		op_phase: operator to make matrix elements real
		op_moment: optional operator to force moment to lie along
	returns:
		basis_rotated: new Ising basis
	"""

	# optionally force moment to lie along a given operator axis
	if not op_moment is None:
		basis = rotate_basis_moment(basis=basis, op=op_moment)

	# add phase to |1> to make <0|op|1> matrix element real
	if not op_phase is None:
		basis = rotate_basis_phase(basis=basis, op=op_phase)

	return basis

def project_operator(
	op,
	basis
):
	"""
	projects an operator onto a given subspace

	args:
		op: operator (qutip object)
		basis: list of basis states (qutip objects)
	returns:
		op_proj: projected operator
	"""

	# create projection matrix
	P = qt.Qobj(np.column_stack([state.full() for state in basis]))

	# project operator onto subspace
	return qt.Qobj((P.dag() * op * P).full())

def pauli_decomposition(
	op
):
	"""
	decomposes a 2x2 hermitian operator into pauli matrices
	O = sum_i c_i sigma_i

	args:
		op: operator to decompose
	returns:
		coeff_dict: dictionary from axis ("0", "x", "y", "z") to coefficient in pauli matrix
	"""

	# create pauli basis
	pauli_basis = {
		"0": qt.qeye(2),
		"x": qt.sigmax(),
		"y": qt.sigmay(),
		"z": qt.sigmaz()
	}

	# project operator onto pauli basis
	coeff_dict = {}
	for key in pauli_basis.keys():
		coeff_dict[key] = qt.expect(pauli_basis[key], op) / 2.

	return coeff_dict

def rotate_basis_moment(
	basis,
	op
):
	"""
	rotates a basis so that the moment points along the direction of op

	args:
		op: operator (qutip object)
		basis: list of basis states (qutip objects)
	returns:
		basis_rotated: new basis states
	"""

	# projection operator
	P = qt.Qobj(np.column_stack([state.full() for state in basis]))

	# project operator onto degenerate subspace
	op_proj = project_operator(op, basis)

	# diagonalize op in the degenerate subspace
	evals, U = np.linalg.eigh(op_proj.full())

	# rotate the degenerate basis
	new_basis = P * qt.Qobj(U)

	# get the new eigenstates
	psi_plus = qt.Qobj(new_basis.full()[:, 1])
	psi_minus = qt.Qobj(new_basis.full()[:, 0])

	return [psi_minus, psi_plus]

def rotate_basis_phase(
	basis,
	op
):
	"""
	adds a phase to |1> so the matrix elements <0|op|1> are real

	args:
		op: operator (qutip object)
		basis: list of basis states (qutip objects)
	returns:
		basis_rotated: new basis states
	"""

	# calculate the phase of the matrix element <0|op|1>
	mat_elem = op.matrix_element(basis[0], basis[1])
	phi = np.arctan2(abs(np.imag(mat_elem)), np.real(mat_elem))

	# subtract phase from |1>
	basis_rotated = [basis[0], np.exp(1.j*phi)*basis[1]]

	return basis_rotated








