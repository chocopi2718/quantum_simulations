"""
generates dipolar hamiltonian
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

# Bohr Magneton in (K / T)
mu_B = 0.6717

# Vacuum permeability in (T^2 Ang^3 / K)
mu_0 = (4. * np.pi) * 1.3806

def get_dipolar_matrix(r):
	"""
	calculates the dipolar matrix L^uv(r)

	args:
		r: displacement vector in [Ang]
	returns:
		l_dipole: dipolar matrix in [Ang^-3]
	"""

	# Initialize return matrix
	l_dipole = np.zeros((3, 3))

	# Calculate norm of displacement vector
	r_norm = np.linalg.norm(r)

	for i in range(3):
		for j in range(3):

			l_dipole[i, j] = -3. * r[i] * r[j]

			if i == j:
				l_dipole[i, j] = l_dipole[i, j] + r_norm**2

	return l_dipole / r_norm**5

def get_H_dipolar(
	r,
	g_factor,
	j_electronic=None,
	j_ops=None,
	i_nuclear=None
):
	"""
	calculates the dipolar Hamiltonian

	args:
		r: displacement vector in [Ang]
		g_factor: Lande g-factor
		j_electronic: electronic spin moment (integer or half-integer)
		j_ops: electronic angular momentum operators
		i_nuclear: optional nuclear spin moment (integer or half-integer)
	returns:
		H_dipolar: dipolar hamiltonian in [K]
	"""

	if j_ops is None:
		assert(not j_electronic is None)
		j_ops = {}
		for ax in ["x", "y", "z"]:
			j_ops[ax] = qt.jmat(j_electronic, ax)

	l_dip = get_dipolar_matrix(r)

	ret = 0
	for ind_src, ax_src in enumerate(["x", "y", "z"]):
		for ind_dest, ax_dest in enumerate(["x", "y", "z"]):

			j_src = j_ops[ax_src]
			j_dest = j_ops[ax_dest]

			if (not i_nuclear is None):
				j_src = qt.tensor(j_src, qt.qeye(int((2 * i_nuclear) + 1)))
				j_dest = qt.tensor(j_dest, qt.qeye(int((2 * i_nuclear) + 1)))

			ret = ret + l_dip[ind_src, ind_dest] * qt.tensor(j_src, j_dest)

	prefactor = (mu_0 / (4. * np.pi)) * (mu_B**2) * (g_factor**2)
	return prefactor * ret




