"""
generates zeeman hamiltonian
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

def get_H_zeeman(
	b_ext, 
	g_factor,
	j_electronic=None,
	j_ops=None,
	i_nuclear=None
):
	"""
	generates a zeeman Hamiltonian in [K]
	note, you either need to explicitly pass the angular momentum operators
	or pass the magnitude of the moment

	args:
		b_ext: external magnetic field vector in [T]
		g_factor: Lande g-factor
		j_electronic: electronic spin moment (integer or half-integer)
		j_ops: electronic angular momentum operators
		i_nuclear: optional nuclear spin moment (integer or half-integer)
	returns:
		H_zeeman: zeeman Hamiltonian in [K]
	"""

	# either use explicitly passed j operators (if you need projected versions)
	# or just pass the spin moment magnitude to calculate them here
	if j_ops is None:
		assert(not j_electronic is None)

		# generate j operators
		j_ops = {}
		for ax in ["x", "y", "z"]:
			j_ops[ax] = qt.jmat(j_electronic, ax)

	# vec(H) dot vec(J)
	ret = 0
	for i, ax in enumerate(["x", "y", "z"]):
		ret = ret + (b_ext[i] * j_ops[ax])

	# multiply in prefactors
	H_zeeman = -1. * mu_B * g_factor * ret

	# optionally include nuclear spin
	if (not i_nuclear is None):
		H_zeeman = qt.tensor(H_zeeman, qt.qeye(int((2 * i_nuclear) + 1)))

	return H_zeeman




	