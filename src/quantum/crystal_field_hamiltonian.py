"""
generates crystal field Hamiltonian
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

import qutip as qt

def get_H_cf(
	cf_coeff,
	j_electronic,
	i_nuclear=None
):
	"""
	generates a crystal field Hamiltonian (Qutip object) from a materials parameter class instance

	args:
		cf_coeff: dictionary of crystal field coefficients in [K]
		j_electronic: electronic spin moment (integer or half-integer)
		i_nuclear: nuclear spin moment (integer or half-integer)
	returns:
		H_cf: single-ion crystal field Hamiltonian in [K]
	"""

	# define angular momentum operators
	jz = qt.jmat(j_electronic, "z")
	j2 = qt.jmat(j_electronic, "x")**2 + qt.jmat(j_electronic, "y")**2 + qt.jmat(j_electronic, "z")**2
	jp = qt.jmat(j_electronic, "+")
	jm = qt.jmat(j_electronic, "-")

	# define Steven's operators
	stevens_operators = {
		"2_0": (3 * jz**2) - (j2),
		"4_0": (3 * j2**2) - (6 * j2) * (1 + 5 * jz**2) + (5 * jz**2) * (5 + 7 * jz**2),
		"4_4c": (0.5) * (jp**4 + jm**4),
		"4_4s": (-0.5j) * (jp**4 - jm**4),
		"6_0": (-5 * j2**3) + (5 * j2**2) * (21 * jz**2 + 8) - (15 * j2) * (21 * jz**4 + 35 * jz**2 + 4) + (21 * jz**2) * (11 * jz**4 + 35 * jz**2 + 14),
		"6_4c": (.25) * ((jp**4 + jm**4) * (11 * jz**2 - j2 - 38) + (11 * jz**2 - j2 - 38) * (jp**4 + jm**4)),
		"6_4s": (-.25j) * ((jp**4 - jm**4) * (11 * jz**2 - j2 - 38) + (11 * jz**2 - j2 - 38) * (jp**4 - jm**4))
	}

	# sum up stevens operators
	H_cf = 0
	for key in cf_coeff.keys():
		H_cf = H_cf + (cf_coeff[f'{key}'] * stevens_operators[f'{key}'])

	# optionally include nuclear spin
	if (not i_nuclear is None):
		H_cf = qt.tensor(H_cf, qt.qeye(int((2 * i_nuclear) + 1)))

	return H_cf


