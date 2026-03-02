"""
generates hyperfine hamiltonian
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

def get_H_hyper(
	a_hyper,
	i_nuclear,
	j_electronic=None,
	j_ops=None,
):
	"""
	generates a crystal field Hamiltonian (Qutip object) from a materials parameter class instance
	note, you either need to explicitly pass the angular momentum operators
	or pass the magnitude of the moment

	args:
		a_hyper: hyperfine coupling in [K]
		i_nuclear: nuclear spin moment (integer or half-integer)
		j_electronic: electronic spin moment (integer or half-integer)
		j_ops: electronic angular momentum operators

	returns:
		H_hyperfine: hyperfine interaction Hamiltonian in [K]
	"""

	# either use explicitly passed j operators (if you need projected versions)
	# or just pass the spin moment magnitude to calculate them here
	if j_ops is None:
		assert(not j_electronic is None)

		# generate j operators
		j_ops = {}
		for ax in ["x", "y", "z"]:
			j_ops[ax] = qt.jmat(j_electronic, ax)

	# define nuclear spin operators
	i_ops = {}
	for ax in ["x", "y", "z"]:
		i_ops[ax] = qt.jmat(i_nuclear, ax)

	# vec(J) dot vec(I)
	ret = 0
	for ax in ["x", "y", "z"]:
		ret = ret + qt.tensor([j_ops[ax], i_ops[ax]])

	# multiply in prefactor
	return a_hyper * ret



	