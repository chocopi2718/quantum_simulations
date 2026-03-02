"""
calculates the expectation value of an operator using the thermal average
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

def thermal_average(
	op,
	energies,
	states,
	temp
):
	"""
	calculates the expectation value of an operator using the thermal average

	args:
		op: qutip operator to calculate the expectation value of
		energies: eigenenergies in [K]
		states: eigenstates
		temp: temperature in [K]
	returns:
		expect: expectation value 
	"""

	# shift energies
	energies = energies - energies[0]

	# calculate the boltzmann weights and partition function
	weights = np.exp(-1. * energies / temp)
	z = np.sum(weights)

	# calculate the unweighted expectation values of the operator
	unweighted_expect_vals = qt.expect(op, states)

	# weight the expectation values
	weighted_expect_vals = weights * unweighted_expect_vals

	return np.sum(weighted_expect_vals) / z





