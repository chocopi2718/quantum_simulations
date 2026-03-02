"""
wrapper to diagonalize a single-ion Hamiltonian
INCLUDING projecting down to the 2-dimensional Ising subspace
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

import os
import numpy as np

from simulations.single_ion_diagonalization import single_ion_diagonalization
from materials_parameters.lierf4_parameters import LiErF4Parameters
from materials_parameters.lihof4_parameters import LiHoF4Parameters

READ_DIR = os.path.join(HOME_DIR, "data", "single_ion_diagonalization")
WRITE_DIR = os.path.join(HOME_DIR, "data", "single_ion_diagonalization")
PLOT_DIR = os.path.join(HOME_DIR, "plots", "single_ion_diagonalization")

def custom_simulations(
	read_dir=READ_DIR,
	write_dir=WRITE_DIR,
	plot_dir=PLOT_DIR,
	**user_opt
):
	"""
	do custom simulations
	"""

	raise NotImplementedError

def field_simulations(
	read_dir=READ_DIR,
	write_dir=WRITE_DIR,
	plot_dir=PLOT_DIR,
	**user_opt
):
	"""
	simulations in field
	"""

	fn = "LiHoF4_electronuclear_x49000G"
	mat_param = LiHoF4Parameters()
	test_param = {
		"b_ext": np.array([0., 0., 4.9]),
		"ising_flag": True,
		"nuclear_flag": True
	}
	single_ion_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		test_param=test_param,
		fn=fn,
		**user_opt
	)

	fn = "LiErF4_electronuclear_z04000G"
	mat_param = LiErF4Parameters()
	test_param = {
		"b_ext": np.array([0., 0., 0.4]),
		"ising_flag": True,
		"nuclear_flag": True
	}
	single_ion_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		test_param=test_param,
		fn=fn,
		**user_opt
	)

	fn = "LiErF4_electronuclear_x01000G"
	mat_param = LiErF4Parameters()
	test_param = {
		"b_ext": np.array([0.1, 0., 0.]),
		"ising_flag": True,
		"nuclear_flag": True
	}
	single_ion_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		test_param=test_param,
		fn=fn,
		**user_opt
	)

def ho_simulations(
	read_dir=READ_DIR,
	write_dir=WRITE_DIR,
	plot_dir=PLOT_DIR,
	**user_opt
):
	"""
	does LiHoF4 simulations with tiny 1 mG bias field along x
	one with Ising approx and no nuclear spin
	one with Ising approx and hyperfine interaction
	"""

	fn = "LiHoF4_electronic_no_ising"
	mat_param = LiHoF4Parameters()
	test_param = {
		"b_ext": np.array([0., 0., -1e-7]),
		"ising_flag": False,
		"nuclear_flag": False
	}
	single_ion_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		test_param=test_param,
		fn=fn,
		**user_opt
	)

	fn = "LiHoF4_electronic_zero_field"
	mat_param = LiHoF4Parameters()
	test_param = {
		"b_ext": np.array([0., 0., -1e-7]),
		"ising_flag": True,
		"nuclear_flag": False
	}
	single_ion_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		test_param=test_param,
		fn=fn,
		**user_opt
	)


	fn = "LiHoF4_electronuclear_zero_field"
	mat_param = LiHoF4Parameters()
	test_param = {
		"b_ext": np.array([0., 0., -1e-7]),
		"ising_flag": True,
		"nuclear_flag": True
	}
	single_ion_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		test_param=test_param,
		fn=fn,
		**user_opt
	)

def er_simulations(
	read_dir=READ_DIR,
	write_dir=WRITE_DIR,
	plot_dir=PLOT_DIR,
	**user_opt
):
	"""
	does LiErF4 simulations with tiny 1 mG bias field along x
	one with Ising approx and no nuclear spin
	one with Ising approx and hyperfine interaction
	"""

	fn = "LiErF4_electronic_no_ising"
	mat_param = LiErF4Parameters()
	test_param = {
		"b_ext": np.array([-1e-7, 0., 0.]),
		"ising_flag": False,
		"nuclear_flag": False
	}
	single_ion_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		test_param=test_param,
		fn=fn,
		**user_opt
	)

	fn = "LiErF4_electronic_zero_field"
	mat_param = LiErF4Parameters()
	test_param = {
		"b_ext": np.array([-1e-7, 0., 0.]),
		"ising_flag": True,
		"nuclear_flag": False
	}
	single_ion_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		test_param=test_param,
		fn=fn,
		**user_opt
	)

	fn = "LiErF4_electronuclear_zero_field"
	mat_param = LiErF4Parameters()
	test_param = {
		"b_ext": np.array([-1e-7, 0., 0.]),
		"ising_flag": True,
		"nuclear_flag": True
	}
	single_ion_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		test_param=test_param,
		fn=fn,
		**user_opt
	)

def main():

	import argparse
	parser = argparse.ArgumentParser()

	parser.add_argument("--er", action="store_true", help="do LiErF4 simulations")
	parser.add_argument("--ho", action="store_true", help="do LiHoF4 simulations")
	parser.add_argument("--field", action="store_true", help="do simulations in field")
	parser.add_argument("--custom", action="store_true", help="do custom simulations")

	parser.add_argument("fn", default=None, nargs="?", help="choose a filename")
	parser.add_argument("-d", "--display", action="store_true", help="optionally display plots to canvas")
	parser.add_argument("-v", "--verbose", action="store_true", help="optionally print out verbose information")
	parser.add_argument("-o", "--overwrite", action="store_true", help="optionally overwrite files")
	parser.add_argument("--debug", action="store_true", help="turn on debugging mode")
	args = parser.parse_args()

	user_opt = {}
	if args.display:
		user_opt['display_flag'] = True
	if args.verbose:
		user_opt['verbose_flag'] = True
	if args.overwrite:
		user_opt['overwrite_flag'] = True

	if args.custom:
		custom_simulations(**user_opt)

	if args.field:
		field_simulations(**user_opt)

	if args.ho:
		ho_simulations(**user_opt)

	if args.er:
		er_simulations(**user_opt)

		

if __name__ == "__main__":
	main()
