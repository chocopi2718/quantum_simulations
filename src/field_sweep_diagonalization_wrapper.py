"""
wrapper for diagonalizing a single-ion Hamiltonian
over a range of magnetic fields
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

from simulations.field_sweep_diagonalization import field_sweep_diagonalization
from materials_parameters.lierf4_parameters import LiErF4Parameters
from materials_parameters.lihof4_parameters import LiHoF4Parameters

READ_DIR = os.path.join(HOME_DIR, "data", "field_sweep_diagonalization")
WRITE_DIR = os.path.join(HOME_DIR, "data", "field_sweep_diagonalization")
PLOT_DIR = os.path.join(HOME_DIR, "plots", "field_sweep_diagonalization")

N_FIELDS = 500

def custom_simulations(
	read_dir=READ_DIR,
	write_dir=WRITE_DIR,
	plot_dir=PLOT_DIR,
	**user_opt
):
	"""
	do custom simulations
	"""

	fn = None
	mat_param = LiHoF4Parameters()
	n_fields = N_FIELDS
	axis = 0
	h_max = 1.
	b_ext = np.zeros((n_fields, 3))
	b_ext[:, axis] = np.linspace(0, h_max, n_fields)
	test_param = {
		"ising_flag": True,
		"nuclear_flag": False
	}
	field_sweep_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		b_ext=b_ext,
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

	fn = None
	mat_param = LiHoF4Parameters()
	n_fields = N_FIELDS
	axis = 0
	h_max = 1.
	b_ext = np.zeros((n_fields, 3))
	b_ext[:, axis] = np.linspace(0, h_max, n_fields)
	test_param = {
		"ising_flag": True,
		"nuclear_flag": False
	}
	field_sweep_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		b_ext=b_ext,
		test_param=test_param,
		fn=fn,
		**user_opt
	)
	fn = None
	mat_param = LiHoF4Parameters()
	n_fields = N_FIELDS
	axis = 0
	h_max = 1.
	b_ext = np.zeros((n_fields, 3))
	b_ext[:, axis] = np.linspace(0, h_max, n_fields)
	test_param = {
		"ising_flag": True,
		"nuclear_flag": True,
		"temp_arr": np.linspace(0., 1.5, 31)
	}
	field_sweep_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		b_ext=b_ext,
		test_param=test_param,
		fn=fn,
		**user_opt
	)



	fn = None
	mat_param = LiHoF4Parameters()
	n_fields = N_FIELDS
	axis = 0
	h_max = 6.
	b_ext = np.zeros((n_fields, 3))
	b_ext[:, axis] = np.linspace(0, h_max, n_fields)
	test_param = {
		"ising_flag": True,
		"nuclear_flag": False
	}
	field_sweep_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		b_ext=b_ext,
		test_param=test_param,
		fn=fn,
		**user_opt
	)
	fn = None
	mat_param = LiHoF4Parameters()
	n_fields = N_FIELDS
	axis = 0
	h_max = 6.
	b_ext = np.zeros((n_fields, 3))
	b_ext[:, axis] = np.linspace(0, h_max, n_fields)
	test_param = {
		"ising_flag": True,
		"nuclear_flag": True,
		"temp_arr": np.linspace(0., 1.5, 31)
	}
	field_sweep_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		b_ext=b_ext,
		test_param=test_param,
		fn=fn,
		**user_opt
	)



	fn = None
	mat_param = LiHoF4Parameters()
	n_fields = N_FIELDS
	axis = 2
	h_max = 1.
	b_ext = np.zeros((n_fields, 3))
	b_ext[:, axis] = np.linspace(0, h_max, n_fields)
	test_param = {
		"ising_flag": True,
		"nuclear_flag": False
	}
	field_sweep_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		b_ext=b_ext,
		test_param=test_param,
		fn=fn,
		**user_opt
	)

	fn = None
	mat_param = LiHoF4Parameters()
	n_fields = N_FIELDS
	axis = 2
	h_max = 1.
	b_ext = np.zeros((n_fields, 3))
	b_ext[:, axis] = np.linspace(0, h_max, n_fields)
	test_param = {
		"ising_flag": True,
		"nuclear_flag": True,
		"temp_arr": np.linspace(0., 1.5, 31)
	}
	field_sweep_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		b_ext=b_ext,
		test_param=test_param,
		fn=fn,
		**user_opt
	)



	fn = None
	mat_param = LiHoF4Parameters()
	n_fields = N_FIELDS
	axis = 2
	h_max = 0.2
	b_ext = np.zeros((n_fields, 3))
	b_ext[:, axis] = np.linspace(0, h_max, n_fields)
	test_param = {
		"ising_flag": True,
		"nuclear_flag": False
	}
	field_sweep_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		b_ext=b_ext,
		test_param=test_param,
		fn=fn,
		**user_opt
	)

	fn = None
	mat_param = LiHoF4Parameters()
	n_fields = N_FIELDS
	axis = 2
	h_max = 0.2
	b_ext = np.zeros((n_fields, 3))
	b_ext[:, axis] = np.linspace(0, h_max, n_fields)
	test_param = {
		"ising_flag": True,
		"nuclear_flag": True,
		"temp_arr": np.linspace(0., 1.5, 31)
	}
	field_sweep_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		b_ext=b_ext,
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

	fn = None
	mat_param = LiErF4Parameters()
	n_fields = N_FIELDS
	axis = 0
	h_max = 0.2
	b_ext = np.zeros((n_fields, 3))
	b_ext[:, axis] = np.linspace(0, h_max, n_fields)
	test_param = {
		"ising_flag": True,
		"nuclear_flag": False
	}
	field_sweep_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		b_ext=b_ext,
		test_param=test_param,
		fn=fn,
		**user_opt
	)
	fn = None
	mat_param = LiErF4Parameters()
	n_fields = N_FIELDS
	axis = 0
	h_max = 0.2
	b_ext = np.zeros((n_fields, 3))
	b_ext[:, axis] = np.linspace(0, h_max, n_fields)
	test_param = {
		"ising_flag": True,
		"nuclear_flag": True,
		"temp_arr": np.arange(50e-3, 391e-3, 20e-3)
	}
	field_sweep_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		b_ext=b_ext,
		test_param=test_param,
		fn=fn,
		**user_opt
	)



	fn = None
	mat_param = LiErF4Parameters()
	n_fields = N_FIELDS
	axis = 2
	h_max = 0.6
	b_ext = np.zeros((n_fields, 3))
	b_ext[:, axis] = np.linspace(0, h_max, n_fields)
	test_param = {
		"ising_flag": True,
		"nuclear_flag": False
	}
	field_sweep_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		b_ext=b_ext,
		test_param=test_param,
		fn=fn,
		**user_opt
	)
	fn = None
	mat_param = LiErF4Parameters()
	n_fields = N_FIELDS
	axis = 2
	h_max = 0.6
	b_ext = np.zeros((n_fields, 3))
	b_ext[:, axis] = np.linspace(0, h_max, n_fields)
	test_param = {
		"ising_flag": True,
		"nuclear_flag": True,
		"temp_arr": np.arange(50e-3, 391e-3, 20e-3)
	}
	field_sweep_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		b_ext=b_ext,
		test_param=test_param,
		fn=fn,
		**user_opt
	)



	fn = None
	mat_param = LiErF4Parameters()
	n_fields = N_FIELDS
	axis = 0
	h_max = 0.03
	b_ext = np.zeros((n_fields, 3))
	b_ext[:, axis] = np.linspace(0, h_max, n_fields)
	test_param = {
		"ising_flag": True,
		"nuclear_flag": False
	}
	field_sweep_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		b_ext=b_ext,
		test_param=test_param,
		fn=fn,
		**user_opt
	)
	fn = None
	mat_param = LiErF4Parameters()
	n_fields = N_FIELDS
	axis = 0
	h_max = 0.03
	b_ext = np.zeros((n_fields, 3))
	b_ext[:, axis] = np.linspace(0, h_max, n_fields)
	test_param = {
		"ising_flag": True,
		"nuclear_flag": True,
		"temp_arr": np.arange(50e-3, 391e-3, 20e-3)
	}
	field_sweep_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		b_ext=b_ext,
		test_param=test_param,
		fn=fn,
		**user_opt
	)

def debug(read_dir=READ_DIR,
	write_dir=WRITE_DIR,
	plot_dir=PLOT_DIR,
	**user_opt
):
	user_opt["overwrite_flag"] = True

	fn = "debug"
	mat_param = LiErF4Parameters()
	n_fields = N_FIELDS
	axis = 0
	h_max = 0.03
	b_ext = np.zeros((n_fields, 3))
	b_ext[:, axis] = np.linspace(0, h_max, n_fields)
	test_param = {
		"ising_flag": True,
		"nuclear_flag": True,
		"temp_arr": np.arange(50e-3, 391e-3, 20e-3)
	}
	field_sweep_diagonalization(
		read_dir=read_dir,
		write_dir=write_dir,
		plot_dir=plot_dir,
		mat_param=mat_param,
		b_ext=b_ext,
		test_param=test_param,
		fn=fn,
		**user_opt
	)

def main():

	import argparse
	parser = argparse.ArgumentParser()

	parser.add_argument("--er", action="store_true", help="do LiErF4 simulations")
	parser.add_argument("--ho", action="store_true", help="do LiHoF4 simulations")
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

	if args.debug:
		debug(**user_opt)

	if args.custom:
		custom_simulations(**user_opt)

	if args.ho:
		ho_simulations(**user_opt)

	if args.er:
		er_simulations(**user_opt)

		

if __name__ == "__main__":
	main()
