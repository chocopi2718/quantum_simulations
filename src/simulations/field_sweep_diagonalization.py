"""
diagonalizes a single-ion hamiltonian and calculates/plots expectation values
for a range of magnetic fields
DOES NOT project down to the low-energy 2-dimensional electronic subspace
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
import shutil
import datetime
import pickle
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import qutip as qt

from quantum.single_ion_hamiltonian import get_single_ion_hamiltonian
from quantum.crystal_field_hamiltonian import get_H_cf
from quantum.zeeman_hamiltonian import get_H_zeeman
from quantum.hyperfine_hamiltonian import get_H_hyper
from quantum.ising_projection import get_ising_basis, project_operator, pauli_decomposition
from quantum.thermal_average import thermal_average
from simulations.plotting import plot_expectation_values_vs_field, plot_thermal_average_vs_field


def field_sweep_diagonalization(
	read_dir,
	write_dir,
	plot_dir,
	mat_param,
	b_ext,
	test_param,
	**kwargs
):
	"""
	function

	args:
		read_dir: directory to read data from
		write_dir: directory to save data to
		plot_dir: directory to save plots to
		mat_param: MaterialsParamters class instance
		b_ext: (N x 3) array of external field vectors in [T]
		test_param: dictionary that contains the following:
			ising_flag: boolean to project down to low-energy Ising subspace
			nuclear_flag: boolean to include the nuclear spin
			temp_arr: optional temperature array in [K] to calculate the static susceptibility/magnetization of 
	"""

	# determine which field axis was ramping
	ramp_axis = None
	n_ramp_axis = None
	delta = -np.inf
	for i, ax in enumerate(["x", "y", "z"]):
		cur = np.amax(b_ext[:, i]) - np.amin(b_ext[:, i])
		if abs(cur) > delta:
			delta = cur
			ramp_axis = ax
			n_ramp_axis = i
	field_arr = b_ext[:, n_ramp_axis]
	n_fields = b_ext.shape[0]

	nuclear_str_dict = {
		True: "electronuclear",
		False: "electronic"
	}

	# if no filename provided, use a timestamp
	fn = kwargs.get("fn", None)
	if fn is None:
		# fn = datetime.datetime.now().strftime("%Y_%m%d_%H%M%S")
		fn = f"{mat_param.name}_{nuclear_str_dict[test_param['nuclear_flag']]}_{ramp_axis}{int(delta*1e4):05d}G"
	print(f"fn: {fn}")

	if os.path.exists(os.path.join(write_dir, fn, "complete.txt")):
		if kwargs.get("overwrite_flag", False):
			print("overwriting existing data")
			shutil.rmtree(os.path.join(write_dir, fn))
		else:
			print("WARNING: file already exists (-o to overwrite)")
			return


	print(f"fn: {fn}")
	for key in test_param.keys():
		print(f"{key}: {test_param[key]}")
	
	if not os.path.isdir(os.path.join(write_dir, fn)): os.makedirs(os.path.join(write_dir, fn))
	if not os.path.isdir(os.path.join(plot_dir, fn)): os.makedirs(os.path.join(plot_dir, fn))

	with open(os.path.join(write_dir, fn, "mat_param.txt"), "w+") as fobj:
		fobj.write(mat_param.to_str())
	with open(os.path.join(write_dir, fn, "mat_param.pkl"), "wb+") as fobj:
		pickle.dump(mat_param, fobj)
	with open(os.path.join(write_dir, fn, "test_param.pkl"), "wb+") as fobj:
		pickle.dump(test_param, fobj)
	with open(os.path.join(write_dir, fn, "test_param.txt"), "w+") as fobj:
		for key in test_param.keys():
			fobj.write(f"{key}: {test_param[key]}\n")
	np.save(os.path.join(write_dir, fn, "b_ext.npy"), b_ext)

	

	# initialize data structures
	expect_dict, var_dict = {}, {}
	energies_list, states_list = [], []

	
	# loop through magnetic fields
	for n_field in range(n_fields):

		# create Hamiltonian
		H_tot, j_ops, i_ops, ising_coeff = get_single_ion_hamiltonian(
			mat_param=mat_param,
			b_ext=b_ext[n_field, :],
			ising_flag=test_param.get("ising_flag", False),
			nuclear_flag=test_param.get("nuclear_flag", False)
		)

		# operators to calculate expectation values of
		ops = {}
		ops["H"] = H_tot
		for ax in ["x", "y", "z"]:
			ops[f"j{ax}"] = j_ops[ax]
			if test_param.get("nuclear_flag", False):
				ops[f"i{ax}"] = i_ops[ax]

		n_states = H_tot.shape[0]

		# if first iteration, initialize arrays to store expectation values/variances
		if n_field == 0:
			for key in ops.keys():
				expect_dict[key] = np.zeros((n_states, n_fields))
				var_dict[key] = np.zeros((n_states, n_fields))
			
		# diagonalize Hamiltonian
		energies, states = H_tot.eigenstates()
		energies_list.append(energies)
		states_list.append(states)
		
		# calculate expectation values
		for n_state in range(n_states):
			for key in ops.keys():
				expect_dict[key][n_state, n_field] = qt.expect(ops[key], states[n_state])
				var_dict[key][n_state, n_field] = qt.variance(ops[key], states[n_state])

	# subtract energy offset
	expect_dict["H"] = expect_dict["H"] - expect_dict["H"][0, 0]
	
	# save data
	with open(os.path.join(write_dir, fn, "expect_dict.pkl"), "wb+") as fobj:
		pickle.dump(expect_dict, fobj)
	with open(os.path.join(write_dir, fn, "var_dict.pkl"), "wb+") as fobj:
		pickle.dump(var_dict, fobj)
	for key in expect_dict.keys():
		np.save(os.path.join(write_dir, fn, f"{key}_expect.npy"), expect_dict[key])
	for key in var_dict.keys():
		np.save(os.path.join(write_dir, fn, f"{key}_var.npy"), var_dict[key])


	# optionally calculate the magnetization/susceptibility
	mag_dict, chi_dict = {}, {}
	if not test_param.get('temp_arr', None) is None:
		n_temps = test_param['temp_arr'].shape[0]
		for ax in ["x", "y", "z"]:
			mag_dict[ax] = np.zeros((n_temps, n_fields))
			chi_dict[ax] = np.zeros((n_temps, n_fields))

			for n_temp in range(n_temps):
				for n_field in range(n_fields):
					mag_dict[ax][n_temp, n_field] = thermal_average(
						op=j_ops[ax], 
						states=states_list[n_field],
						energies=energies_list[n_field],
						temp=test_param['temp_arr'][n_temp]
					)
				chi_dict[ax][n_temp, :] = np.gradient(mag_dict[ax][n_temp, :], field_arr)
	# save data
	with open(os.path.join(write_dir, fn, "mag_dict.pkl"), "wb+") as fobj:
		pickle.dump(mag_dict, fobj)
	with open(os.path.join(write_dir, fn, "chi_dict.pkl"), "wb+") as fobj:
		pickle.dump(chi_dict, fobj)
	for key in mag_dict.keys():
		np.save(os.path.join(write_dir, fn, f"mag_{key}.npy"), mag_dict[key])
	for key in chi_dict.keys():
		np.save(os.path.join(write_dir, fn, f"chi_{key}.npy"), chi_dict[key])


	xlabel_dict = {
		"x": r"$B_x$",
		"y": r"$B_y$",
		"z": r"$B_z$"
	}
	ylabel_dict = {
		"H": r"$\langle H \rangle$ (K)",
		"jx": r"$\langle j_x \rangle$",
		"jy": r"$\langle j_y \rangle$",
		"jz": r"$\langle j_z \rangle$",
		"ix": r"$\langle i_x \rangle$",
		"iy": r"$\langle i_y \rangle$",
		"iz": r"$\langle i_z \rangle$"
	}

	# plot expectation values
	for key in expect_dict.keys():

		fig, ax = plt.subplots()

		ax.set_xlabel(xlabel_dict[ramp_axis] + " (T)", fontsize=kwargs.get("axis_label_fontsize", 18))
		ax.set_ylabel(ylabel_dict[key], fontsize=kwargs.get("axis_label_fontsize", 18))

		plot_expectation_values_vs_field(
			fig=fig,
			ax=ax,
			x=b_ext[:, n_ramp_axis],
			y=expect_dict[key],
			yerr=np.sqrt(var_dict[key])
		)

		plot_path = os.path.join(plot_dir, fn, f"{key}")
		if not os.path.isdir(os.path.dirname(plot_path)): os.makedirs(os.path.dirname(plot_path))
		fig.savefig(plot_path, bbox_inches="tight")

		plot_path = os.path.join(plot_dir, f"{key}", fn)
		if not os.path.isdir(os.path.dirname(plot_path)): os.makedirs(os.path.dirname(plot_path))
		fig.savefig(plot_path, bbox_inches="tight")

		if kwargs.get("display_flag", False):
			plt.show()
		plt.close(fig)

	
	xlabel_dict = {
		"x": r"$B_x$",
		"y": r"$B_y$",
		"z": r"$B_z$"
	}
	ylabel_dict = {
		"x": r"$\langle j_x \rangle_0$",
		"y": r"$\langle j_y \rangle_0$",
		"z": r"$\langle j_z \rangle_0$"
	}
	# optionally plot magnetization
	for key in mag_dict.keys():

		fig, ax = plt.subplots()

		ax.set_xlabel(xlabel_dict[ramp_axis] + " (T)", fontsize=kwargs.get("axis_label_fontsize", 18))
		ax.set_ylabel(ylabel_dict[key], fontsize=kwargs.get("axis_label_fontsize", 18))

		plot_thermal_average_vs_field(
			fig=fig,
			ax=ax,
			x=b_ext[:, n_ramp_axis],
			y=mag_dict[key],
			cval=test_param['temp_arr']
		)

		plot_path = os.path.join(plot_dir, fn, f"mag_{key}")
		if not os.path.isdir(os.path.dirname(plot_path)): os.makedirs(os.path.dirname(plot_path))
		fig.savefig(plot_path, bbox_inches="tight")

		plot_path = os.path.join(plot_dir, f"mag_{key}", fn)
		if not os.path.isdir(os.path.dirname(plot_path)): os.makedirs(os.path.dirname(plot_path))
		fig.savefig(plot_path, bbox_inches="tight")

		if kwargs.get("display_flag", False):
			plt.show()
		plt.close(fig)




	xlabel_dict = {
		"x": r"$B_x$",
		"y": r"$B_y$",
		"z": r"$B_z$"
	}
	ylabel_dict = {
		"x": r"$d\langle j_x \rangle_0/d$",
		"y": r"$d\langle j_y \rangle_0/d$",
		"z": r"$d\langle j_z \rangle_0/d$"
	}
	# optionally plot magnetization
	for key in chi_dict.keys():

		fig, ax = plt.subplots()

		ax.set_xlabel(xlabel_dict[ramp_axis] + " (T)", fontsize=kwargs.get("axis_label_fontsize", 18))
		ax.set_ylabel(ylabel_dict[key] + xlabel_dict[key], fontsize=kwargs.get("axis_label_fontsize", 18))

		plot_thermal_average_vs_field(
			fig=fig,
			ax=ax,
			x=b_ext[:, n_ramp_axis],
			y=chi_dict[key],
			cval=test_param['temp_arr']
		)

		plot_path = os.path.join(plot_dir, fn, f"chi_{key}")
		if not os.path.isdir(os.path.dirname(plot_path)): os.makedirs(os.path.dirname(plot_path))
		fig.savefig(plot_path, bbox_inches="tight")

		plot_path = os.path.join(plot_dir, f"chi_{key}", fn)
		if not os.path.isdir(os.path.dirname(plot_path)): os.makedirs(os.path.dirname(plot_path))
		fig.savefig(plot_path, bbox_inches="tight")

		if kwargs.get("display_flag", False):
			plt.show()
		plt.close(fig)






	with open(os.path.join(write_dir, fn, "complete.txt"), "w+") as fobj:
		fobj.write(f"{datetime.datetime.now().strftime('%Y_%m%d_%H%M%S')}: diagonalization complete")





