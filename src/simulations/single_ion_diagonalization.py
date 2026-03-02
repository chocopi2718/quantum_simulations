"""
diagonalizes a single-ion hamiltonian and calculates/plots expectation values
DOES project down to the low-energy 2-dimensional electronic subspace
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
from simulations.plotting import plot_energy_level_diagram, plot_expectation_values

def single_ion_diagonalization(
	read_dir,
	write_dir,
	plot_dir,
	mat_param,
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
		test_param: dictionary that contains the following:
			b_ext: external field vector in [T]
			ising_flag: boolean to project down to low-energy Ising subspace
			nuclear_flag: boolean to include the nuclear spin
	"""

	# nuclear_str_dict = {
	# 	True: "electronuclear",
	# 	False: "electronic"
	# }

	# if no filename provided, use a timestamp
	fn = kwargs.get("fn", None)
	if fn is None:
		fn = datetime.datetime.now().strftime("%Y_%m%d_%H%M%S")
		# fn = f"{mat_param.name}_{nuclear_str_dict[test_param['nuclear_flag']]}"
	print(f"fn: {fn}")
	
	for key in test_param.keys():
		print(f"{key}: {test_param[key]}")

	if os.path.exists(os.path.join(write_dir, fn, "complete.txt")):
		if kwargs.get("overwrite_flag", False):
			print("overwriting existing data")
			shutil.rmtree(os.path.join(write_dir, fn))
		else:
			print("WARNING: file already exists (-o to overwrite)")
			return

	if not os.path.isdir(os.path.join(write_dir, fn)): os.makedirs(os.path.join(write_dir, fn))
	if not os.path.isdir(os.path.join(plot_dir, fn)): os.makedirs(os.path.join(plot_dir, fn))
	# save data
	with open(os.path.join(write_dir, fn, "mat_param.txt"), "w+") as fobj:
		fobj.write(mat_param.to_str())
	with open(os.path.join(write_dir, fn, "mat_param.pkl"), "wb+") as fobj:
		pickle.dump(mat_param, fobj)
	with open(os.path.join(write_dir, fn, "test_param.pkl"), "wb+") as fobj:
		pickle.dump(test_param, fobj)
	with open(os.path.join(write_dir, fn, "test_param.txt"), "w+") as fobj:
		for key in test_param.keys():
			fobj.write(f"{key}: {test_param[key]}\n")

	# create Hamiltonian
	H_tot, j_ops, i_ops, ising_coeff = get_single_ion_hamiltonian(
		mat_param=mat_param,
		b_ext=test_param.get("b_ext", None),
		ising_flag=test_param.get("ising_flag", False),
		nuclear_flag=test_param.get("nuclear_flag", False)
	)
	# save data
	with open(os.path.join(write_dir, fn, "H_tot.pkl"), "wb+") as fobj:
		pickle.dump(H_tot, fobj)
	with open(os.path.join(write_dir, fn, "j_ops.pkl"), "wb+") as fobj:
		pickle.dump(j_ops, fobj)
	with open(os.path.join(write_dir, fn, "i_ops.pkl"), "wb+") as fobj:
		pickle.dump(i_ops, fobj)
	with open(os.path.join(write_dir, fn, "ising_coeff.pkl"), "wb+") as fobj:
		pickle.dump(ising_coeff, fobj)
	if test_param.get("ising_flag", False):
		with open(os.path.join(write_dir, fn, "ising_coeff.txt"), "w+") as fobj:
			for key in ising_coeff.keys():
				if abs(ising_coeff[key]) > 1e-3:
					fobj.write(f"C_{key}: {ising_coeff[key]:.2f}\n")
		for key in ising_coeff.keys():
			if abs(ising_coeff[key]) > 1e-3:
				print(f"C_{key}: {ising_coeff[key]:.2f}")

	# diagonalize Hamiltonian
	energies, states = H_tot.eigenstates()
	# save data
	np.save(os.path.join(write_dir, fn, "energies.npy"), energies)
	with open(os.path.join(write_dir, fn, "states.pkl"), "wb+") as fobj:
		pickle.dump(states, fobj)

	# initialize list of operators to calculate expectation values of
	ops = {}
	ops["H"] = H_tot
	for ax in ["x", "y", "z"]:
		ops[f"j{ax}"] = j_ops[ax]
	if test_param.get("nuclear_flag", False):	
		for ax in ["x", "y", "z"]:
			ops[f"i{ax}"] = i_ops[ax]
	# save data
	with open(os.path.join(write_dir, fn, "ops.pkl"), "wb+") as fobj:
		pickle.dump(ops, fobj)

	n_states = H_tot.shape[0]
	
	# calculate expectation values
	expect_dict = {}
	for key in ops.keys():
		expect_dict[key] = np.zeros(n_states)
		for i in range(n_states):
			expect_dict[key][i] = qt.expect(ops[key], states[i])
	expect_dict["H"] = expect_dict["H"] - expect_dict["H"][0]
	# save data
	with open(os.path.join(write_dir, fn, "expect_dict.pkl"), "wb+") as fobj:
		pickle.dump(expect_dict, fobj)
	pd.DataFrame(expect_dict).to_csv(os.path.join(write_dir, fn, "expectation_values.csv"), index=False)
	for key in ops.keys():
		np.save(os.path.join(write_dir, fn, f"{key}_expect.npy"), expect_dict[key])

	# calculate variances
	var_dict = {}
	for key in ops.keys():
		var_dict[key] = np.zeros(n_states)
		for i in range(n_states):
			var_dict[key][i] = qt.variance(ops[key], states[i])
	# save data
	with open(os.path.join(write_dir, fn, "var_dict.pkl"), "wb+") as fobj:
		pickle.dump(var_dict, fobj)
	pd.DataFrame(var_dict).to_csv(os.path.join(write_dir, fn, "variances.csv"), index=False)
	for key in ops.keys():
		np.save(os.path.join(write_dir, fn, f"{key}_var.npy"), var_dict[key])



	# plot energy level diagram
	fig, ax = plt.subplots(figsize=kwargs.get("figsize", None))
	fig.suptitle(fn, fontsize=kwargs.get("title_fontsize", 18))

	plot_energy_level_diagram(
		fig=fig,
		ax=ax,
		levels=energies - energies[0],
		labels=None
	)

	plot_path = os.path.join(plot_dir, fn, "level_diagram")
	if not os.path.isdir(os.path.dirname(plot_path)): os.makedirs(os.path.dirname(plot_path))
	fig.savefig(plot_path, bbox_inches="tight")

	plot_path = os.path.join(plot_dir, "level_diagrams", fn)
	if not os.path.isdir(os.path.dirname(plot_path)): os.makedirs(os.path.dirname(plot_path))
	fig.savefig(plot_path, bbox_inches="tight")

	if kwargs.get("display_flag", False):
		plt.show()
	plt.close(fig)




	expect_label_dict = {
		"H": r"$\langle H \rangle$ (K)",
		"jx": r"$\langle j_x \rangle$",
		"jy": r"$\langle j_y \rangle$",
		"jz": r"$\langle j_z \rangle$",
		"ix": r"$\langle i_x \rangle$",
		"iy": r"$\langle i_y \rangle$",
		"iz": r"$\langle i_z \rangle$"
	}
	# plot expectation values
	for key in ops.keys():

		if key == 'H':
			var_arr = None

		fig, ax = plt.subplots(figsize=kwargs.get("figsize", None))
		fig.suptitle(fn, fontsize=kwargs.get("title_fontsize", 18))
		ax.set_ylabel(expect_label_dict[key], fontsize=kwargs.get("axis_label_fontsize", 18))

		plot_expectation_values(
			fig=fig,
			ax=ax,
			expect_arr=expect_dict[key],
			var_arr=var_dict[key]
		)

		plot_path = os.path.join(plot_dir, fn, f"{key}_expect")
		if not os.path.isdir(os.path.dirname(plot_path)): os.makedirs(os.path.dirname(plot_path))
		fig.savefig(plot_path, bbox_inches="tight")

		plot_path = os.path.join(plot_dir, "expectation_values", key, fn)
		if not os.path.isdir(os.path.dirname(plot_path)): os.makedirs(os.path.dirname(plot_path))
		fig.savefig(plot_path, bbox_inches="tight")

		if kwargs.get("display_flag", False):
			plt.show()
		plt.close(fig)

	with open(os.path.join(write_dir, fn, "complete.txt"), "w+") as fobj:
		fobj.write(f"{datetime.datetime.now().strftime('%Y_%m%d_%H%M%S')}: diagonalization complete")





