"""
LiErF4 parameters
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

class LiErF4Parameters:

	def __init__(self):
		"""
		class that contains materials parameters for LiErF4
		"""

		self.name = "LiErF4"

		# lattice vectors in [Angstrom]
		self.lattice_vectors = [
			np.array([5.175, 0., 0.]),
			np.array([0., 5.175, 0.]),
			np.array([0., 0., 10.75])
		]
		self.unit_cell_volume = abs(np.dot(self.lattice_vectors[0], np.cross(self.lattice_vectors[1], self.lattice_vectors[2])))

		# spin sites in lattice coordinates
		self.spin_sites_lattice_coords = [
			np.array([0, 0.5, 0.75]),
			np.array([0, 0, 0.5]),
			np.array([0.5, 0, 0.25]),
			np.array([0.5, 0.5, 0])
		]
		self.n_spin_sites = len(self.spin_sites_lattice_coords)

		# spin sites in real space
		self.spin_sites_real_space = [sum(lc[j] * self.lattice_vectors[j] for j in range(3)) for lc in self.spin_sites_lattice_coords]

		# nearest neighbor displacement
		self.nn_disp = None
		self.nn_dist = np.inf
		for i in range(self.n_spin_sites):
			for j in range(self.n_spin_sites - i - 1):
				x = self.spin_sites_real_space[i]
				y = self.spin_sites_real_space[j + i + 1]
				disp = x - y
				dist = np.linalg.norm(disp)
				if dist < self.nn_dist:
					self.nn_dist = dist
					self.nn_disp = disp
		self.nn_theta = np.arctan2(self.nn_disp[2], np.sqrt(self.nn_disp[0]**2 + self.nn_disp[1]**2))
		self.nn_phi = np.arctan2(self.nn_disp[1], self.nn_disp[0])

		# electronic angular momentum
		self.j_electronic = 15/2
		self.n_states_electronic = int((2 * self.j_electronic) + 1)

		# nuclear spin
		self.i_nuclear = 7/2
		self.n_states_nuclear = int((2 * self.i_nuclear) + 1)

		# Lande g-factor
		self.g_factor = 1.2

		# Hyperfine-coupling constant in (K)
		# A_HYPER = 0.5 ueV == 5.8 mK
		# taken from: Sattler, J. P. & Nemarich, J. Phys. Rev. B 4, 1–5 (1971).
		self.a_hyper = 5.8e-3

		# crystal field coefficients in [K]
		# taken from: Babkevich, P. et al. Phys. Rev. B 92, 144422 (2015).
		meV_to_K = 11.601
		self.cf_coeff = {
			"2_0": 58.1e-3 * meV_to_K,
			"4_0": -0.536e-3 * meV_to_K,
			"4_4c": -5.53e-3 * meV_to_K,
			"4_4s": 0 * meV_to_K,
			"6_0": -0.00625e-6 * meV_to_K,
			"6_4c": -106e-6 * meV_to_K,
			"6_4s": 23.8e-6 * meV_to_K
		}

	def get_name(self): 
		"""
		returns material name
		"""
		
		return self.name

	def get_j_electronic(self): 
		"""
		returns the electronic spin (integer or half-integer)
		"""

		return self.j_electronic

	def get_i_nuclear(self): 
		"""
		returns the nuclear spin (integer or half-integer)
		"""

		return self.i_nuclear

	def get_g_factor(self): 
		"""
		returns the Lande g-factor
		"""

		return self.g_factor

	def get_a_hyper(self): 
		"""
		returns the hyperfine coupling in [K]
		"""

		return self.a_hyper

	def get_cf_coeff(self): 
		"""
		returns a dictionary of crystal field coefficients in [K]
		"""

		return self.cf_coeff

	def get_lattice_vectors(self): 
		"""
		returns a list of the lattice vectors in [Angstrom]
		"""

		return self.lattice_vectors

	def get_unit_cell_volume(self): 
		"""
		returns the unit cell volume in [Angstrom^3]
		"""

		return self.unit_cell_volume

	def get_n_spin_sites(self):
		"""
		returns the number of spin sites in a unit cell
		"""

		return self.n_spin_sites

	def get_spin_sites_lattice_coords(self): 
		"""
		returns a list of the spin sites (list of length-3 numpy arrays) in lattice coordinates
		"""

		return self.spin_sites_lattice_coords

	def get_spin_sites_real_space(self): 
		"""
		returns a list of the spin sites (list of length-3 numpy arrays) in real space [Angstrom]
		"""

		return self.spin_sites_real_space

	def get_nn_disp(self):
		"""
		returns the nearest-neighbor displacement vector in [Ang]
		"""

		return self.nn_disp

	def get_nn_dist(self):
		"""
		returns the nearest-neighbor distance in [Ang]
		"""

		return self.nn_dist

	def get_nn_theta(self):
		"""
		returns the nearest-neighbor polar angle in [rad]
		"""

		return self.nn_theta

	def get_nn_phi(self):
		"""
		returns the nearest-neighbor azimuthal angle in [rad]
		"""

		return self.nn_phi

	def get_n_states_electronic(self): 
		"""
		returns the number of electronic spin states
		"""

		return self.n_states_electronic

	def get_n_states_nuclear(self): 
		"""
		returns the number of nuclear spin states
		"""

		return self.n_states_nuclear

	def to_str(self):
		"""
		returns self information in a single string
		"""

		ret = ""

		ret += f"Materials paramters: {self.name}\n"
		ret += f"j_electronic: {self.j_electronic:.1f}\n"
		ret += f"i_nuclear: {self.i_nuclear:.1f}\n"
		ret += f"g_factor: {self.g_factor:.2f}\n"
		ret += f"a_hyper: {self.a_hyper*1e3:.1f} mK\n"
		ret += f"unit cell volume: {self.unit_cell_volume:.3f} Ang^3\n"
		ret += f"nn_disp [Ang]: [{self.nn_disp[0]:.3f}, {self.nn_disp[1]:.3f}, {self.nn_disp[2]:.3f}]\n"
		ret += f"nn_dist: {self.nn_dist:.3f} Ang\n"
		ret += f"nn_theta [rad]: {self.nn_theta:.4f}\n"
		ret += f"nn_phi [rad]: {self.nn_phi:.4f}\n"
		ret += f"lattice vectors in [Angstrom]:\n"
		for i in range(3):
			ret += f"  [{self.lattice_vectors[i][0]:.3f}, {self.lattice_vectors[i][1]:.3f}, {self.lattice_vectors[i][2]:.3f}]\n"	
		ret += "spin sites in lattice coordinates:\n"
		for i in range(self.n_spin_sites):
			ret += f"  [{self.spin_sites_lattice_coords[i][0]:.3f}, {self.spin_sites_lattice_coords[i][1]:.3f}, {self.spin_sites_lattice_coords[i][2]:.3f}]\n"
		ret += "spin sites in real space [Angstrom]:\n"
		for i in range(self.n_spin_sites):
			ret += f"  [{self.spin_sites_real_space[i][0]:.3f}, {self.spin_sites_real_space[i][1]:.3f}, {self.spin_sites_real_space[i][2]:.3f}]\n"
		ret += "crystal field coefficients:\n"
		for key in self.cf_coeff.keys():
			ret += f"  B_{key}: {self.cf_coeff[key]}\n"
		return ret



