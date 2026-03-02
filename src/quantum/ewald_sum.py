"""
module for performing an Ewald sum for calculating dipolar interactions
**NOTE: uses units of T, Ang, K**
"""

import numpy as np
from scipy.special import erfc

TOL_DEFAULT = 1e-3 		# tolerance to terminate Ewald summation

def self_term(ewald_factor):
	"""
	calculates the self-interaction term of the ewald summation of the dipolar interaction

	args:
		ewald_factor: ewald factor in (Ang^-1) that controls how quickly the sums converge

	returns:
		self_term: self-interaction term of the Ewald sum
	"""

	return (4. * (ewald_factor**3)) / (3. * np.sqrt(np.pi))

def b_fun(r, alpha):
	"""
	B(r) as defined in Wang and Holm, J. Chem. Phys. 115, 6351 (2001)
	"""

	return (1./r**3) * ( erfc(alpha*r) + ((2*alpha*r/np.sqrt(np.pi)) * np.exp(-1.*(alpha**2)*(r**2))) )

def c_fun(r, alpha):
	"""
	C(r) as defined in Wang and Holm, J. Chem. Phys. 115, 6351 (2001)
	"""

	return (1./r**5) * ( (3.*erfc(alpha*r)) + ((2*alpha*r/np.sqrt(np.pi)) * (3. + 2.*(alpha**2)*(r**2)) * np.exp(-1.*(alpha**2)*(r**2))) )

def real_space_sum(r_ij,
	u,
	v,
	lattice_dims,
	ewald_factor,
	n_truncate,
	self_int_flag
):
	"""
	calculates the real-space term of the ewald summation of the dipolar interaction

	args:
		r_ij: displacement vector in [Ang]
		u: first field axis (0, 1, 2 --> corresponding to x,y,z)
		v: second field axis (0, 1, 2 --> corresponding to x,y,z)
		lattice_dims: dimensions of full lattice (not just single unit cell) in [Ang]
		ewald_factor: ewald factor in (Ang^-1) that controls how quickly the sums converge
		n_truncate: integer number of terms to use in the summation truncation
		self_int_flag: boolean to set whether you're calculating the self-interaction (skip divergent n=0 term)

	returns:
		real_space_term: real-space part of the Ewald sum
	"""

	ret = 0.

	for i in range(-n_truncate, n_truncate+1):
		for j in range(-n_truncate, n_truncate+1):
			for k in range(-n_truncate, n_truncate+1):

				# print(f"{self_int_flag}, {i}, {j}, {k}")


				# omit divergent i=j=k=0 term for r_ij = 0
				if self_int_flag and (i == 0) and (j == 0) and (k == 0):
					continue

				# create the ith,jth,kth image of dest spin
				n_vec = np.array([i, j, k]) * lattice_dims
				r_n = r_ij + n_vec
				r_n_mag = np.linalg.norm(r_n)

				term = r_n[u] * r_n[v] * c_fun(r_n_mag, ewald_factor)

				if u == v:
					term = term - b_fun(r_n_mag, ewald_factor)

				ret = ret + term

	return ret

def k_space_sum(r_ij,
	u,
	v,
	recip_lattice_dims,
	sample_vol,
	ewald_factor,
	n_truncate
):
	"""
	calculates the k-space term of the ewald summation of the dipolar interaction

	args:
		r_ij: displacement vector in [Ang]
		u: first field axis (0, 1, 2 --> corresponding to x,y,z)
		v: second field axis (0, 1, 2 --> corresponding to x,y,z)
		recip_lattice_dims: dimensions of full reciprocal lattice (not just single unit cell) in [Ang]
		sample_vol: sample volume in (Ang^3)
		ewald_factor: ewald factor in (Ang^-1) that controls how quickly the sums converge
		n_truncate: integer number of terms to use in the summation truncation

	returns:
		k_space_term: fourier-space part of the Ewald sum
	"""

	ret = 0.

	for i in range(-n_truncate, n_truncate+1):
		for j in range(-n_truncate, n_truncate+1):
			for k in range(-n_truncate, n_truncate+1):

				if i == 0 and j == 0 and k == 0:
					continue

				k_vec = np.array([i, j, k]) * recip_lattice_dims
				k_mag = np.linalg.norm(k_vec)

				term = -1. * np.exp(-1.*(k_mag**2)/(4.*ewald_factor**2)) * (k_vec[u] * k_vec[v]) * np.cos(np.dot(k_vec, r_ij)) / (k_mag**2)
				
				ret = ret + term

	return (4. * np.pi / sample_vol) * ret

def ewald_sum(r_ij,
	u,
	v,
	lattice_dims,
	recip_lattice_dims,
	sample_vol,
	ewald_factor,
	n_truncate_r,
	n_truncate_k,
	self_int_flag
):
	"""
	calculates the effective dipolar interaction between two spins using ewald summation

	args:
		r_ij: displacement vector in [Ang]
		u: first field axis (0, 1, 2 --> corresponding to x,y,z)
		v: second field axis (0, 1, 2 --> corresponding to x,y,z)
		lattice_dims: dimensions of full lattice (not just single unit cell) in [Ang]
		recip_lattice_dims: dimensions of full reciprocal lattice (not just single unit cell) in [Ang]
		sample_vol: sample volume in (Ang^3)
		ewald_factor: ewald factor in (Ang^-1) that controls how quickly the sums converge
		n_truncate_r: integer number of terms to use in the real-space summation truncation
		n_truncate_k: integer number of terms to use in the real-space summation truncation
		self_int_flag: boolean to set whether you're calculating the self-interaction (skip divergent n=0 term)

	returns:
		dipolar_int: effective dipolar interaction between spins i,j in (Ang^-3)
	"""

	real_space_term = real_space_sum(r_ij=r_ij,
										u=u,
										v=v,
										lattice_dims=lattice_dims,
										ewald_factor=ewald_factor,
										n_truncate=n_truncate_r,
										self_int_flag=self_int_flag)

	k_space_term = k_space_sum(r_ij=r_ij,
								u=u,
								v=v,
								recip_lattice_dims=recip_lattice_dims,
								sample_vol=sample_vol,
								ewald_factor=ewald_factor,
								n_truncate=n_truncate_k)


	dipolar_int = real_space_term + k_space_term

	if self_int_flag:
		dipolar_int = dipolar_int + self_term(ewald_factor=ewald_factor)

	return dipolar_int

def calculate_dipolar_arr(pos_arr,
	lattice_dims,
	tol=TOL_DEFAULT
):
	"""
	calculates the dipolar interaction between each spin

	args:
		pos_arr: (n x 3) array of spin locations [Ang]
		lattice_dims: dimensions of full lattice (not just single unit cell) in [Ang]
		tol: tolerance to use for terminating Ewald summation

	returns:
		dipolar_arr: (3 x 3 x n x n) array of dipolar interactions between spins in (G)
					dipolar_arr[u, v, i, j] = L_{ij}^{uv}
	"""

	n_spins = pos_arr.shape[0]

	# sample volume
	sample_vol = np.prod(lattice_dims)

	# k-space vectors for creating image spins
	recip_lattice_dims = 2. * np.pi / lattice_dims

	# Ewald factor to make each part of the sum converge approximately equally quickly
	ewald_factor = 2. * np.sqrt(np.pi) / np.amax(lattice_dims)

	# number of terms to use in the sum truncation
	n_truncate_r = int(np.ceil( np.sqrt(-1. * np.log(tol)) / (ewald_factor * lattice_dims[0]) ))
	n_truncate_k = int(np.ceil( (ewald_factor * lattice_dims[0]) * np.sqrt(-1. * np.log(tol)) / (np.pi) ))

	dipolar_arr = np.zeros((3, 3, n_spins, n_spins))

	# cw = ConsoleWriter()
	# cw.init_prog_loop(n_spins*n_spins)

	# loop over each spin pair
	for u in range(3):
		for v in range(3):
			for i in range(n_spins):
				for j in range(n_spins):

					# cw.update_prog_loop("complete...")

					# matrix is symmetric--only calculate upper-triangle
					if j < i: 
						continue

					# displacement vector
					r_ij = pos_arr[j] - pos_arr[i]

					# self-interaction
					self_int_flag = (i == j)

					# calculate dipolar interaction between spins i and j
					dipolar_term = ewald_sum(r_ij=r_ij,
												u=u,
												v=v,
												lattice_dims=lattice_dims,
												recip_lattice_dims=recip_lattice_dims,
												sample_vol=sample_vol,
												ewald_factor=ewald_factor,
												n_truncate_r=n_truncate_r,
												n_truncate_k=n_truncate_k,
												self_int_flag=self_int_flag)

					dipolar_arr[u][v][i][j] = dipolar_term
					if i != j:
						dipolar_arr[u][v][j][i] = dipolar_term

	# cw.close()

	return dipolar_arr

# import sys
# import time
# import datetime
# class ConsoleWriter:
# 	"""Object that will print display messages to console while over-writing previous message"""

	

# 	def __init__(self, t_update=1., timestamp_flag=True):

# 		self.n_chars = 0
# 		self.timestamp_flag = timestamp_flag
# 		self.n_loop = 0
# 		self.ind_cur = 0
# 		self.prog_percent = 0
# 		self.t_update = t_update

# 	def write(self, msg):
# 		"""Writes a message to the console while overwriting the previous message"""
# 		if self.timestamp_flag: 
# 			msg = "{}: {}".format( datetime.datetime.now().strftime("%H:%M:%S"), msg )
# 		sys.stdout.write("\r{}".format(" "*self.n_chars))
# 		sys.stdout.flush()
# 		sys.stdout.write("\r{}".format(msg))
# 		sys.stdout.flush()
# 		self.n_chars = len(msg)
# 	def display(self, msg): self.write(msg)

# 	def print(self, msg): 
# 		self.close()
# 		if self.timestamp_flag:
# 			msg = "{}: {}".format( datetime.datetime.now().strftime("%H:%M:%S"), msg )
# 		print("{}".format(msg))

# 	def close(self):
# 		"""Clears the current message"""
# 		sys.stdout.write("\r{}\r".format(" "*self.n_chars))
# 		sys.stdout.flush()
# 		self.n_chars = 0
# 	def clear(self): self.close()

# 	def init_prog_loop(self, n_loop):
# 		"""prepares console writer to loop over something and only print every 1%"""

# 		self.n_loop = n_loop
# 		self.ind_cur = 0
# 		self.prog_percent = 0
# 	def update_prog_loop(self, msg):
# 		"""writes a message every 1%"""

# 		self.ind_cur = self.ind_cur + 1

# 		new_prog_percent = int(1e2 * float(self.ind_cur) / float(self.n_loop))
# 		if new_prog_percent > self.prog_percent:
# 			self.prog_percent = new_prog_percent
# 			self.write(f"{self.prog_percent:02d}%: {msg}")

# 	def sleep(self, t_wait, t_update=1):
# 		"""waits for t_wait seconds while updating"""

# 		hours, minutes, seconds = self.seconds_to_hr_min_sec(t_wait)
# 		finish = datetime.datetime.now() + datetime.timedelta(seconds=t_wait)
# 		self.print(f"now waiting: {int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}")
# 		self.print(f"estimated finish: {finish.strftime('%H:%M:%S')}")

# 		start = time.time()
# 		now = time.time()

# 		while (now - start) < t_wait:
# 			delta = t_wait - (now - start)
# 			hours, minutes, seconds = self.seconds_to_hr_min_sec(delta)
# 			self.write(f"{int(hours):02d}:{int(minutes):02d}:{int(seconds):02d} remaining...")
# 			time.sleep(t_update)
# 			now = time.time()

# 		self.close()
# 	def wait(self, t_wait, t_update=1): self.sleep(t_wait=t_wait, t_update=t_update)

# 	def seconds_to_hr_min_sec(self, t):
# 		"""converts a time in seconds to hours, minutes, and seconds"""

# 		hours = t // (60*60)
# 		minutes = (t-(hours*60.*60.)) // 60
# 		seconds = t-(hours*60.*60.)-(minutes*60.)
# 		return hours, minutes, seconds




