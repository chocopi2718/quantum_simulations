"""
plotting methods for simulations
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
from matplotlib import pyplot as plt
import matplotlib as mpl

def plot_thermal_average_vs_field(
	fig,
	ax,
	x,
	y,
	cval,
	**kwargs
):
	"""
	plots the expectation value of an operator for several states over a given magnetic field range

	args:
		fig: pyplot figure
		ax: pyplot axis
		x: n_fields-length array of field values
		y: (n_fields x n_states) array of expectation values
		cval: array of color values
	"""

	ax.tick_params(axis="both", labelsize=kwargs.get("axis_ticklabel_fontsize", 14))

	n_states = y.shape[0]

	cval = cval * 1e3
	vmin, vmax = np.amin(cval), np.amax(cval)
	cmap = plt.get_cmap(kwargs.get("cmap", "turbo"))
	norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
	color_list = [cmap(norm(i)) for i in cval]

	cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
						ax=ax, 
						orientation="vertical")
	cbar_label = kwargs.get("cbar_label", r"$T$ (mK)")
	cbar_label_fontsize = kwargs.get("cbar_label_fontsize", 14)
	cbar.set_label(cbar_label, size=cbar_label_fontsize)


	line_opt = {
		"linewidth": kwargs.get("linewidth", 1.25),
		"marker": kwargs.get("marker", None),
		"markersize": kwargs.get("markersize", 2)
	}

	for i in range(n_states):
		ax.plot(x, y[i, :],
			color=color_list[i],
			**line_opt
		)


	
def plot_expectation_values_vs_field(
	fig,
	ax,
	x,
	y,
	yerr=None,
	**kwargs
):
	"""
	plots the expectation value of an operator for several states over a given magnetic field range

	args:
		fig: pyplot figure
		ax: pyplot axis
		x: n_fields-length array of field values
		y: (n_states x n_fields) array of expectation values
		yerr: (n_states x n_fields) array of standard deviations
	"""

	ax.tick_params(axis="both", labelsize=kwargs.get("axis_ticklabel_fontsize", 14))

	n_states = y.shape[0]

	cmap = plt.get_cmap(kwargs.get("cmap", "turbo"))
	color_list = [cmap(x) for x in np.linspace(0, 1, n_states)]

	line_opt = {
		"linewidth": kwargs.get("linewidth", 1.5),
		"marker": kwargs.get("marker", None),
		"markersize": kwargs.get("markersize", 2)
	}

	for i in range(n_states):
		ax.plot(x, y[i, :],
			color=color_list[i],
			**line_opt
		)


	if not yerr is None:
		fill_opt = {
			"alpha": kwargs.get("alpha", 0.1)
		}

	for i in range(n_states):
		ax.fill_between(x, y[i, :] - yerr[i, :], y[i, :] + yerr[i, :],
			color=color_list[i],
			**fill_opt
		)

def plot_expectation_values(
	fig,
	ax,
	expect_arr,
	var_arr=None,
	**kwargs
):
	"""
	plots the expectation values of an operator

	args:
		fig: pyplot figure instance
		ax: pyplot axis instance
		expect_arr: array of expectation values to plot
	"""

	# var_arr = None

	n_curves = expect_arr.shape[0]

	axis_label_fontsize = kwargs.get("axis_label_fontsize", 18)
	axis_ticklabel_fontsize = kwargs.get("axis_ticklabel_fontsize", 14)
	ax.set_xlabel(r"# state", fontsize=axis_label_fontsize)
	ax.tick_params(axis="both", labelsize=axis_ticklabel_fontsize)

	ax.set_xticks(np.arange(n_curves))


	cmap = plt.get_cmap(kwargs.get("cmap", "turbo"))
	color_list = [cmap(x) for x in np.linspace(0, 1, n_curves)]

	scatter_opt = {
		"marker": kwargs.get("marker", "o"),
		"s": kwargs.get("markersize", 48),
		"edgecolors": kwargs.get("edgecolors", "black"),
		"linewidths": kwargs.get("linewidth", 1)
	}

	ax.scatter(np.arange(n_curves), expect_arr, c=color_list, **scatter_opt)

	errorbar_opt = {
		"capsize": kwargs.get("capsize", 3)
	}

	if not var_arr is None:
		for i in range(n_curves):
			ax.errorbar(i, expect_arr[i], yerr=np.sqrt(var_arr[i]), fmt='none', ecolor=color_list[i], capsize=3)

	ylim_thresh = 0.02
	if abs(np.amax(expect_arr) - np.amin(expect_arr)) < ylim_thresh and np.amax(np.sqrt(var_arr)) < ylim_thresh:
		center = (np.amax(expect_arr) + np.amin(expect_arr)) / 2.
		ax.set_ylim((center - ylim_thresh/2., center + ylim_thresh/2.))

def plot_energy_level_diagram(
	fig,
	ax,
	levels,
	**kwargs
):
	"""
	plots an energy level diagram

	args:
		fig: pyplot figure instance
		ax: pyplot axis instance
		levels: array of energy levels in [K]
		labels: optional list of labels for the levels
	"""

	n_levels = levels.shape[0]

	# if no labels supplied, use blank ones
	label_list = kwargs.get("label_list", None)
	if label_list is None:
		label_list = ["" for x in range(n_levels)]

	color = kwargs.get("color", "black")
	color_list = kwargs.get("color_list", None)
	if color_list is None:
		cmap = plt.get_cmap(kwargs.get("cmap", "turbo"))
		color_list = [cmap(x) for x in np.linspace(0, 1, n_levels)]
		# color_list = [color for x in range(n_levels)]

	x_arr = np.array([-1, 1])
	y_arr = np.ones(2)

	plot_opt = {}

	for i in range(n_levels):
		ax.plot(x_arr, levels[i]*y_arr,
				color=color_list[i],
				**plot_opt)

	ax.set_xlim((-2, 2))
	ax.set_xticks([])
	ax.set_xticklabels([])

	axis_label_fontsize = kwargs.get("axis_label_fontsize", 18)
	axis_ticklabel_fontsize = kwargs.get("axis_ticklabel_fontsize", 14)
	ax.set_ylabel(r"$E$ (K)", fontsize=axis_label_fontsize)
	ax.tick_params(axis="both", labelsize=axis_ticklabel_fontsize)

	ylim_thresh = 0.02
	if abs(np.amax(levels) - np.amin(levels)) < ylim_thresh:
		center = (np.amax(levels) + np.amin(levels)) / 2.
		ax.set_ylim((center - ylim_thresh/2., center + ylim_thresh/2.))



