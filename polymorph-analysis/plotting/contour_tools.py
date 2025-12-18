import os
import numpy as np
import json
import matplotlib.pyplot as plt
from itertools import combinations
from scipy.stats import multivariate_normal
from sklearn.preprocessing import minmax_scale


np.set_printoptions(precision=2, suppress=True)


def create_figure(rows=1, cols=1, figsize=(8,12), solvent_indices=None, 
        config=None, solvent_min=None, solvent_const=None,
        show_outline=True, show_min=True, show_max=True):

    n_plots = rows*cols
    if solvent_indices is None:
        solvent_indices = [DEFAULT_SOLVENT_INDICES]*n_plots
    
    if solvent_min is None:
        solvent_min = [DEFAULT_SOLVENT_MIN]*n_plots
    if solvent_const is None:
        solvent_const = [DEFAULT_SOLVENT_CONST]*n_plots
 
    fig, axs = plt.subplots(rows, cols, figsize=figsize)

    for idx, ax in enumerate(fig.axes):
        if idx < len(solvent_indices):
            ax = setup_axis(solvent_indices[idx], 
                                config=config, 
                                ax=ax, 
                                solvent_min=solvent_min[idx],
                                solvent_const=solvent_const[idx], 
                                show_min=show_min,
                                show_outline=show_outline,
                                show_max=show_max)
        else:
            ax.axis("off") # no data so hide

    return fig, axs
