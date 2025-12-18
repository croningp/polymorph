import os
import numpy as np
import json
import matplotlib.pyplot as plt
from itertools import combinations
from scipy.stats import multivariate_normal
from sklearn.preprocessing import minmax_scale


np.set_printoptions(precision=2, suppress=True)

DEFAULT_POLYMORPH_INDEX = 0
DEFAULT_PLOT_TYPE = 'mean'
DEFAULT_SOLVENT_INDICES = [0,1,2]
DEFAULT_SOLVENT_CONST = 0
DEFAULT_SOLVENT_MIN = 0
DEFAULT_RESOLUTION =10
DEFAULT_XYZ_LABELS = 'xyz'


LABEL_OFFSETS = np.array([[-0.02,0.02], 
                          [-0.02,-0.02],   
                          [0.02,0.02]])  

LABEL_ROTATIONS = [60,0,-60]
LABEL_ALIGNMENTS = ['top', 'bottom', 'top']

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

def setup_axis(solvent_indices=DEFAULT_SOLVENT_INDICES,config=None, ax=None, 
                solvent_min=DEFAULT_SOLVENT_MIN, solvent_const=DEFAULT_SOLVENT_CONST, 
                show_min = True, show_max = True, show_outline= True):
    # generates an axis that looks nice to draw stuff 
    if ax is None:
        fig, ax = plt.subplots(1,1,figsize=(5,5))
    
    min_val = solvent_min
    max_val = 1-solvent_const-min_val*2
    verts_cart = minmax_scale(np.eye(3), (min_val, max_val)) # cartesian xy of vertices
    verts = project_points(verts_cart).T # ternary xy of vertices [x=1,y=1,z=1]
    lines =  np.array(list(combinations(verts, 2))) # lines border of plot [y=0->y=1, x=1->x=0, z->x]
    lines[0], lines[2] = lines[2], lines[0].copy()
    labels_positions = np.mean(lines, axis=1) # [x,y,z]
    
    xyz_labels = get_xyz_labels(solvent_indices, config) # 'xyz', or determined by config and indices
    if show_outline:
        ax = add_outline(ax, lines) # draw line border of plot
    if show_max:
        ax = add_max_labels(ax, verts=verts, xyz_labels=xyz_labels, max_val=max_val)
    if show_min:
        ax = add_min_labels(ax, labels_positions, xyz_labels=xyz_labels, min_val=min_val)

    # settings to clean up figure
    ax.axis('equal')
    for axis in 'xy':
        eval(f'ax.get_{axis}axis().set_ticks([])')
    for loc in ['top', 'bottom', 'left', 'right']:
        ax.spines[loc].set_visible(False)
    plt.tight_layout()
    return ax

def normalise_to_one(data):
    return (data-data.min())/(data.max()-data.min())
     
def add_outline(ax, lines):
    # draws the triangle
    for line in lines:
        ax.plot(*line.T, c='k')
    return ax

def add_min_labels(ax, labels_positions, xyz_labels=DEFAULT_XYZ_LABELS, min_val=0):
    for pos, label, ro, os in zip(labels_positions, xyz_labels, LABEL_ROTATIONS, LABEL_OFFSETS):
        ax.annotate(f'{label}={min_val}', xy=pos+os, rotation=ro, ha='center', va='center')
    return ax

def add_max_labels(ax, verts, xyz_labels=DEFAULT_XYZ_LABELS, max_val=1):
    for vert, label, va in zip(verts, xyz_labels, LABEL_ALIGNMENTS):
        ax.annotate(f'{label}={round(max_val,2)}', xy=vert, va=va, ha='center')
    return ax

def index_points(ax, points):
    # give each point a number based its position in the array
    for idx, point in enumerate(points):
        ax.annotate(f' -{idx}', xy = point, ha='left', va='center')
    return ax

def get_xyz_labels(label_indices=DEFAULT_SOLVENT_INDICES,config=None):
    xyz_labels = DEFAULT_XYZ_LABELS
    if config is not None:
        all_solvents = np.array(config['experiment']['solvents'])
        xyz_labels = all_solvents[label_indices]
    return xyz_labels

def calc_figshape(n_plots):
    rows = ((n_plots-1) // 3)+1
    cols = 3
    return rows, cols

def project_points(points):
    x = points[0] + points[1]/2.
    y = (np.sqrt(3)/2) * points[1]
    return np.array([x, y])                     
                     

def create_mesh(resolution=10):

    """
    returns numpy array ([[xs], [ys]])

    """

    points = np.empty((0, 2))
    X_linspace = np.linspace(0,1, resolution)
    for idx, x in enumerate(X_linspace):
        Y_linspace = np.linspace(0,1-x, resolution-idx)
        x_values = np.full(resolution-idx, x)
        new_points = np.array([x_values.T, Y_linspace.T]).T
        points = np.concatenate((points, new_points))

    return points.T

def plot_contour(Xs, Y, ax, norm_range=None, cmap='coolwarm'):

    Xs = project_points(Xs)

    ax.tricontour(*Xs, Y, levels=14, linewidths=0.5, linestyles='solid', colors='k')
    if norm_range is not None:
        normed = plt.Normalize(*norm_range)
        ax.tricontourf(*Xs, Y, levels=14, cmap=cmap, norm=normed)#, norm=norm) # contour colours
    else:
        ax.tricontourf(*Xs, Y, levels=14, cmap=cmap)#, norm=norm) # contour colours
    return ax
 

if __name__ == '__main__':
    fig, ax = create_figure(1,1, label_indices=[[0,1,2]], min_val=0.2, max_val=0.8)
    plt.show()