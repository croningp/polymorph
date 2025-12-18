
from logging import root
import os
import json
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import multivariate_normal


import inspect

HERE_PATH = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
import sys
root_path = os.path.join(HERE_PATH, '..')
sys.path.append(root_path)

from plotting import ternary_tools


def draw(root_dir, rows=2, cols=2):

    configfile = os.path.join(root_dir, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    mesh = ternary_tools.create_mesh()
    prediction = generate_predictions(root_dir, mesh)

    fig, axs = ternary_tools.create_figure(rows=2, cols=2,config=config)
    labels = list(config['simulation'].keys())
    print("Beginning to plot theory")

    for ax, l, pred in zip(fig.axes, labels, prediction):
        ax = ternary_tools.plot_contour(mesh, pred, ax)
        ax.annotate(l, (0.475, 1))
        cbar = plt.cm.ScalarMappable(cmap='coolwarm', norm=plt.Normalize(pred.min(), pred.max()))
        plt.colorbar(cbar, orientation='horizontal', ax=ax)
    outpath = os.path.join(root_dir, 'plots', 'prediction.svg')
    plt.savefig(outpath)


def generate_predictions(root_dir, mesh):
    configfile = os.path.join(root_dir, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    solvent3 = 1-mesh.sum(axis=0)
    ratios = np.append(mesh, [solvent3], axis=0)

    results = np.empty((0, ratios.shape[1]))
    for k, poly in config['simulation'].items():
        max_conc = poly['saturation_scale']*multivariate_normal.pdf(ratios.T, mean=poly['mean'], cov=poly['cov'])
        saturation_ratio = 1/max_conc
        saturation_ratiologsq = np.log(saturation_ratio)**2
        barrier_const = (poly['interfacial_energy']**3)*poly['molar_volume']**2
        barrier_at_point = barrier_const/saturation_ratiologsq
        rate = poly['rate_constant']*np.exp(-barrier_at_point)*0.001

        results = np.append(results, [rate], axis=0)
    prediction = results / results.sum(axis=0)
    return prediction

def draw_error(root_dir, rows=2, cols=2):
    configfile = os.path.join(root_dir, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    mesh = ternary_tools.create_mesh()
    prediction = generate_predictions(root_dir, mesh)

    fig, axs = ternary_tools.create_figure(rows=2, cols=2,config=config)
    labels = list(config['simulation'].keys())

print("Beginning to plot theory")

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('-r', '--root_dir', help="config file")
    
    args = parser.parse_args()

    draw(args.root_dir)

