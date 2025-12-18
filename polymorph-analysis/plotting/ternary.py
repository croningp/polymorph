import os
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import inspect

HERE_PATH = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
import sys
root_path = os.path.join(HERE_PATH, './')
sys.path.append(root_path)


import ternary_tools as ttools
import marker_tools as mtools
import data_tools as dtools


DEFAULT_SOLVENT_INDICES = [0,1,2]

def plot_percentages(reactions, results, legend=True, xy_indices=DEFAULT_SOLVENT_INDICES, 
    config=None, label_points=False, cmap='jet',n = 5, ax=None, s = 100):
    # reactions = ttools.normalise_to_one(reactions.copy())

    reactions /= 1.5
    if ax is None:
        ax = ttools.setup_axis(xy_indices, config)

    markers = mtools.get_all_marker_sections(results)
    points = ttools.project_points(reactions.T).T

    colors = [plt.get_cmap(cmap)(i) for i in np.linspace(0,1, n, endpoint=True)]
    
    for idx, (point, marker) in enumerate(zip(points, markers)):
        for section, color in zip(marker, colors):
            ax.scatter(*point, marker=section, color=color, edgecolor='k', s=s)
        if label_points:
            ax.annotate(text=str(idx), xy=point, ha='left', va='bottom',xytext=(5, 5), textcoords='offset pixels')
    if config: 
        if legend:
            legend_elements =  [Patch(facecolor=color, edgecolor='k')  for color in colors]
            if config['simulation'] is not False:
                labels = config['simulation'].keys()
            else:
                labels = config['detectors']['specific']['thing_classes']
            legend = ax.legend(legend_elements, labels, loc=2)    
            ax.add_artist(legend)
    return ax

def plot_experiment(dataset, generations = None, config=None, label_points=False,
             ax=None, s = 100, solvent_indices = DEFAULT_SOLVENT_INDICES):

    if ax is None:
        ax = ttools.setup_axis(config=config, solvent_indices=solvent_indices)

    generations = dtools.get_generations(dataset, generations)
    for idx, (gen_name, reactions) in enumerate(dataset.items()):
        if idx in generations:
            reactions = dtools.unpack_generation(reactions, config)
            points = ttools.project_points(reactions.T).T
            ax.scatter(*points.T, edgecolor='k', label=gen_name, s = s)
            if label_points:
                ax = ttools.index_points(ax, points)
        else:
            ax.scatter([], [])
    plt.legend()
    return ax

def main(root_dir, generations, plot_scores=False):

    configfile = os.path.join(root_dir, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    datasetfile = os.path.join(root_dir, 'dataset.json')
    input_dataset = json.load(open(datasetfile, 'r'))

    scores_path = os.path.join(root_dir, 'results.json')
    scores_dataset = json.load(open(scores_path, 'r'))

    results = dtools.unpack_experiment(scores_dataset, generations)
    reactions = dtools.unpack_experiment(input_dataset, generations)[:results.shape[0]]

    if not plot_scores:
        ax = plot_experiment(input_dataset, generations)
    else:
        ax = plot_percentages(reactions, results, legend=True, 
                config=config, cmap='jet', ax=None, s=100)
    return ax

if __name__ == '__main__':

    import argparse
    parser = argparse.ArgumentParser()

    parser.add_argument( 
        "-r", "--root", required=True, 
        help="path to experiment root directory")
    parser.add_argument( 
        "-g", "--generations", default=None, nargs='+', type=int,
        help="generations to plot. Default is to plot all.")
    parser.add_argument( 
        "-s", "--scores", default=False, action='store_true',
        help="generations to plot. Default is to plot all.")        
    args = parser.parse_args()

    main(args.root, args.generations)
    plt.show()
