import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

from scipy.stats import multivariate_normal

import ternary_tools as ttools
import botorch_tools as btools
import data_tools as dtools

np.set_printoptions(precision=2, suppress=True)

DEFAULT_POLYMORPH_INDEX = 0
DEFAULT_PLOT_TYPE = 'likelihood'
DEFAULT_SOLVENT_INDICES = [0,1,2]
DEFAULT_SOLVENT_CONST = 0
DEFAULT_SOLVENT_MIN = 0
DEFAULT_RESOLUTION = 10

def plot_all(root_dir, generations, plot_type=DEFAULT_PLOT_TYPE):
    
    configfile = os.path.join(root_dir, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    datasetfile = os.path.join(root_dir, 'dataset.json')
    input_dataset = json.load(open(datasetfile, 'r'))

    scores_path = os.path.join(root_dir, 'results.json')
    scores_dataset = json.load(open(scores_path, 'r'))

    results = dtools.unpack_experiment(scores_dataset, generations=generations)
    reactions = dtools.unpack_experiment(input_dataset, generations=generations)[:results.shape[0]]
    print(results)
    fig, axes = ttools.create_figure(rows=2, cols=2, figsize=(9,9), config=config)
    mesh = btools.create_mesh(10, dimensions=3)
    print(mesh.shape)
    model =  btools.load_model_params(reactions, results, mesh, config)

    xy = ttools.project_points(mesh.T)
    polymorphs = config['detectors']['specific']['thing_classes']
    print(polymorphs)
    for idx, (ax, p) in enumerate(zip(fig.axes, polymorphs)):
        
        Z = model[plot_type][idx]
        ax.tricontourf(*xy, Z, levels=14, cmap='coolwarm')#, norm=plt.Normalize(0, 1))#, norm=norm) # contour colours
        ax.tricontour(*xy, Z, levels=14, linewidths=0.5, linestyles='solid', colors='k')
        cbar = plt.cm.ScalarMappable(cmap='coolwarm', norm=plt.Normalize(Z.min(), Z.max()))
        # cbar = plt.cm.ScalarMappable(cmap='coolwarm', norm=plt.Normalize(0, 1))
        ax.set_title(p)
        plt.colorbar(cbar, orientation='horizontal', ax=ax)
    return fig

def generate_predictions(root_dir, mesh):
    configfile = os.path.join(root_dir, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    # solvent3 = 1-mesh.sum(axis=0)
    # ratios = np.append(mesh, [solvent3], axis=0)
    results = np.empty((0, mesh.shape[1]))
    for k, poly in config['simulation'].items():
        max_conc = poly['saturation_scale']*multivariate_normal.pdf(mesh.T, mean=poly['mean'], cov=poly['cov'])
        saturation_ratio = 1/max_conc
        saturation_ratiologsq = np.log(saturation_ratio)**2
        barrier_const = (poly['interfacial_energy']**3)*poly['molar_volume']**2
        barrier_at_point = barrier_const/saturation_ratiologsq
        rate = poly['rate_constant']*np.exp(-barrier_at_point)*0.001

        results = np.append(results, [rate], axis=0)
    prediction = results / results.sum(axis=0)
    return prediction

def plot_error(root_dir, generations):
    configfile = os.path.join(root_dir, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    datasetfile = os.path.join(root_dir, 'dataset.json')
    input_dataset = json.load(open(datasetfile, 'r'))

    scores_path = os.path.join(root_dir, 'results.json')
    scores_dataset = json.load(open(scores_path, 'r'))

    results = dtools.unpack_experiment(scores_dataset, generations=generations)
    reactions = dtools.unpack_experiment(input_dataset, generations=generations)[:results.shape[0]]
    fig, axes = ttools.create_figure(rows=2, cols=2, figsize=(9,9), config=config)
    mesh = btools.create_mesh(5, dimensions=3)
    model =  btools.load_model_params(reactions, results, mesh, config)
    xy = ttools.project_points(mesh.T)
    predictions = generate_predictions(root_dir, mesh.T)
    for idx, (ax, p) in enumerate(zip(fig.axes, config['simulation'].keys())):
        Z = predictions[idx] - model['likelihood'][idx]
        ax.tricontourf(*xy, Z, levels=14, cmap='coolwarm')#, norm=norm) # contour colours
        ax.tricontour(*xy, Z, levels=14, linewidths=0.5, linestyles='solid', colors='k')
        cbar = plt.cm.ScalarMappable(cmap='coolwarm', norm=plt.Normalize(Z.min(), Z.max()))
        ax.set_title(p)
        plt.colorbar(cbar, orientation='horizontal', ax=ax)

def plot_surrogate(reactions=None, results=None, config=None, Z = None, plot_type=DEFAULT_PLOT_TYPE, points=None, model=None, 
                        polymorph_index=DEFAULT_POLYMORPH_INDEX, solvent_indices=DEFAULT_SOLVENT_INDICES, 
                        ax=None,resolution=10, solvent_min = DEFAULT_SOLVENT_MIN, solvent_const=DEFAULT_SOLVENT_CONST,
                        show_outline=True, show_min=True, show_max=True, norm_range = None):
    
    if ax is None:
        ax = ttools.setup_axis(solvent_indices, config=config,
                                solvent_min=solvent_min, solvent_const=solvent_const,
                                show_min=show_min, show_max=show_max, show_outline=show_outline)
    if points is None:
        points = btools.create_mesh(resolution, 3)

    # points = points[:,:3]
    if model is None:
        model = btools.load_model_params(reactions, results, points, config)
    if Z is None:
        Z = model[plot_type][polymorph_index]

    xy = ttools.project_points(points.T[solvent_indices])
    cmap = 'coolwarm'
    print(Z)
    # norm = cmap.BoundaryNorm([0,1], cmap.N)
    if norm_range is not None:
        normed = plt.Normalize(*norm_range)
        print(norm_range)
        print(normed)
        CS = ax.tricontourf(*xy, Z, levels=14, cmap=cmap, norm=normed)#, norm=norm) # contour colours
    #     # cbar = plt.cm.ScalarMappable(cmap='coolwarm', norm=plt.Normalize(Z.min(), Z.max()))

    # else:
    else:
        CS = ax.tricontourf(*xy, Z, levels=14, cmap=cmap, norm=None)#, norm=norm) # contour colours

    plt.colorbar(CS, ax=ax,orientation='horizontal', norm=normed)
    ax.tricontour(*xy, Z, levels=14, linewidths=0.5, linestyles='solid', colors='k')
    return ax, model


def plot_surrogate_slices(reactions, results, config, plot_type='mean',
            output_idx=0, slices= [0], label_indices=[0,1,2],
            show_outline=True, show_min=True, show_max=True):

    n_plots = len(slices)
    rows, cols = ttools.calc_figshape(n_plots)
    resolution= 10
    fig, axs = ttools.create_figure(rows, cols, label_indices=label_indices, slices=slices)
    for idx, s in enumerate(slices):
        ax = fig.axes[idx]
        plot_surrogate(reactions, results, config, plot_type='mean', points=None, model=None, 
                    output_idx=output_idx, ax=ax,resolution=resolution, d4_fraction=s, label_indices=label_indices[idx],
                    show_min=show_min, show_max=show_max, show_outline=show_outline)
                        
    return axs

def main(root_dir, generations, polymorph_index=DEFAULT_POLYMORPH_INDEX, 
            solvent_indices = DEFAULT_SOLVENT_INDICES, 
            solvent_const = DEFAULT_SOLVENT_CONST,
            solvent_min = DEFAULT_SOLVENT_MIN,
            plot_type=DEFAULT_PLOT_TYPE,
            show_min=True, show_max=True, show_outline=True):


    configfile = os.path.join(root_dir, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    datasetfile = os.path.join(root_dir, 'dataset.json')
    input_dataset = json.load(open(datasetfile, 'r'))

    scores_path = os.path.join(root_dir, 'results.json')
    scores_dataset = json.load(open(scores_path, 'r'))


    results = dtools.unpack_experiment(scores_dataset, generations=generations)
    reactions = dtools.unpack_experiment(input_dataset, generations=generations)[:results.shape[0]]

    ax = plot_surrogate(reactions, results, config, Z=None, plot_type=plot_type,
                    polymorph_index=polymorph_index, solvent_min=solvent_min, 
                    solvent_const=solvent_const, solvent_indices=solvent_indices,
                    show_outline=show_outline, show_max=show_max, show_min=show_min)

    return ax


def plot_generation(root_dir, generation=None, outputdir = None):
    configfile = os.path.join(root_dir, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    datasetfile = os.path.join(root_dir, 'dataset.json')
    input_dataset = json.load(open(datasetfile, 'r'))

    scores_path = os.path.join(root_dir, 'results.json')
    scores_dataset = json.load(open(scores_path, 'r'))

    if generation is not None:
        generation = range(generation)
    results = dtools.unpack_experiment(scores_dataset, generations=generation)
    reactions = dtools.unpack_experiment(input_dataset, generations=generation)[:results.shape[0]]
    resolution = 10
    all_solvent_indices = [[0,1,2], [1,3,2], [0,2,3], [3,1,0]]
    if outputdir is None:
        outputdir = os.path.basename(root_dir)
        gen_num = str(int(results.shape[0]/24)).zfill(2)
        outputdir = os.path.join(outputdir, f'gen_{gen_num}')
    if os.path.exists(outputdir):
        res = input("Output directory exists. Overwrite data? [Y/n] ")
        if res.lower() != 'y':
            sys.exit()
    os.makedirs(outputdir, exist_ok=True)
    polymorphs = config['detectors']['specific']['thing_classes']
    for polymorph_index, polymorph_name in enumerate(polymorphs):
        # if polymorph_name == 'ORP':
            for plot_type in ['likelihood', 'uncertainty']:
                for mc in [0.0]:#, 0.1,0.2]:
                    all_points = []
                    all_models = []
                    all_Zs = []
                    for idx, solvent_indices in enumerate(all_solvent_indices):
                        points = btools.create_mesh(resolution, 4)
                        model = btools.load_model_params(reactions[:,:4], results, points, config)

                        Z = -model[plot_type][polymorph_index]
                        all_points.append(points)
                        all_models.append(model)
                        all_Zs.append(Z)

                    all_Zs = np.array(all_Zs)
                    norm_range = (-all_Zs.max(), -all_Zs.min())
                    norm_range = None
                    fig, ax = ttools.create_figure(2,2, solvent_indices=all_solvent_indices, config=config,
                                                solvent_min=[mc]*4, solvent_const=[mc]*4,
                                                show_min=False, show_max=True, show_outline=True)


                    for idx, ax in enumerate(fig.axes):
                        if idx < all_Zs.shape[0]:
                            print(idx, all_Zs.shape)
                            ax = plot_surrogate(Z = all_Zs[idx], model=all_models[idx], points=all_points[idx], ax=ax,
                                        solvent_indices=all_solvent_indices[idx], norm_range=norm_range, plot_type=plot_type)
                    polymorph = config['detectors']['specific']['thing_classes'][polymorph_index]
                    dst = f'./{outputdir}/{polymorph}-{plot_type}-layer{mc}.svg'
                    print(f'Saving Figure: {dst}')
                    plt.savefig(dst,bbox_inches='tight',pad_inches=0, transparent=True)
                    plt.close('all')
                
if __name__ == '__main__':

    import argparse
    parser = argparse.ArgumentParser()

    ## This nonsense will be tidied up at some point ##

    parser.add_argument( 
        "-r", "--root", required=True, 
        help="path to experiment root directory")
    parser.add_argument( 
        "-g", "--generation", default=None, type=int,
        help="generations to plot. Default is to plot all.")
    parser.add_argument( 
        "-p", "--polymorph_index", default=DEFAULT_POLYMORPH_INDEX, type=int,
        help="results index to plot")  
    parser.add_argument( 
        "-s", "--solvent_indices", nargs='+', default=DEFAULT_SOLVENT_INDICES, type=int,
        help="results index to plot")       
    parser.add_argument( 
        "-c", "--solvent_const", default=DEFAULT_SOLVENT_CONST, type=float,
        help="sum of solvents don't go above this value")  
    parser.add_argument( 
        "-m", "--solvent_min", default=DEFAULT_SOLVENT_MIN, type=float,
        help="minimum value to any solvent")  
    parser.add_argument( 
        "-t", "--plot_type", default=DEFAULT_PLOT_TYPE, type=str,
        help="uncertainty or mean")  

    parser.add_argument( 
        "-l", "--outline", default=True, action='store_false',
        help="uncertainty or mean")  
    parser.add_argument( 
        "-l1", "--min_label", default=True, action='store_false',
        help="uncertainty or mean")  
    parser.add_argument( 
        "-l2", "--max_label", default=True, action='store_false',
        help="uncertainty or mean")  
    parser.add_argument(
        "-o", "--output", default=None,
        help="uncertainty or mean")  

    args = parser.parse_args()

    # plot_generation(args.root, args.generation)
    # fig = plot_all(args.root, range(int(args.generation)), 'likelihood')
    # plt.show()
    # main(args.root,
    #         args.generation, 
    #         args.polymorph_index,
    #         solvent_indices= args.solvent_indices, 
    #         solvent_const = args.solvent_const,
    #         solvent_min = args.solvent_min,
    #         plot_type = args.plot_type,
    #         show_outline=args.outline,
    #         show_min=args.min_label,
    #         show_max=args.max_label
    #         )

    # for idx, solvent_indices in enumerate([[0,2,1], [0,3,2],[0,1,3], [1,2,3]]):
        
        
    #     main(args.root,
    #             args.generations, 
    #             args.polymorph_index,
    #             solvent_indices= solvent_indices, 
    #             solvent_const = args.solvent_const,
    #             solvent_min = args.solvent_min,
    #             plot_type = args.plot_type,
    #             show_outline=args.outline,
    #             show_min=args.min_label,
    #             show_max=args.max_label
    #             )
    #     dst = f'{args.plot_type}-p({args.polymorph_index})-s({solvent_indices})-c({args.solvent_const}).svg'
    #     plt.savefig(dst, transparent=True)

    configfile = os.path.join(args.root, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    datasetfile = os.path.join(args.root, 'dataset.json')
    input_dataset = json.load(open(datasetfile, 'r'))

    scores_path = os.path.join(args.root, 'results.json')
    scores_dataset = json.load(open(scores_path, 'r'))


    results = dtools.unpack_experiment(scores_dataset, generations=range(7))
    reactions = dtools.unpack_experiment(input_dataset, generations=range(7))[:results.shape[0]]
    resolution = 10
    all_solvent_indices = [[0,1,2], [1,3,2], [0,2,3], [3,1,0]]

    outputdir = args.output
    if outputdir is None:
        outputdir = os.path.basename(args.root)
    os.makedirs(outputdir, exist_ok=True)
    polymorphs = config['detectors']['specific']['thing_classes']
    for polymorph_index, polymorph_name in enumerate(polymorphs):
        for plot_type in ['likelihood', 'uncertainty']:
            for mc in [0.0, 0.1, 0.2]:
                all_points = []
                all_models = []
                all_Zs = []
                for idx, solvent_indices in enumerate(all_solvent_indices):
                    points = btools.create_mesh_4d(resolution, solvent_indices,solvent_min=mc, solvent_const=mc)

                    model = btools.load_model_params(reactions, results, points, config)
                    # points = np.append(points, [[0,0,0,0]], axis=0)
                    # points = np.append(points, [[0,0,0,0]], axis=0)
                    Z = model[plot_type][polymorph_index]

                    # Z = np.append(Z, 0)
                    # Z = np.append(Z, 1)
                    all_points.append(points)
                    all_models.append(model)
                    all_Zs.append(Z)

                all_Zs = np.array(all_Zs)
                norm_range = (all_Zs.min(), all_Zs.max())
                # norm_range = None
                fig, ax = ttools.create_figure(2,2, solvent_indices=all_solvent_indices, config=config,
                                            solvent_min=[mc]*4, solvent_const=[mc]*4,
                                            show_min=args.min_label, show_max=args.max_label, show_outline=args.outline)
                outer = config["experiment"]["solvents"][3]
                left = config["experiment"]["solvents"][2]
                right = config["experiment"]["solvents"][1]
                bottom = config["experiment"]["solvents"][0]
                # fig.suptitle(f'outer: {outer}, left: {left}, right: {right}, bottom: {bottom}')

                for idx, ax in enumerate(fig.axes):
                    if idx < all_Zs.shape[1]:
                        print(norm_range)
                        plot_surrogate(Z = all_Zs[idx], model=all_models[idx], points=all_points[idx], ax=ax,
                                    solvent_indices=all_solvent_indices[idx], norm_range=norm_range, plot_type=plot_type)
                    
                print('saving fig')
                polymorph = config['detectors']['specific']['thing_classes'][polymorph_index]
                dst = f'./{outputdir}/{polymorph}-{plot_type}-layer{mc}-gen{int(results.shape[0]/24)}.svg'
                plt.savefig(dst,bbox_inches='tight',pad_inches=0, transparent=True)
                plt.savefig(dst.replace('svg', 'png'),bbox_inches='tight',pad_inches=0, transparent=True)
                plt.close('all')