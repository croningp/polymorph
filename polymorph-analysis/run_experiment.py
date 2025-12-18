import os
import sys
import json
import glob
import numpy as np
import shutil

from experiment.initialise_experiment import init_exp
from experiment.get_next_generation import create_generation
from experiment.simulate_generation import simulate_generation
from experiment.experiment import Experiment
# from experiment.detect_experiment import detect_generation
from experiment.score_generation import score_generation

import matplotlib.pyplot as plt
from plotting import ternary, surrogate_ternary


import plotting.data_tools as dtools

def reset_generation(directory_path):
    deletelist = [i for i in glob.glob(directory_path+'/*/*') if not 'experiment.json' in i]
    for item in deletelist:
        if os.path.isdir(item):
            shutil.rmtree(item)
        elif os.path.isfile(item):
            os.remove(item)

def get_current_generation(root_dir):
    # determine current generation
    datasetfile = os.path.join(root_dir, 'dataset.json')
    dataset = json.load(open(datasetfile, 'r'))

    gen_directories = sorted([i for i in os.listdir(root_dir) if i.isnumeric()])
    assert len(list(dataset.keys())) == len(gen_directories), "number of generations in dataset dict should equal number of generation directories"
    generation_dir = gen_directories[-1]
    return generation_dir

def check_if_acquisition_required(root_dir):

    # check if data for most recent generation already exists.

    gen_dir = get_current_generation(root_dir)
    configfile = os.path.join(root_dir, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    generation_dir = os.path.join(root_dir, gen_dir)
    num_imgs = len(glob.glob(f'{generation_dir}/*/*.jpg'))
    target_num_imgs = config['experiment']['gen_size']*(config['experiment']['repeats']+1)
    
    # default assumes no images have been taken so data acquisition is required
    required = True
    # if all images have been taken, no acquisition is required
    if num_imgs == target_num_imgs:
        required = False
    # if some but not all images have been taken things get tricky.
    elif 0 < num_imgs < target_num_imgs:
        # Either quit the program (and fix manually) or delete the partial dataset automatically.
        action = input('WARNING: Dataset incomplete. Erase images and restart? [Y/n] ')
        if action.lower() != 'y': 
            print("Cannot continue. Exiting.")
            sys.exit()
        reset_generation(generation_dir)
    return required

def acquire_data(root_dir):

    # Run crystallisations and acquire images

    gen_dir = get_current_generation(root_dir)
    required = check_if_acquisition_required(root_dir)

    if required:
        print("Acquiring data...")
        configfile = os.path.join(root_dir, 'exp_config.json')
        config = json.load(open(configfile, 'r'))
        if config['simulation'] is not None:
            simulate_generation(root_dir, int(gen_dir))
        else:
            generation_dir = os.path.join(root_dir, gen_dir)
            Experiment(generation_dir).run()

def analyse_data(root_dir):

    # obtain polymorph scores from images for each reaction 

    gen_dir = get_current_generation(root_dir)
    generation_dir = os.path.join(root_dir, gen_dir)
    configfile = os.path.join(root_dir, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    # determine if images neefd to be detected
    num_gen_dets = len(glob.glob(f'{generation_dir}/*/general-detections.json'))
    num_spe_dets = len(glob.glob(f'{generation_dir}/*/specific-detections.json'))
    target_n = config['experiment']['gen_size'] * 2
    if num_gen_dets + num_spe_dets != target_n:
        if config['simulation']:
            # print("Re-simulating experiments...")
            simulate_generation(root_dir, int(gen_dir))
            pass
        else:
            print("Detecting images...")
            detect_generation(root_dir, int(gen_dir))

    # determine if scores need to be calculated
    num_scores_paths = len(glob.glob(f'{gen_dir}/*/specific-detections.json'))
    if num_scores_paths == config['experiment']['gen_size']:
        print("Calculating scores...")
        score_generation(root_dir, int(gen_dir))

def update_polymorphs(root_dir):

    # update list of known polymorphs in config file

    configfile = os.path.join(root_dir, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    scorespath = os.path.join(root_dir, 'results.json')
    scoresdata = json.load(open(scorespath, 'r'))

    detected_polymorphs = config['detectors']['specific']['thing_classes'] # start with known classes
    for gendata in scoresdata.values(): # search all generations
        for rxndata in gendata.values(): # search all reactions
            for polymorph in rxndata.keys(): # search all detections
                if polymorph not in detected_polymorphs:
                    detected_polymorphs.append(polymorph)  # add to known classes
    config['detectors']['specific']['thing_classes'] = detected_polymorphs
    json.dump(config, open(configfile, 'w'), indent=1)

def plot_data(root_dir):

    configfile = os.path.join(root_dir, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    gen_dir = get_current_generation(root_dir)

    #plot scores
    plot_dir = os.path.join(root_dir, 'plots', 'scores')
    os.makedirs(plot_dir, exist_ok=True)
    ax = ternary.main(root_dir, range(int(gen_dir)), True)
    plot_path = os.path.join(plot_dir, f'{gen_dir}.svg')
    plt.savefig(plot_path)
    plt.clf()

    #plot likelihoods
    plot_dir = os.path.join(root_dir, 'plots', 'likelihoods')
    os.makedirs(plot_dir, exist_ok=True)
    ax = surrogate_ternary.plot_all(root_dir, range(int(gen_dir)), 'likelihood')
    plot_path = os.path.join(plot_dir, f'{gen_dir}.svg')
    plt.savefig(plot_path)
    plt.clf()

    #plot uncertainties
    plot_dir = os.path.join(root_dir, 'plots', 'uncertainties')
    os.makedirs(plot_dir, exist_ok=True)
    ax = surrogate_ternary.plot_all(root_dir, range(int(gen_dir)), 'uncertainty')
    plot_path = os.path.join(plot_dir, f'{gen_dir}.svg')
    plt.savefig(plot_path)
    plt.clf()

    if config['simulation'] is not False:
        plot_dir = os.path.join(root_dir, 'plots', 'error')
        os.makedirs(plot_dir, exist_ok=True)
        ax = surrogate_ternary.plot_error(root_dir, range(int(gen_dir)))
        plot_path = os.path.join(plot_dir, f'{gen_dir}.svg')
        plt.savefig(plot_path)
        plt.clf()



def mainloop(root_dir):

    configfile = os.path.join(root_dir, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    gen_dir = get_current_generation(root_dir)
    # define end conditions
    ecs  = {'generation':config['strategy']['end_condition']['generation']}
    # loop until end condition
    while int(gen_dir) < ecs['generation']:
        print(f"Current generation: {gen_dir}")
        acquire_data(root_dir)
        analyse_data(root_dir)
        plot_data(root_dir)
        update_polymorphs(root_dir)
        create_generation(root_dir)

        gen_dir = get_current_generation(root_dir)
    print("Finished.")

def run_experiment(configpath, overwrite = False):

    config = json.load(open(configpath, 'r'))
    root_dir = config['storage']['root']
    # initialise experiment directory if new or overwriting
    if overwrite or not os.path.exists(root_dir):
        init_exp(config)

    # enter exploration loop
    mainloop(root_dir)

CONFIGPATH = None
ROOT = None
OVERWRITE = False

if __name__ == '__main__':
    import argparse

    SEED = 42
    np.random.seed(SEED)
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', default=CONFIGPATH, 
                        help="Path to experimental config file")
    parser.add_argument('-r', '--root', default=ROOT, 
                        help="Path to root directory")
    parser.add_argument('-o', '--overwrite', default=OVERWRITE, action='store_true', 
                        help='overwrite data and start new experiment')
    args = parser.parse_args()

    # finds experiment from either a configfile or the experiment directory 
    assert bool(args.config) != bool(args.root), "Please provide a config file OR a directory path"
    if args.root: args.config = os.path.join(args.root, 'exp_config.json') 

    run_experiment(args.config, args.overwrite)