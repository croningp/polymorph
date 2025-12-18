import os
import sys
import json
import shutil
import numpy as np

from utils import tools

import matplotlib.pyplot as plt

from experiment.generation_creation import random_generation as rgen
from experiment.generation_creation import gentools as gtools
from plotting import contour_maps

def create_root_directory(config, auto_confirm=False):
    root_dir = tools.fix_path_prefix(config['storage']['root'])

    print(f"Creating {root_dir}")
    if os.path.exists(root_dir):
        if not auto_confirm:
            res = input(f'Directory already exists. Remove and continue? y/[n] ')
            if not res.lower() == 'y':
                print("Exiting. Please choose a different folder")
                sys.exit()
        shutil.rmtree(root_dir)
        print(f"Removed {root_dir}")

    os.makedirs(root_dir, exist_ok=True)
    print(f"Successfully created {root_dir}")
    return root_dir

def init_exp(config, auto_confirm=False):

    # Create experimental folder, obtain initial experiment values

    print("Initialising Experiment...")

    if config['simulation'] is not False:
        config = gtools.populate_simulation_values(config)
        
    root_dir = create_root_directory(config, auto_confirm)
    os.makedirs(os.path.join(root_dir, 'plots'), exist_ok=True)
    
    gen_number = 1
    generation = rgen.make_generation(config['experiment'])
    gen_dir, gen_name = gtools.populate_generation(root_dir, gen_number, generation, config)

    #populate experimental folder with data
    dataset = {gen_name: generation}

    root_dataset_path = os.path.join(root_dir, 'dataset.json')
    json.dump(dataset, open(root_dataset_path, 'w'), indent=1)

    config_path = os.path.join(root_dir, 'exp_config.json')
    json.dump(config, open(config_path, 'w'), indent=1)

    scores_path = os.path.join(root_dir, 'results.json')
    json.dump({}, open(scores_path, 'w'), indent=1)

    if config['simulation'] is not False:
        contour_maps.draw(root_dir)


if __name__ == '__main__':

    import argparse

    # SEED = 1701
    SEED = 74656
    np.random.seed(SEED)

    parser = argparse.ArgumentParser()
    parser.add_argument( 
        "-c", "--config", required=True, 
        help="path to experiment input config")
    parser.add_argument(
        "-y", "--auto_confirm", default=False, action="store_true",
        help= "Do not ask for confirmation.")

    args = parser.parse_args()

    config = json.load(open(args.config))
    init_exp(config, args.auto_confirm)
