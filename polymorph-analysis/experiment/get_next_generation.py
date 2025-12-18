import os
import json
import time

import inspect
HERE_PATH = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
import sys
root_path = os.path.join(HERE_PATH, './')
sys.path.append(root_path)

from generation_creation import random_generation as rgen
from generation_creation import bayesian_generation as bgen
from generation_creation import gentools as gtools

def create_random_generation(root_dir, next_number, config):
    generation = rgen.make_generation(config['experiment'])
    gen_dir, gen_name = gtools.populate_generation(root_dir, next_number, generation, config)
    return generation, gen_name


def create_exploration_generation(root_dir, next_number, config):
    generation = bgen.make_generation(root_dir, config['strategy']['name'])
    gen_dir, gen_name = gtools.populate_generation(root_dir, next_number, generation, config)
    return generation, gen_name


def create_optimisation_generation(root_dir, next_number, config):
    generation = bgen.make_generation(root_dir, config['strategy']['name'])
    gen_dir, gen_name = gtools.populate_generation(root_dir, next_number, generation, config)
    return generation, gen_name

def create_generation(root_dir):
    configfile = os.path.join(root_dir, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    datasetfile = os.path.join(root_dir, 'dataset.json')
    dataset = json.load(open(datasetfile, 'r'))

    number = gtools.get_last_generation_number(dataset)
    next_number = int(number) + 1

    print(f"Generating generation: {next_number}")
    now = time.time()
    if config['strategy']['name'] == 'random':
        generation, gen_name = create_random_generation(root_dir, next_number, config)
    elif config['strategy']['name'] == 'exploration':
        generation, gen_name = create_exploration_generation(root_dir, next_number, config)
    elif config['strategy']['name'] == 'optimisation':
        generation, gen_name = create_optimisation_generation(root_dir, next_number, config)
    print(f"Duration: {time.time()-now}s")
    dataset[gen_name] = generation

    json.dump(dataset, open(datasetfile, 'w'), indent=1)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()

    parser.add_argument( 
        "-r", "--root", required=True, 
        help="path to experiment root directory")
    args = parser.parse_args()

    create_generation(args.root)