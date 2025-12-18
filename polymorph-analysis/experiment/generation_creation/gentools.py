import os
import json
import numpy as np


RANDOM_COV_RANGE = [0.1,1]
RANDOM_NUC_SIZE_RANGE = [0.009, 0.011]
RANDOM_GROWTH_CONSTANT = [0.075, 0.125]
RANDOM_INTERFACIAL_ENERGY = [5,10]
RANDOM_MOLAR_VOLUME = [0.01,0.1]
RANDOM_SATURATION_SCALE = [1,4]
RANDOM_RATE_CONSTANT = [10,15]

def get_last_generation_number(dataset):
    gen_names = sorted(list(dataset.keys()))
    last_genname = gen_names[-1]
    last_gennumber = last_genname[4:]
    return last_gennumber

def populate_generation(root_dir, gen_number, gen_dataset, config):

    gen_number = f'{gen_number}'.zfill(config['storage']['gen_zfill'])
    gen_name = f'gen_{gen_number}'

    gen_dir = os.path.join(root_dir, gen_number)
    os.makedirs(gen_dir, exist_ok=True)

    genpath = os.path.join(gen_dir, 'dataset.json')
    json.dump(gen_dataset, open(genpath, 'w'), indent=1)

    for i, xp_values in enumerate(gen_dataset.values()):
        # Create an experimental number and folder
        xp_number = f"{i}".zfill(config['storage']['rxn_zfill'])
        xp_path = os.path.join(gen_dir, xp_number)
        os.makedirs(xp_path, exist_ok=True)

        # Create the experiment to save to disk
        xp = {"organic": config['experiment']['organic']}
        for solvent, volume in xp_values.items():
            xp[solvent] = volume
        # Write to disk
        rxnpath = os.path.join(xp_path, 'experiment.json')
        json.dump(xp, open(rxnpath, 'w'), indent=1)

    config_path = os.path.join(gen_dir, 'detectors.json')
    json.dump(config['detectors'], open(config_path, 'w'), indent=1)
    
    return gen_dir, gen_name


def populate_simulation_values(config):

    number_of_solvents = len(config['experiment']['solvents'])
    for polymorph_name, data in config['simulation'].items():
        for feature_name, feature_value in data.items():
            if feature_value is None:
                if feature_name == "mean":
                    config['simulation'][polymorph_name]['mean'] = list(np.random.dirichlet([1]*number_of_solvents))
                if feature_name == "cov":
                    config['simulation'][polymorph_name]['cov'] = list(np.random.uniform(*RANDOM_COV_RANGE, number_of_solvents))
                if feature_name == "nucleation_size":
                    config['simulation'][polymorph_name]['nucleation_size'] = np.random.uniform(*RANDOM_NUC_SIZE_RANGE)
                if feature_name == "growth_constant":
                    config['simulation'][polymorph_name]['growth_constant'] = np.random.uniform(*RANDOM_GROWTH_CONSTANT)
                if feature_name == "molar_volume":
                    config['simulation'][polymorph_name]['molar_volume'] = np.random.uniform(*RANDOM_MOLAR_VOLUME)
                if feature_name == "interfacial_energy":
                    config['simulation'][polymorph_name]['interfacial_energy'] = np.random.uniform(*RANDOM_INTERFACIAL_ENERGY)
                if feature_name == "rate_constant":
                    config['simulation'][polymorph_name]['rate_constant'] = np.random.uniform(*RANDOM_RATE_CONSTANT)
                if feature_name == "saturation_scale":
                    config['simulation'][polymorph_name]['saturation_scale'] = np.random.uniform(*RANDOM_SATURATION_SCALE)
    return config