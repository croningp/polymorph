import json
import os
from collections import defaultdict
from generation_creation import gentools  as gtools

from simulations.simulation import run_simulation
import numpy as np


def update_scores(root_dir):

    configfile = os.path.join(root_dir, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    scores_path = os.path.join(root_dir, 'results.json')
    scores_dataset = json.load(open(scores_path, 'r'))

    keys = config['simulation']['specific']['thing_classes']
    for gen_name, gen_data in scores_dataset.items():
        for xp_name, xp_data in gen_data.items():
            new_xp = {}
            for key in keys:
                if key not in xp_data.keys():
                   new_xp[key] = 0.0
                else:
                    new_xp[key] = xp_data[key]
            scores_dataset[gen_name][xp_name] = new_xp
    json.dump(scores_dataset, open(scores_path, 'w'), indent=1) 

def save_results(experiment_dir, generation_name, results):

    exp_filename = os.path.join(experiment_dir, 'results.json')
    gen_name = f'gen_{int(generation_name)+1}'

    all_results = {}

    if os.path.exists(exp_filename):
        all_results = json.load(open(exp_filename, 'r'))

    all_results[gen_name] = results
    json.dump(all_results, open(exp_filename, 'w'), indent=1)

    gen_filename = os.path.join(experiment_dir, generation_name, 'results.json')
    json.dump(all_results[gen_name], open(gen_filename, 'w'), indent=1)

def simulate(generation, polymorphs):
    results = defaultdict(dict)
    for k, v in generation.items():
        solvent_ratios = [i/sum(v.values()) for i in v.values()]
        repeat_result = defaultdict(float)
        for i in range(3):
            polymorph_results, _ = run_simulation(solvent_ratios, polymorphs)
            # print(polymorph_results.keys(), polymorphs.keys())
            for k2, v2 in polymorph_results.items():
                repeat_result[k2] += v2['crystallised_moles'][-1]
        for k2 in polymorphs:
            results[k][k2] = repeat_result[k2] / 3
    return results

def simulate_generation(root_dir, gen_number=None, auto_confirm=False):
    configfile = os.path.join(root_dir, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    datasetfile = os.path.join(root_dir, 'dataset.json')
    dataset = json.load(open(datasetfile, 'r'))

    if gen_number is None:
        gen_number = gtools.get_last_generation_number(dataset)

    gen_number = f'{gen_number}'.zfill(config['storage']['gen_zfill'])
    gen_dir =  os.path.join(root_dir, gen_number)

    gen_name = f'gen_{gen_number}'

    gen_dataset_path = os.path.join(gen_dir, 'dataset.json')
    gen_dataset = json.load(open(gen_dataset_path, 'r'))
    polymorph_data = config['simulation']
    results = simulate(gen_dataset, polymorph_data)

    detected_pmorphs = [] # only include polymorphs that were detected
    for xp_name, pmorph_results in results.items():
        for pmorph_name, value in pmorph_results.items():
            if value > 0 and pmorph_name not in detected_pmorphs:
                detected_pmorphs.append(pmorph_name)
    
    curated_results = {}
    for idx, (xp_name, pmorph_results) in enumerate(results.items()):
        curated_results[xp_name] = {k:v for k,v in pmorph_results.items() if k in polymorph_data.keys()}
        
        rxn_dir = f'{idx}'.zfill(config['storage']["rxn_zfill"])
        specific_dets_path = os.path.join(gen_dir, rxn_dir, 'specific-detections.json')
        general_dets_path = os.path.join(gen_dir, rxn_dir, 'general-detections.json')
        specific_scores_path = os.path.join(gen_dir, rxn_dir, 'specific-scores.json')
        json.dump({}, open(general_dets_path, 'w'))
        json.dump({}, open(specific_dets_path, 'w'))
        json.dump(curated_results[xp_name], open(specific_scores_path, 'w'), indent=1)
        
    gen_results_path = os.path.join(gen_dir, 'results.json')
    json.dump(curated_results, open(gen_results_path, 'w'), indent=1)

    scores_path = os.path.join(root_dir, 'results.json')
    all_scores = json.load(open(scores_path, 'r'))
    all_scores[gen_name] = curated_results
    json.dump(all_scores, open(scores_path, 'w'), indent=1)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()

    parser.add_argument( 
        "-r", "--root", required=True, 
        help="path to experiment root directory")
    parser.add_argument( 
        "-g", "--generation", default=None, 
        help="generation number to simulate")
    parser.add_argument( 
        "-y", "--auto_confirm", action='store_true', default=False,
        help= "Do not ask for confirmation. Will overwrite without checking.")
    args = parser.parse_args()

    simulate_generation(args.root, args.generation, args.auto_confirm)


