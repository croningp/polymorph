import os
import json

from tools import fix_path_prefix

def main(root_dir):    

    ## acquire path strings and load data
    root_dir = fix_path_prefix(root_dir)
    exp_config_path = os.path.join(root_dir, 'exp_config.json')
    master_results_file = os.path.join(root_dir, 'results.json')

    master_results = json.load(open(master_results_file))

    config = json.load(open(exp_config_path, 'r'))

    polymorph_names = config['detectors']['specific']['thing_classes']

    for gen_name, gen_data in master_results.items():
        for rxn_name, rxn_data in gen_data.items():
            for polymorph_name in polymorph_names:
                if polymorph_name not in rxn_data.keys():
                    master_results[gen_name][rxn_name][polymorph_name] = 0

    json.dump(master_results, open(master_results_file, 'w'), indent=1)

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument( 
        "-r", "--root_directory", required=True, 
        help="path to experiment root directory")

    args = parser.parse_args()

    main(args.root_directory)