import os
import json
os.environ['CUDA_VISIBLE_DEVICES'] = '6'

from crystalvision.train import train
from utils.tools import fix_path_prefix

def train_master(root_directory, classifier_type='specific'):
    root_directory = fix_path_prefix(root_directory)
    configfile = os.path.join(root_directory, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    detector_config = config['detectors'][classifier_type]

    max_iter = detector_config['train']['max_iter']
    base_lr = detector_config['train']['base_lr']

    train(detector_config, max_iter = max_iter, base_lr = base_lr, check_samples=False)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument( 
        "-r", "--root_directory", required=True, 
        help="path to experiment root directory")
    parser.add_argument(
        "-t", "--classifier_type", required=True,
        help= "Generation name to detect.")
        
    args = parser.parse_args()
    train_master(args.root_directory, args.classifier_type)