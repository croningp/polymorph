import os
import sys
import json
import argparse
import glob


sys.path.append('../utils')
from collections import defaultdict
import cv2

import numpy as np
from crystalvision.detect import Detector
from crystalvision.annotate import draw
import tools
# from utils import calc_scores
SEED = 1701


def detect_generation(root_directory, generation, exclude = ['general']):

    root_directory = tools.fix_path_prefix(root_directory)
    exp_config_path = os.path.join(root_directory, 'exp_config.json')
    config = json.load(open(exp_config_path, 'r'))

    gen_name = f'{generation}'.zfill(config['storage']['gen_zfill'])
    gen_dirpath = os.path.join(root_directory, gen_name)

    detectors = {}
    for detector_type, data in config['detectors'].items():
        name = data['name']
        classes = data['thing_classes']
        subtype, version = os.path.splitext(data['annotations_filename'])[0].split('-')
        model_path = os.path.join(data['directory'], 'models', subtype, version, "model_final.pth")
        detectors[detector_type] = Detector(name, classes, model_path, min_score=0.45)

    for rxn_dirname in sorted(os.listdir(gen_dirpath)):
        if not rxn_dirname.isnumeric():
            continue

        rxn_dirpath = os.path.join(gen_dirpath, rxn_dirname)
        image_paths = glob.glob(rxn_dirpath+'/*.jpg')
        annotations_dir = os.path.join(rxn_dirpath, 'annotations')
        os.makedirs(annotations_dir, exist_ok=True)
        for detector_name, detector in detectors.items():
            if detector_name == 'specific':
                detections_path = os.path.join(rxn_dirpath, detector_name+'-detections.json')
                detections_dict = {}
                for image_path in image_paths:
                    image_name = os.path.basename(image_path)
                    print(detector_name, image_name)
                    image_annotations_dict = detector.detect(image_path)
                    detections_dict[image_name] = image_annotations_dict
                    annotated_image_path = os.path.join(annotations_dir, f'{detector_name}-{image_name}')
                    image = draw(input_dict=image_annotations_dict)
                    cv2.imwrite(annotated_image_path, image)
                json.dump(detections_dict, open(detections_path, 'w'), indent=1)



if __name__ == '__main__':

    os.environ['CUDA_VISIBLE_DEVICES'] = '6'

    np.random.seed(SEED)

    parser = argparse.ArgumentParser()
    parser.add_argument( 
        "-r", "--root_directory", required=True, 
        help="path to experiment root directory")
    parser.add_argument(
        "-g", "--generation", required=True,
        help= "Generation name to detect.")
    parser.add_argument( 
        "-e", "--exclude", nargs='+', default=[], type=str,
        help="type of detections to exclude")  
    args = parser.parse_args()
    detect_generation(args.root_directory, args.generation, args.exclude)