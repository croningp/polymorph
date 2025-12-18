import json
import os
import cv2
import gzip
import numpy as np
from tqdm import tqdm
import sys
sys.path.append('../utils')

# from tools import fix_path_prefix

# from tools import fix_path_prefix

def get_image_score(detections_dict, output_path=None):
    image_path = fix_path_prefix(detections_dict['image_path'])
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    w,h = image.shape[:2]
    gzip_masks = detections_dict['detections']['gzip_masks']
    classes = detections_dict['detections']['classes']
    boxes = detections_dict['detections']['boxes']
    class_names = detections_dict['cfg']['classes']

    mask_bgs = [np.zeros((w,h), bool) for _ in class_names] # a separate canvas for each class

    for gzip_mask, box, class_idx in zip(gzip_masks, boxes, classes):

        # mask roi data
        x1,y1,x2,y2 = box
        mask_size = y2-y1, x2-x1

        # mask in bounding box is extracted from compressed form
        flat_mask = gzip.decompress(eval(gzip_mask)) #evalate the byte representation, then reverse compression
        flat_mask = np.asarray([bool(d) for d in flat_mask]) # convert bits to boolean
        mask = flat_mask.reshape(mask_size) # reshape to correct dimensions

        # create image shaped canvas and add the mask at the correct location.
        # Add this to the canvas with the corresponding class
        temp = np.zeros(image.shape[:2], dtype=bool) # create canvas
        temp[y1:y2, x1:x2] = mask                    # place mask appropriately
        mask_bgs[class_idx] = np.bitwise_or(mask_bgs[class_idx], temp) # add to canvas for this class
    
    # for each class, add the coloured masks to the main image 
    scores = {}

    for mask, thing in zip(mask_bgs, class_names):
        score = calculate_score(mask, gray)
        scores[thing] = score

    return scores

def calculate_score(class_mask, gray=None):

    # give each class mask canvas a colour and add it on top of the main image
    mask = class_mask.astype(np.uint8)
    masked_image = cv2.bitwise_and(gray, gray, mask=mask)
    inv_masked_image = cv2.bitwise_not(masked_image)
    score_map = np.where(mask, inv_masked_image, 0)
    score = int(score_map.sum())
    return score


def get_generation_scores(generation_dir, config):

    # prepare dict with scores for this generation
    generation_scores = {}

    for rxn_dirname in tqdm(sorted(os.listdir(generation_dir))):

     ## acquire path strings and load data

        if not rxn_dirname.isnumeric(): # reaction directories must be a string of digits
            continue  
           
        rxn_name = f'xp_{int(rxn_dirname)+1}'
        rxn_dirpath = os.path.join(generation_dir, rxn_dirname)
        detections_path = os.path.join(rxn_dirpath, 'specific-detections.json')
        scores_path = os.path.join(rxn_dirpath, 'specific-scores.json')

        detections = json.load(open(detections_path, 'r'))
        # scores_dict stores the raw scores for each image
        scores_dict = {} 
        # totals stores the sum of scores for each polymorph in the reaction, then normalises the total to 1.
        totals = {k:0 for k in config['detectors']['specific']['thing_classes']}
        for image_name, image_detections in detections.items():
            # scores is a dict of {'type 1': score1, 'type 2': score2,...}
            scores = get_image_score(image_detections)
            scores_dict[image_name] = scores
            # add these scores to the running totals
            for k, v in scores.items(): 
                totals[k] += v
        # normalise the scores from images of this reaction to add to 1.
        if sum(totals.values()) > 0:
            totals = {k:v/sum(totals.values()) for k, v in totals.items()}
        json.dump(scores_dict, open(scores_path, 'w'), indent=1) # save scores_dict
        
        generation_scores[rxn_name] = totals # add totals for this reaction to generation
    # save totals for this generation
    generation_scorepath  = os.path.join(generation_dir, 'results.json')
    json.dump(generation_scores, open(generation_scorepath, 'w'), indent=1)

    return generation_scores

def score_generation(root_dir, generation):    

    ## acquire path strings and load data
    # root_dir = fix_path_prefix(root_dir)
    exp_config_path = os.path.join(root_dir, 'exp_config.json')
    master_results_file = os.path.join(root_dir, 'results.json')

    config = json.load(open(exp_config_path, 'r'))

    gen_dirname = f'{generation}'.zfill(config['storage']['gen_zfill'])
    gen_int = str(int(generation))
    gen_name = f'gen_{gen_int.zfill(config["storage"]["gen_zfill"])}'
    gen_dirpath = os.path.join(root_dir, gen_dirname)
    print(f"Calculating scores for generation: {gen_name}")
    # calculate scores of specified generation
    generation_scores = get_generation_scores(gen_dirpath, config)

    # save score to master
    master_results = json.load(open(master_results_file, 'r'))
    master_results[gen_name] = generation_scores

    json.dump(master_results, open(master_results_file, 'w'), indent=1)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument( 
        "-r", "--root_directory", required=True, 
        help="path to experiment root directory")
    parser.add_argument(
        "-g", "--generation", required=True,
        help= "Generation name to detect.")
    
    args = parser.parse_args()
    score_generation(args.root_directory, args.generation)

