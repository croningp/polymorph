import json
import os
import cv2
import gzip
import numpy as np

from tools import fix_path_prefix



def score_image(input_path, output=None, verbose=1):

    if isinstance(input_path, str):

        input_dict = json.load(open(input_path, 'r'))
    else:
        input_dict = input_path
    
    imagepath = fix_path_prefix(input_dict['image_path'])
    
    config = input_dict['cfg']
    detections = input_dict['detections']
    if verbose > 1:
        print(json.dumps(config, indent=1))

    image = cv2.imread(imagepath)

    
    scores = get_scores(image, detections, config)

    if os.path.exists(output):
        old_scores = json.load(open(output, 'r'))
    else:
        old_scores = {}
    
    print(output)
    old_scores[imagepath] = scores

    if verbose:
        print(f"Scores: {old_scores}")
    if output is not None:
        if verbose:
            print(f"Saving to: {output}")
        json.dump( old_scores, open(output, 'w'), indent=1)

    return scores

def get_image_score(detections_dict, output_path=None):
    image_path = fix_path_prefix(detections_dict['image_path'])
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    w,h = image.shape[:2]
    gzip_masks = detections_dict['detections']['gzip_masks']
    classes = detections_dict['detections']['classes']
    boxes = detections_dict['detections']['boxes']
    class_names = detections_dict['cfg']['thing_classes']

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
    corrections = {}
    final = {}
    scores
    for mask, thing in zip(mask_bgs, class_names):
        score = calculate_score(mask, detections_dict, gray)
        scores[thing] = score
        corrections[thing] = 0
        final[thing] = score
    return scores, corrections, final

def calculate_score(class_mask, detections_dict=None, gray=None):

    # give each class mask canvas a colour and add it on top of the main image
    mask = class_mask.astype(np.uint8)
    masked_image = cv2.bitwise_and(gray, gray, mask=mask)
    inv_masked_image = cv2.bitwise_not(masked_image)
    score_map = np.where(mask, inv_masked_image, 0)
    score = int(score_map.sum())
    return score


def get_generation_scores(root_dir, generation):

    root_directory = fix_path_prefix(root_dir)
    exp_config_path = os.path.join(root_directory, 'exp_config.json')
    master_results_file = os.path.join(root_directory, 'results.json')

    config = json.load(open(exp_config_path, 'r'))

    gen_dirname = f'{generation}'.zfill(config['storage']['gen_zfill'])
    gen_int = str(int(generation))
    gen_name = f'gen_{gen_int.zfill(config["storage"]["gen_zfill"])}'
    gen_dirpath = os.path.join(root_directory, gen_dirname)


    generation_scorepath  = os.path.join(gen_dirpath, 'results.json')
    generation_scores = {}

    for rxn_dirname in sorted(os.listdir(gen_dirpath)):
        if not rxn_dirname.isnumeric():
            continue  
        rxn_dirpath = os.path.join(gen_dirpath, rxn_dirname)
        print(rxn_dirpath)
        detections_path = os.path.join(rxn_dirpath, 'specific-detections.json')
        scores_path = os.path.join(rxn_dirpath, 'specific-scores.json')

        detections = json.load(open(detections_path, 'r'))
        scores_dict = { 'detections': {}, 'corrections': {}, 'final': {}}
        for image_name, image_detections in detections.items():
            scores, corrections, final = get_image_score(image_detections)
            scores_dict['detections'][image_name] = scores
            scores_dict['corrections'][image_name] = corrections
            scores_dict['final'][image_name] = final
        json.dump(scores_dict, open(scores_path, 'w'), indent=1)

        generation_scores[f'xp_{int(rxn_dirname)+1}'] = scores_dict
    
    json.dump(generation_scores, open(generation_scorepath, 'w'), indent=1)
    generation_scores = json.load(open(generation_scorepath, 'r'))
    
    master_results = json.load(open(master_results_file, 'r'))
    master_results[gen_name] = {}
    

    for xp_name, xp_data in generation_scores.items():
        detections = xp_data['detections']
        corrections = xp_data['detections']
        final = xp_data['final']      
        totals = {k:0 for k in config['detectors']['specific']['thing_classes']}
        for img_name, img_data in detections.items():
            for k, v in img_data.items():
                totals[k] += v
        if sum(totals.values()) > 0:
            totals = {k:v/sum(totals.values()) for k, v in totals.items()}
        else:
            totals = {k:0 for k, _ in totals.items()}
        master_results[gen_name][xp_name] = totals
        
    json.dump(master_results, open(master_results_file, 'w'), indent=1)



def main(root_dir, generation):    

    get_generation_scores(root_dir, generation)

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
    main(args.root_directory, args.generation)

