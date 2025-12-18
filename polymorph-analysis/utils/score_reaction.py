import os
import json
import argparse
import gzip

import cv2
import numpy as np
import matplotlib.pyplot as plt


from crystalvision.tools import utils

DEFAULT_OUTPUT=None
DEFAULT_VERBOSE = 1
DEFAULT_INCLUDE_IMAGENAME = False

def get_scores(image, detections, config):
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    w,h = image.shape[:2]
    gzip_masks = detections['gzip_masks']
    classes = detections['classes']
    boxes = detections['boxes']
    things = config['thing_classes']

    mask_bgs = [np.zeros((w,h), bool) for _ in things] # a separate canvas for each class

    # for each mask, bounding box coordinates of mask and class of mask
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
    for mask, thing in zip(mask_bgs, things):
        # give each class mask canvas a colour and add it on top of the main image
        mask = mask.astype(np.uint8)
        masked_image = cv2.bitwise_and(grey, grey, mask=mask)
        inv_masked_image = cv2.bitwise_not(masked_image)

        score_map = np.where(mask, inv_masked_image, 0)

        score = score_map.sum()
        scores[thing] = score
    if sum(scores.values()) > 0:
        scores = {k:v/sum(scores.values()) for k, v in scores.items()}
    else:
        scores = {k:0 for k, _ in scores.items()}

    return scores

def score_image(input_path, output=DEFAULT_OUTPUT, verbose=DEFAULT_VERBOSE):



    input_dict = json.load(open(input_path, 'r'))
    imagepath = utils.fix_path_prefix(input_dict['image_path'])
    
    config = input_dict['cfg']
    detections = input_dict['detections']
    if verbose > 1:
        print(json.dumps(config, indent=1))

    image = cv2.imread(imagepath)
    
    scores = get_scores(image, detections, config)
    if verbose:
        print(f"Scores: {scores}")
    if output is not None:
        if verbose:
            print(f"Saving to: {output}")
        json.dump( scores, open(output, 'w'), indent=1)

    return scores

if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('--input', '-i', help='Input directory')
    parser.add_argument('--output', '-o', default=DEFAULT_OUTPUT, help='None-> no save. "." -> default location. String-> exact location')
    parser.add_argument('--verbose', '-v', default=DEFAULT_VERBOSE)

    parser.add_argument('--include_imagename', default=DEFAULT_INCLUDE_IMAGENAME, action='store_true')
    args = parser.parse_args()
    score_image(args.input, args.output, args.verbose, args.include_imagename)