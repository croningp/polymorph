import os
import sys
import json
import argparse
import glob

from pathlib import Path
sys.path.append('../utils')
from collections import defaultdict
import cv2

import numpy as np
from crystalvision.detect import Detector
from crystalvision.annotate import draw
import tools
# from utils import calc_scores
SEED = 1701


config = {
   "name": "polymorph",
   "annotations_filename": "polymorph-gen_05.json",
   "target_classes": ["ON", "YN", "OP", "Y", "R", "ORP"],
   "directory": "/mnt/orkney/Clusters/crystal-vision/training/things/ROY-BO",
   "min_score": 0.8
  }

subtype, version = os.path.splitext(config['annotations_filename'])[0].split('-')
model_path = os.path.join(config['directory'], 'models', subtype, version, "model_final.pth")

detector= Detector(config['name'], config['target_classes'], model_path, min_score=0.45)


image_path = Path(r"/mnt/orkney/Chemobot/Polymorph/ROY-220503-R/07/0008/new_roy_eth_meth_thf_aceto_gen_7R_0008_1Hrs.jpg")

outdir = Path(r"/mnt/scapa/group/Edward Lee/Projects/polymorph cracker/code")

image_annotations_dict = detector.detect(str(image_path))
annotated_image_path = outdir / 'test.jpg'
image = draw(input_dict=image_annotations_dict)
cv2.imwrite(str(annotated_image_path), image)

detections_path = outdir / "detections.json"

with detections_path.open('w') as f:
    json.dump(str(image_annotations_dict), f, indent=1)
