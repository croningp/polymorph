import glob
import os

from score_reaction import score_image

root_dir = r'U:/Clusters/polymorph-cracker/1-24'

imgpaths = [i for i in  glob.glob(f'{root_dir}/*/*.json') if 'ROY-detections' in i]
for imgpath in imgpaths:
    score_image(input_path=imgpath, output='.')