import os
import glob
import shutil
from tools import fix_path_prefix
import numpy as np
import cv2
""" 

Obtains all images of one type of one generation and move them into a 
separate labelled folder.
"""

def main(root_directory, generation, target_detections=None, by_repeat=0):
    root_directory = fix_path_prefix(root_directory)

    if target_detections is None:
        pattern = f'/{generation}/*/*.jpg'
        target_detections = 'originals'

    else:
        pattern = f'/{generation}/*/annotations/{target_detections}*.jpg'
        
    outdir = os.path.join(root_directory, 'detections', generation, target_detections)
    os.makedirs(outdir, exist_ok=True)
    # if by_repeat>2:
    #     outdirs = []
    #     for i in range(by_repeat):
    #         dname = os.path.join(outdir, f'repeat_{i}')
    #         os.makedirs(dname,exist_ok=True)
    #         outdirs.append(dname)

    print(root_directory+pattern)
    # w, h = (480, 320)
    # bg = np.zeros((6*h, 24*w, 3))

    filepaths = glob.glob(root_directory+pattern)
    res = input(f"Found {len(filepaths)} images. Continue? [Y/n] ")
    y = -1
    if res:
        for idx, fp in enumerate(filepaths):
            # if idx%by_repeat == 0:
            #     y += 1
            # if by_repeat > 2:
            #     outdir = outdirs[idx%by_repeat]
            # img = cv2.imread(fp)
            # img = cv2.resize(img, (w,h))
            # x = idx%by_repeat
            # l, r =  y*w, (y+1)*w
            # t, b = x*h, (x+1)*h
            # print(t, b, l, r)
            # bg[t:b, l:r] = img

            dirname, fname = os.path.split(fp)
            expname = os.path.basename(dirname)
            new_fname = f'{expname}-{fname}'

            new_fp = os.path.join(outdir, new_fname)
            print(f'{idx+1}/{len(filepaths)}\nsrc: {fp}\ndst: {new_fp}')
            shutil.copyfile(fp, new_fp)
        # cv2.imwrite(f'./res.png', bg)
        # sys.exit()
if __name__ == '__main__':
    import argparse
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument( 
        "-r", "--root_directory", required=True, 
        help="path to experiment root directory")
    parser.add_argument(
        "-g", "--generation", required=True,
        help= "Generation name to detect.")
    parser.add_argument(
        "-t", "--target", required=False,
        help= "Target detection type.")
    parser.add_argument(
        "-x", "--by_repeat", required=False,type = int, default = 0,
        help= "Sort image by repeat number")        
    args = parser.parse_args()
    main(args.root_directory, args.generation, args.target, args.by_repeat)