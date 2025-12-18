import os
import json
import cv2
import glob
import gzip

import numpy as np
import pygame as pg
from  scipy.signal import convolve2d
from  scipy.spatial import Delaunay

import matplotlib.pyplot as plt

pg.init()

# window height
HEIGHT = 1200

TOP, LEFT = (100, 100)
import tkinter as tk
from tkinter import ttk
 

os.environ['SDL_VIDEO_WINDOW_POS'] = f"{TOP}, {LEFT}"

class Combobox:

    def __init__(self, mask, names):

        self.app = tk.Tk() 
        self.app.geometry(f'200x100+{TOP}+{LEFT}')


        options = names + ['delete', 'cancel']
        self.comboExample = ttk.Combobox(self.app, values=options)
                                    
        self.comboExample.pack()
        self.comboExample.current(mask['class_idx'])

        tk.Button(self.app, text='OK', command=self.select).pack()

        self.app.mainloop()

    def select(self):
        self.idx = self.comboExample.current()
        self.app.destroy()


cmaps = {'specific': 'jet',
            'general':'binary'}

TO_SHOW = [['specific', 'general'], ['specific'], ['general']]

# Main Class
class MainRun(object):


    def __init__(self, root_directory, generation, current_idx = 0, alpha = 50, outline_colour = None, cmapname='jet'):
    
        self.root_directory = root_directory
        self.generation = generation
        self.cmapname = cmapname
        self.current_idx = current_idx
        self.H = HEIGHT
        self.alpha = alpha

        self.outline_colour = outline_colour

        self.config_path = os.path.join(root_directory, 'exp_config.json')
        self.config = json.load(open(self.config_path, 'r'))

        self.gen_name = f'{generation}'.zfill(self.config['storage']['gen_zfill'])
        self.gen_dirpath = os.path.join(root_directory, self.gen_name)    

        self.reaction_dirs = [os.path.join(self.gen_dirpath, i) for i in sorted(os.listdir(self.gen_dirpath)) if i.isnumeric()]
        self.image_paths = sorted(glob.glob(self.gen_dirpath+'/*/*.jpg'))

        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)) # determines thickness of outline
        self.font = pg.font.SysFont("arial", 50)

        self.imgW, self.imgH = self.imgsize = cv2.imread(self.image_paths[0]).shape[:2]
        self.scale = self.H / self.imgH

        self.W = int(self.imgW * self.scale)
        self.size = (self.H, self.W)

        self.window = pg.display.set_mode(self.size)
        self.clock = pg.time.Clock()

        self.reset_d()
    
        self.mask_mode = 0
        self.to_show = []


        self.lines = []
        self.coordinates = []
        self.temp_mask = None

        self.update_image()
        self.update_masks()

        self.main()


    def reset_d(self):
        self.d = {n: {} for n in self.config['detectors'].keys()}
        for d in self.d.keys():
            self.d[d]['class_names'] = self.config['detectors'][d]['thing_classes']
            self.d[d]['number_of_classes'] = len(self.d[d]['class_names'])
            self.d[d]['detections_paths'] = sorted(glob.glob(self.gen_dirpath+f'/*/{d}-detections.json'))
            self.d[d]['colours'] = self.get_colours(cmaps[d],self.d[d]['number_of_classes'], self.alpha)

    def create_legend(self, start_row = 50, start_col = 50, row_separation=50, col_separation=50, radius=20):
        
        for detection in TO_SHOW[0]:
            detection_name = self.d[detection]
            for idx, (name, colour) in enumerate(zip(detection_name['class_names'], detection_name['colours'])):
                tl_circle =  (start_col+col_separation, row_separation*(idx)+start_row)
                pg.draw.circle(self.image_surface, colour, tl_circle, radius)
                pg.draw.circle(self.image_surface, (0,0,0), tl_circle, radius, 3)

                text_surface = self.font.render(name, True, (0,0,0))
                tl_text =  (start_col+col_separation*2, tl_circle[1]-self.font.size(name)[1]/2)
                self.image_surface.blit(text_surface, tl_text)
            start_row += row_separation*(idx+1) 

    def get_colours(self, cmapname, number_of_classes, alpha):

        cmap = plt.get_cmap(cmapname)
        linspace = np.linspace(0,1,number_of_classes, endpoint=False)
        colours = np.asarray([cmap(i)[:4] for i in linspace])*255
        colours[:,3] = alpha
        colours = colours.astype(np.uint8)
        return colours

    def update_image(self):
        self.get_image()
        self.create_image_surface()
        for group in self.d.keys():  # e.g. group = 'special'
            self.d[group]['masks'] = self.get_masks(self.d[group])
        self.create_legend()


    def update_masks(self):
        self.to_show = []

        for group_name in TO_SHOW[self.mask_mode]:
            for mask in self.d[group_name]['masks']:
                self.to_show.append(mask)

    def get_image(self):
        self.image_path = self.image_paths[self.current_idx]
        self.image_name = os.path.basename(self.image_path)
        self.image = cv2.imread(self.image_path)

    def get_masks(self, detection_data):
        self.reaction_number = int(np.floor(self.current_idx/(self.config['experiment']['repeats']+1)))
        self.repeat_number = self.current_idx % (self.config['experiment']['repeats']+1)
        self.detection_config_path = detection_data['detections_paths'][self.reaction_number]
        detection_config = json.load(open(self.detection_config_path))
        image_config = list(detection_config.values())[self.repeat_number]
        detections = image_config['detections']
        gzip_masks = detections['gzip_masks']
        classes = detections['classes']
        boxes = detections['boxes']

        all_masks = []
        # for each mask, bounding box coordinates of mask and class of mask
        for gzip_mask, box, class_idx in zip(gzip_masks, boxes, classes):

            # mask roi data
            x1,y1,x2,y2 = box
            mask_size = y2-y1, x2-x1
            tl = tuple([int(i*self.scale) for i in [x1,y1]])

            # mask in bounding box is extracted from compressed form to a WxH integer mask 
            flat_mask = gzip.decompress(eval(gzip_mask)) #evalate the byte representation, then reverse compression
            flat_mask = np.asarray([bool(d) for d in flat_mask]) # convert bits to boolean
            mask = flat_mask.reshape(mask_size) # reshape to correct dimensions
            mask = mask.astype(np.uint8) # WxH integer mask
            mask_size = mask_size[::-1]
            # store data together as a dict
            mask_data = {'mask': mask, 'box':box, 'class_idx': class_idx, 'tl':tl, 'mask_size': tuple([int(i*self.scale) for i in mask_size]),
                            'surface':None, 'class_name': detection_data['class_names'][class_idx], 'assigned':True}
            mask_data = self.create_mask_surface(detection_data, mask_data)

            # add to list of masks, with the surface top left coordinate stored
            all_masks.append(mask_data)
        return all_masks
  
    def create_mask_surface(self, detection_data,mask_data):
        
        colour = detection_data['colours'][mask_data['class_idx']] # colour in form bgra
        overlay = cv2.merge([mask_data['mask']]*4)*colour # coloured mask overlay in form bgra
        unassigned_overlay = cv2.merge([mask_data['mask']]*4)*np.array([0,0,0,125]).astype(np.uint8)
        # print(overlay.shape, unassigned_overlay.shape, overlay_size)
        unassigned_overlay = cv2.resize(unassigned_overlay, mask_data['mask_size'])
        # print(overlay.flatten().shape, overlay_size)
        unassigned_surface = pg.image.frombuffer(unassigned_overlay.flatten(), mask_data['mask_size'], 'RGBA').convert_alpha()
        mask_data['unassigned_surface'] = unassigned_surface

        # get the mask outline
        counts = convolve2d(mask_data['mask'], np.ones((3,3), dtype=bool), mode='same') # array of number of pixels surrounding each pixel
        outline = mask_data['mask'].copy()
        outline[counts==9] = 0 # set every completely surrounded pixel to 0. Remainder is the outline
        mask = cv2.dilate(outline, self.kernel, iterations=1) # add thickness to outline

        cv2.imwrite('test.png', mask*255)

        # specify outline colour
        if self.outline_colour is None:
            outline_colour = colour
        else:
            outline_colour = self.outline_colour

        # set the colour channels of the outline on the overlay iteratively
        for i, colour_channel in enumerate(outline_colour):
            overlay[:,:,i] = np.where(mask > 0, colour_channel, overlay[:,:,i])
        # set the opacity of the outline to max
        overlay[:,:,3] = np.where(mask, 255, overlay[:,:,3])

        # get the scaled size and resize the overlay
        overlay = cv2.resize(overlay, mask_data['mask_size'])
        # convert the overlay to a surface with alpha included
        surface = pg.image.frombuffer(overlay.flatten(), mask_data['mask_size'], 'RGBA').convert_alpha()
        mask_data['assigned_surface'] = surface
        mask_data['surface'] = surface

        return mask_data


    def create_annotation(self):
        mask

    def create_image_surface(self):
        self.image = cv2.resize(self.image, (self.H, self.W))
        self.image = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
        self.image = cv2.flip(self.image, 1)
        self.image = cv2.rotate(self.image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        self.image_surface =  pg.surfarray.make_surface(self.image)
        self.image_rect = self.image_surface.get_rect()

    def draw(self):
        self.window.fill((255,255,255))
        self.window.blit(self.image_surface, (0,0))
        for item in self.to_show:
            self.window.blit(item['surface'], item['tl'])

        if self.temp_mask is not None:
            self.window.blit(self.temp_mask['surface'], self.temp_mask['tl'])

    def check_collide(self, pos):
        for idx, mask in enumerate(self.d[TO_SHOW[self.mask_mode][0]]['masks']):
            surface = mask['surface']
            rect = surface.get_rect()
            rect[0] += mask['tl'][0]
            rect[1] += mask['tl'][1]
            if rect.collidepoint(pos):
                return idx
        return None

    def build_mask(self):


        left = min(self.coordinates, key=lambda x: x[0])[0]
        top = min(self.coordinates, key=lambda x: x[1])[1]
        right = max(self.coordinates, key=lambda x: x[0])[0]
        bottom = max(self.coordinates, key=lambda x: x[1])[1]

        mask_size = bottom-top,  right-left
        box = left, top, right, bottom
        class_name = self.d['general']['class_names'][0]

        hull = Delaunay(self.coordinates)
        mask = []
        for x in range(top, bottom):
            for y in range(left, right):
                mask.append(hull.find_simplex((y,x))>=0)
        mask = np.array(mask).reshape(mask_size).astype(np.uint8)
        actual_size = int(mask.shape[1]/self.scale), int(mask.shape[0]/self.scale)
        mask = cv2.resize(mask, actual_size)
        
        mask_data = {'mask': mask, 'box':box, 'class_idx': 0, 'tl':(left, top), 'mask_size': mask_size[::-1],
                'surface':None, 'class_name': class_name, 'assigned':True}
        
        self.temp_mask = self.create_mask_surface(self.d['general'], mask_data)


    def main(self):
        stopped = False

        while stopped == False:

            for event in pg.event.get():
                all_keys = pg.key.get_pressed()

                if event.type == pg.QUIT:
                    pg.quit()
                    quit()
                elif event.type == pg.KEYDOWN:
                    if event.key == pg.K_q:
                        pg.quit()
                        quit()
                    if event.key in [pg.K_RIGHT, pg.K_LEFT]:
                        if event.key == pg.K_RIGHT:
                            self.current_idx += 1
                        if event.key == pg.K_LEFT:
                            self.current_idx -= 1
                        self.update_image()
                        self.update_masks()
                        self.coordinates = []
                        self.temp_mask = None
                    if event.key in [pg.K_1, pg.K_2, pg.K_3]:
                        if event.key == pg.K_1:
                            self.mask_mode = 0
                        if event.key == pg.K_2:
                            self.mask_mode = 1
                        if event.key == pg.K_3:
                            self.mask_mode = 2
                        self.update_masks()
                    if event.key == pg.K_LCTRL:
                        self.coordinates = []
                        self.temp_mask = None

                    if event.key == pg.K_RETURN:
                        if self.temp_mask is not None:
                            self.d['specific']['masks'].append(self.temp_mask)
                            self.d['specific']['masks'][-1]['class_idx'] = 0
                            self.d['specific']['masks'][-1]['class_name'] = self.d['specific']['class_names'][0]
                            self.d['specific']['masks'][-1]['assigned'] = True
                            self.create_mask_surface(self.d['specific'], self.d['specific']['masks'][-1])
                            self.d['general']['masks'].append(self.temp_mask)
                            self.d['general']['masks'][-1]['class_idx'] = 0
                            self.d['general']['masks'][-1]['class_name'] = self.d['specific']['class_names'][0]
                            self.d['general']['masks'][-1]['assigned'] = True
                            self.create_mask_surface(self.d['general'], self.d['general']['masks'][-1])
                        self.update_masks()

                elif event.type == pg.MOUSEBUTTONUP:
                    if not all_keys[pg.K_LCTRL]:
                        if self.mask_mode in [1,2]:
                            pos = pg.mouse.get_pos() 
                            mask_idx = self.check_collide(pos)
                            if mask_idx:
                                res  =  Combobox(self.d['specific']['masks'][mask_idx],
                                                        self.d['specific']['class_names'])#
                                if hasattr(res, 'idx'):
                                    new_idx = res.idx
                                    if new_idx == self.d['specific']['number_of_classes']: # delete mask
                                        self.d['specific']['masks'][mask_idx]['assigned'] = False
                                    elif new_idx == self.d['specific']['number_of_classes']+1:
                                        pass
                                    else:
                                        if self.mask_mode == 1:
                                            self.d[TO_SHOW[self.mask_mode][0]]['masks'][mask_idx]['class_idx'] = new_idx
                                            self.d[TO_SHOW[self.mask_mode][0]]['masks'][mask_idx]['class_name'] = self.d[TO_SHOW[self.mask_mode][0]]['class_names'][new_idx]
                                            self.d[TO_SHOW[self.mask_mode][0]]['masks'][mask_idx]['assigned'] = True
                                            self.create_mask_surface(self.d['specific'], self.d['specific']['masks'][mask_idx])

                                        elif self.mask_mode == 2:
                                            self.d['specific']['masks'].append(self.d['general']['masks'][mask_idx])
                                            self.d['specific']['masks'][-1]['class_idx'] = new_idx
                                            self.d['specific']['masks'][-1]['class_name'] = self.d['specific']['class_names'][new_idx]
                                            self.d['specific']['masks'][-1]['assigned'] = True
                                            self.create_mask_surface(self.d['specific'], self.d['specific']['masks'][-1])
                    else:
                        pos = pg.mouse.get_pos()
                        self.coordinates.append(pos)
                        if len(self.coordinates) > 2:
                            self.build_mask()
                            self.update_masks()
            self.draw()
            pg.display.update()
            self.clock.tick(60)


if __name__ == '__main__':

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument( 
        "-r", "--root_directory", required=True, 
        help="path to experiment root directory")
    parser.add_argument(
        "-g", "--generation",
        help= "Generation name to detect.")

    args = parser.parse_args()


    MainRun(args.root_directory, args.generation)








