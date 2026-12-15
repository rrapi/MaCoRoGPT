# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from utils import *
import os
import cv2
from camera import RealSenseCamera


if __name__ == '__main__':
    
    DATA_DIR                        = 'data'                            
    USE_CASE                        = "pupgo_racing_car"
    # USE_CASE                        = "lego_duplo_10941"
    IMG_PATH                        = "CheckerImages"

   
    cwd                                 = os.getcwd()
    parent_dir                          = os.path.dirname(cwd)
    output_path                         = os.path.join(parent_dir, DATA_DIR, USE_CASE, 'output')

    img_path = os.path.join(output_path, IMG_PATH)
    if not os.path.isdir(img_path):
        os.makedirs(img_path)

    camera1=RealSenseCamera(
        device_id='109122072393',
        # width=640,
        # height=480,
        # fps = 15
        )
    camera1.connect()

    camera2=RealSenseCamera(
        device_id='043322071223',
        # width=640,
        # height=480,
        # fps = 15
        )
    camera2.connect()

    step = 1

    try:
        while True:
            print("Press [ENTER] key to proceed...")
            input()
            image_top                       = camera1.get_image_bundle()    
            image_side                      = camera2.get_image_bundle()

            image_top['rgb']                = ImageUtils.center_crop(image_top['rgb'], (640, 480))
            image_side['rgb']               = ImageUtils.center_bottom_crop(image_side['rgb'], (640, 480))

            print(os.path.join(output_path, IMG_PATH, f'step{step}_cam1.png'))

            cv2.imwrite(os.path.join(output_path, IMG_PATH, f'step{step}_cam1.png'), image_top['rgb'])
            cv2.imwrite(os.path.join(output_path, IMG_PATH, f'step{step}_cam2.png'), image_side['rgb'])   
            
            print(f"Step {step} captured")
            step += 1

    except KeyboardInterrupt:
        pass