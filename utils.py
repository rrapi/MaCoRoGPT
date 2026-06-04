import argparse
import csv
from typing import Union
import cv2
import base64
# import math
import numpy as np
import os
import hashlib
import json
from tinydb import TinyDB, Query

import logging
logger = logging.getLogger(__name__)

class PoseUtils:

    def cm_to_m(x, dec = 4):
        return round(x/100.0,dec)

    def array_cm_to_m(array) -> Union[np.ndarray, None]:
        try:
            array = np.asarray(array)
            if array.ndim > 2:
                logger.warning("Conversion not implemented for array size > 2.")
                return None
            return array / 100.0
        except TypeError:
            logger.warning("Invalid input: expected a list or array of numbers.")
            return None

    def array_deg_to_rad(array) -> np.ndarray:
        array = np.asarray(array)
        return np.deg2rad(array)

    def array_rad_to_deg(array) -> np.ndarray:
        array = np.asarray(array)
        return np.rad2deg(array)

    def getPose(positions: dict, key):
        try:
            pose_cm = positions[key][0].pop(0)
            return pose_cm
        except IndexError:
            logger.warning(f"No more poses available for key: '{key}'")
            return None
        except KeyError:
            logger.warning(f"Key '{key}' not found in positions dictionary.")
            return None
        except TypeError as e:
            logger.warning(f"Invalid data format: {e}")
            return None

    def getPoseSimilarComponent(positions: dict, key):
        try:
            if len(positions[key]) > 3:
                key = positions[key][-1]
            pose_cm = positions[key][0].pop(0)
            return pose_cm
        except IndexError:
            logger.warning(f"No more poses available for key: '{key}'")
            return None
        except KeyError:
            logger.warning(f"Key '{key}' not found in positions dictionary.")
            return None
        except TypeError as e:
            logger.warning(f"Invalid data format: {e}")
            return None

    def getComponentPose(positions: dict, key) -> Union[list, None]:
        try:
            tmp = positions[key][0]
            try:
                return tmp.pop(0)
            except IndexError:
                logger.warning(f"No more poses available for key: '{key}'")
                return None
        except KeyError:
            logger.warning(f"Key '{key}' not found in positions dictionary.")
            return None
        
    def generate_delivery_poses(base_pose, num_components, offset_cm = 5.0):
        """
        Generates translated poses based on the number of components.
        Offsets are applied to the Y-axis (index 1).
        """
        generated_poses = []
        
        # Define offset logic based on count
        if num_components == 1:
            offsets = [0.0]
        elif num_components == 2:
            # One left, one right
            offsets = [offset_cm, -offset_cm]
        elif num_components == 4:
            # Two left, two right (staggered to avoid collision)
            # Using 5cm and 10cm to ensure each of the 4 has a unique spot
            offsets = [offset_cm * 2, offset_cm, -offset_cm, -offset_cm * 2]
        else:
            print(f"Warning: {num_components} components not explicitly handled. Using base pose.")
            offsets = [0.0]

        for y_offset in offsets:
            new_pose = list(base_pose)
            new_pose[1] += y_offset
            generated_poses.append(new_pose)
            
        return generated_poses

###############

class ImageUtils:

    def encode_image(image_path):
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

    def increase_brightness(img, value=30):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)

        lim = 255 - value
        v[v > lim] = 255
        v[v <= lim] += value

        final_hsv = cv2.merge((h, s, v))
        img = cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)
        # hsv[:,:,2] = cv2.add(hsv[:,:,2], value)
        # img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        return img

    def show_image(img):
        # showing the image
        cv2.imshow('RealSense', img)
        # waiting using waitKey method
        cv2.waitKey(0)

    def center_crop(img, dim):
        """Returns center cropped image
        Args:
        img: image to be center cropped
        dim: dimensions (width, height) to be cropped
        """
        width, height = img.shape[1], img.shape[0]

        # process crop width and height for max available dimension
        crop_width = dim[0] if dim[0]<img.shape[1] else img.shape[1]
        crop_height = dim[1] if dim[1]<img.shape[0] else img.shape[0] 
        mid_x, mid_y = int(width/2), int(height/2)
        cw2, ch2 = int(crop_width/2), int(crop_height/2) 
        crop_img = img[mid_y-ch2:mid_y+ch2, mid_x-cw2:mid_x+cw2]
        return crop_img
    
    def center_bottom_crop(img, dim):
        """Returns center-bottom cropped image
        Args:
        img: image to be center-bottom cropped
        dim: dimensions (width, height) to be cropped
        """
        width, height = img.shape[1], img.shape[0]

        # process crop width and height for max available dimension
        crop_width = dim[0] if dim[0]<img.shape[1] else img.shape[1]
        crop_height = dim[1] if dim[1]<img.shape[0] else img.shape[0] 
        mid_x, mid_y = int(width/2), int(height/2)
        cw2, ch2 = int(crop_width/2), int(crop_height/2) 
        crop_img = img[mid_y:mid_y+2*ch2, mid_x-cw2:mid_x+cw2]
        return crop_img

##################

class FileUtils:
    def read_text_file(file_path):
        with open(file_path, 'r') as file:
            data = file.read()
        return data

    def write_text_file(file_path, stringa):
        with open(file_path, 'w') as file:
            file.write(stringa)

    def save_log_robot(filename, log_data, fields):
        # Save to CSV
        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(fields)
            writer.writerows(log_data)

        logger.info(f"Robot data saved to {filename}")

    def save_log_assembly(filename, log_data, log_name):
        # Save to CSV
        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)
            for i in range(len(log_data)):
                writer.writerow([log_name[i], *log_data[i]])

        logger.info(f"Assembly data saved to {filename}")
        
##################

class KnowledgeBase():

    def __init__(self, path):
        # 1. Initialize the Knowledge Base file
        # This creates a file named 'robot_kb.json' in your folder
        self.kb = TinyDB(os.path.join(path, 'robot_kb.json'))
        self.UseCases = Query()

    def generate_use_case_hash(self, file_path):
        """Creates a unique fingerprint for your assembly file."""
        with open(file_path, "rb") as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()
        return file_hash

    def search_assembly_data(self, task_file_path):
        # Generate the ID for this specific assembly use case
        use_case_id = self.generate_use_case_hash(task_file_path)

        # 2. THE SEARCH: Check if this ID already exists in our 'db'
        match = self.kb.search(self.UseCases.id == use_case_id)

        return use_case_id, match

    def insert_assembly_data(self, use_case_id, use_case, agent, file_path, assembly_data):
        # 3. THE STORAGE: Save the results so we never run the agents for this file again
        self.kb.insert({
            'id': use_case_id,
            'file_name': file_path,
            'use_case': use_case,
            'agent': agent,
            'data': assembly_data
        })
        logger.info(">>> [KB UPDATE]: Data stored for future experiments.")


##################

class GeneralUtils:

    def print_sequence(arr, sep):
        logger.info(*arr, sep=sep)

    def isEqualSet(set1:set, set2:set):
        return set1 == set2

    def setDifference(set1:set, set2:set):
        l1 = set1.difference(set2)
        l2 = set2.difference(set1)
        return l1.union(l2)
    
    def parse_args(args):
        """Parse command line parameters

        Args:
        args ([str]): command line parameters as list of strings

        Returns:
        :obj:`argparse.Namespace`: command line parameters namespace
        """
        parser = argparse.ArgumentParser(
            description="Experiment run")
        parser.add_argument(
            "-ip",
            "--robot_ip",
            dest="ip",
            help="IP address of the UR robot",
            type=str,
            default='localhost',
            metavar="<IP address of the UR robot>")
        parser.add_argument(
            "-top_id",
            "--top_camera_id",
            dest="top_id",
            help="ID of top view camera",
            type=str,
            metavar="<ID of top view camera>")
        parser.add_argument(
            "-side_id",
            "--side_camera_id",
            dest="side_id",
            help="ID of side view camera",
            type=str,
            metavar="<ID of side view camera>")
        parser.add_argument(
            "-o1",
            "--output_robot",
            dest="output_robot",
            help="data output (.csv) file to write to (default is \"robot_data.csv\")",
            type=str,
            default="robot_data.csv",
            metavar="<data output file>")
        parser.add_argument(
            "-o2",
            "--output_assembly",
            dest="output_assembly",
            help="data output (.csv) file to write to (default is \"assembly_data.csv\")",
            type=str,
            default="assembly_data.csv",
            metavar="<data output file>")
        parser.add_argument(
            "-f",
            "--frequency",
            dest="frequency",
            help="the frequency in Hz at which the data is sampled (default is 125Hz)",
            type=float,
            default=125.0,
            metavar="<frequency>")
        parser.add_argument(
            "-u",
            "--use_case",
            dest="use_case",
            help="Use-case or name of the experiment (corresponds to the experiment directory)",
            type=str)
        parser.add_argument(
            "-l",
            "--language",
            dest="language",
            default='english',
            choices=['italian', 'english', 'french'],
            help='Choose the interaction language (choices: %(choices)s, default: %(default)s)')
        parser.add_argument(
            "--check_state",
            dest="check_state",
            help="In case you want to check if assembly step is valid (Validation agent enabled)",
            action="store_true")
        parser.add_argument(
            "--save_log",
            dest="save_log",
            help="In case you want to save the robot log and assembly step data",
            action="store_true")
        parser.add_argument(
            "--demo",
            dest="demo",
            help="All robot/vlm outputs are simulated",
            action="store_true")
        parser.add_argument(
            "--extract_features",
            dest="extract_features",
            help="Extract component and task features (Component and Task agents enabled)",
            action="store_true")

        return parser.parse_args(args)