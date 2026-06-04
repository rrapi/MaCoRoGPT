import matplotlib.pyplot as plt
import numpy as np
try:
    import pyrealsense2 as rs
    DEMO = False
except ImportError:
    print("! no pyrealsense2 library, program should run in demo mode")
    DEMO = True

import logging
logger = logging.getLogger(__name__)

class RealSenseCamera:
    def __init__(self,
                 device_id,
                 dist_m=1.0,
                 bg_color=(0, 255, 0),
                 width=1280,
                 height=720,
                 fps=30):
        """
        dist_m: distance threshold in meters.
        bg_color: BGR tuple for background color (OpenCV format).
        """
        self.dist_m = dist_m
        self.bg_color = bg_color

        self.device_id = device_id
        self.width = width
        self.height = height
        self.fps = fps

        self.pipeline = None
        self.scale = None
        self.intrinsics = None

    def __del__(self):
        self.pipeline.stop()
        logger.info(f"Camera with id:{self.device_id} disconnected.")

    def check_available_devices():
        connect_device = []
        for d in rs.context().devices:
            if d.get_info(rs.camera_info.name).lower() != 'platform camera':
                serial = d.get_info(rs.camera_info.serial_number)
                product_line = d.get_info(rs.camera_info.product_line)
                device_info = (serial, product_line)  # (serial_number, product_line)
                connect_device.append(device_info[0])
        print(connect_device)

    def connect(self):
        # Start and configure
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_device(self.device_id)  
        logger.info("device enabled!!")
       
        # self.config.enable_stream(rs.stream.color, self.width, self.height, rs.format.rgb8, self.fps)
        # self.config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        self.config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        self.profile = self.pipeline.start(self.config)

        # Depth scale to convert depth values to meters
        depth_sensor = self.profile.get_device().first_depth_sensor()  
        # depth_sensor.set_option(rs.option.emitter_enabled, 1)
        # depth_sensor.set_option(rs.option.laser_power, 150)   # max 360 depending on model
        # depth_sensor.set_option(rs.option.visual_preset, 3)  # High Accuracy
        # depth_sensor.set_option(rs.option.visual_preset, 4)  # High Density
        
        # Set the exposure anytime during the operation
        # depth_sensor.set_option(rs.option.exposure, 150000)
        depth_scale = depth_sensor.get_depth_scale()
        # print("Depth Scale is: " , depth_scale)

        # Precompute threshold in depth units
        self.dist_units = self.dist_m / depth_scale       
        # self.dist_units = int(self.dist_m / depth_scale)


        # Align depth to color
        align_to = rs.stream.color
        self.align = rs.align(align_to)

        # # Determine intrinsics
        # rgb_profile = self.profile.get_stream(rs.stream.color)
        # self.intrinsics = rgb_profile.as_video_stream_profile().get_intrinsics()

        # # Determine depth scale
        # self.scale = self.profile.get_device().first_depth_sensor().get_depth_scale()
        
        for i in range(50):
            frames = self.pipeline.wait_for_frames()
        
        logger.info(f"Camera with id:{self.device_id} connected.")
        return 

    def get_image_bundle(self):

        frames = self.pipeline.wait_for_frames()

        #color_frame = frames.get_color_frame()
        #depth_frame = frames.get_depth_frame()

        aligned_frames = self.align.process(frames)

        color_frame = aligned_frames.get_color_frame()
        color_image = np.asanyarray(color_frame.get_data())

        # aligned_depth_frame = aligned_frames.get_depth_frame()
        # depth_image = np.asarray(aligned_depth_frame.get_data(), dtype=np.float32)
        # depth_image *= self.scale
        # depth_image = np.expand_dims(depth_image, axis=2)

        return {
            'rgb': color_image,
            # 'depth': depth_image
        }
    
    def get_frame(self):
        """
        Grab one frame, apply depth-based background replacement, and
        return the processed BGR image (numpy array).
        """
        # Wait for a coherent pair of frames
        for i in range(5):
            frames = self.pipeline.wait_for_frames()

        # Align
        aligned_frames = self.align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        if not depth_frame or not color_frame:
            return None
        
        hole_filling = rs.hole_filling_filter()
        spatial = rs.spatial_filter()
        temporal = rs.temporal_filter()

        depth_frame = spatial.process(depth_frame)
        depth_frame = temporal.process(depth_frame)
        depth_frame = hole_filling.process(depth_frame)

        # Convert to numpy
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())

        print(depth_image.shape, color_image.shape)
        print("Depth stats:", np.min(depth_image), np.max(depth_image), np.mean(depth_image))

        # Remove background - Set pixels further than dist_units to grey
        grey_color = 153
        depth_image_3d = np.dstack((depth_image,depth_image,depth_image)) #depth image is 1 channel, color is 3 channels
        bg_removed = np.where((depth_image_3d > self.dist_units) | (depth_image_3d <= 0), grey_color, color_image)


        # # Mask: background = pixels with depth >= dist OR no depth (0)
        # mask_bg = np.logical_or(depth_image >= self.dist_units,
        #                         depth_image == 0)

        # # Output = color image with background replaced
        # result = color_image.copy()
        # result[mask_bg] = self.bg_color

        # return result, depth_image

        return bg_removed, depth_image



if DEMO:
    from demo_classes import DEMO_RealSenseCamera
    RealSenseCamera = DEMO_RealSenseCamera

if __name__ == '__main__':
    cam = RealSenseCamera(device_id='046122251438')
    cam.connect()
    i=0
    while i<2:
        images = cam.get_image_bundle()

        rgb = images['rgb']
 
        i=i+1
