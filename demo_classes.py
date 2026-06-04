from types import SimpleNamespace as sn
import numpy as np

import logging
logger = logging.getLogger(__name__)

DEMO_ProductFormat = lambda x: sn(
    ID = ["1", "2", "3", "4"],
    description = ["desc1", "desc2", "desc3", "desc4"],
    quantity = [1, 1, 1, 1],
    color = ["red", "green", "blue", "yellow"],
)

DEMO_TaskFormat = lambda x: sn(
    required_components = ["1", "2", "3", "4"],
    dependencies = [[], ["1"], ["1"], ["1"]],
    valid_sequence = ["1"],
)

DEMO_CheckerFormat = lambda x: sn(
    valid_state = True,
    recover_instruction = "None"
)

DEMO_RecognitionFormat = lambda x: sn(
    recognized_components = []
)

DEMO_PredictionFormat = lambda x: sn(
    next_component = "@@@",
    instruction = "put @@@ on the table"
)

# DEMO_PredictionFormat = lambda x: sn(
#     next_component = "Chassis",
#     instruction = "Place the chassis flat on the table, oriented with front facing you"
# )

DEMO_InstructionFormat = lambda x: sn(
    instruction = "Place the chassis flat on the table, oriented with front facing you"
)

DEMO_mapping = {
    "ProductFormat": DEMO_ProductFormat,
    "TaskFormat": DEMO_TaskFormat,
    "CheckerFormat": DEMO_CheckerFormat,
    "RecognitionFormat": DEMO_RecognitionFormat,
    "PredictionFormat": DEMO_PredictionFormat,
    "InstructionFormat": DEMO_InstructionFormat,
    "none": lambda x: "hi"
}

class DEMO_RealSenseCamera:
    def __init__(self,
                 device_id,
                 width=1280,
                 height=720,
                 fps=30):
        self.device_id = device_id
        self.width = width
        self.height = height
        self.fps = fps

        self.pipeline = None
        self.scale = None
        self.intrinsics = None

    def __del__(self):
        logger.info(f"Camera with id:{self.device_id} disconnected.")

    def check_available_devices():
        connect_device = []
        logger.info(connect_device)

    def connect(self):
        # Start and configure
        logger.info("device enabled!!")
        logger.info(f"Camera with id:{self.device_id} connected.")
        return 

    def get_image_bundle(self):
        
        color_image = np.zeros((self.width, self.height,3)).astype("float32")
        return {
            'rgb': color_image,
            # 'depth': depth_image
        }


class DEMO_RobotController():
    def __init__(self, ip_address, do_open=0, do_close=1) -> None:
        self.ip_address = ip_address
        self.rtde_frequency = 500.0
        self.rtde_c = None
        # self.rtde_c = RTDEControl(self.ip_address)
        self.rtde_r = None
        self.rtde_io = None
        self.openGripperDO = do_open
        self.closeGripperDO = do_close

    def __del__(self):
        logger.info("Robot disconnected.")
        

    def send_pose(self, pose, speed=0.25, acceleration=1.2, epsilon=0.001, asynchronous = False, verbose=False):
        logger.info("Goal pose reached")

    def send_waypoints(self, waypoints, epsilon=0.05, asynchronous = False, verbose=False):
        logger.info("Goal pose reached")

    def send_joints(self, joint_angles, speed=1.05, acceleration=1.4, epsilon=0.001, asynchronous = False, verbose=False):
        logger.info("Goal joints reached")

    def get_tcp_pose(self):
        return [0]*6
    
    def get_tcp_vel(self):
        return [0]*6
    
    
    def get_tcp_acc(self):
        return [0] * 6  # Fallback if not available
    
    def get_tcp_force(self):
        return [0]*6

    def get_joint_positions(self):
        return [0]*6

    def get_joint_vel(self):
        return [0]*6
    
    def get_joint_acc(self):
        return [0]*6
    
    def get_joint_current(self):
        return [0]*6

    def open_gripper(self, mode, verbose=False):
        logger.info("Gripper opened.")

    def close_gripper(self, mode, verbose=False):
        logger.info("Gripper closed.")


    def pick(self, gripper_mode, object_pose, offset, speed=0.25, acceleration=1.2, asynchronous = False):
        return


    def place(self, gripper_mode, delivery_pose, offset, speed=0.25, acceleration=1.2, asynchronous = False):
        return

    def go_home(self, home_joints, speed=1.05, acceleration=1.4, asynchronous = False):
        return

class DEMO_client():
    def __init__(self, *args, **kwargs):
        self.counter = 0
        self.beta = sn()
        self.beta.chat = sn()
        self.beta.chat.completions = sn()
        self.beta.chat.completions.parse = self.parse
        return

    def parse(self, *args, **kwargs):

        if "response_format" in kwargs:
            response_format = kwargs["response_format"].__name__
        else:
            response_format = "none"
        
        parsed_obj = DEMO_mapping[response_format](None)

        if response_format == "RecognitionFormat":
            parsed_obj.recognized_components = [str(i) for i in range(1,self.counter+1)]
        elif response_format == "PredictionFormat":
            self.counter += 1
            logger.info(self.counter)
            parsed_obj.next_component = parsed_obj.next_component.replace("@@@", str(self.counter))
            parsed_obj.instruction = parsed_obj.instruction.replace("@@@", str(self.counter))
                
        
        message = sn()
        message.content = f"response {self.counter} (content)"
        message.parsed = parsed_obj
        message_obj = sn()
        message_obj.message = message
        choices = [message_obj]
        response = sn()
        response.choices = choices

        logger.info(response)

        return response

    