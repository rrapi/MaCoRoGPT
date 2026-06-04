import logging
logger = logging.getLogger(__name__)

try:
    from rtde_receive import RTDEReceiveInterface as RTDEReceive
    from rtde_control import RTDEControlInterface as RTDEControl
    from rtde_io import RTDEIOInterface as RTDEIo
    DEMO = False
except ImportError:
    logger.info("! no rtde_* library, program should run in demo mode")
    DEMO = True
    
import time
import math

class Pose():
    def __init__(self, x, y, z, rx, ry, rz) -> None:
        self.x = x
        self.y = y
        self.z = z
        self.rx = rx
        self.ry = ry
        self.rz = rz

    def set_x(self, x):
        self.x = x

    def set_y(self, y):
        self.y = y

    def set_z(self, z):
        self.z = z

    def set_rx(self, rx):
        self.rx = rx

    def set_ry(self, ry):
        self.ry = ry

    def set_rz(self, rz):
        self.rz = rz

    def get_pose(self):
        return [
            self.x,
            self.y,
            self.z,
            self.rx,
            self.ry,
            self.rz
        ]
    
    def __str__(self):
        return f"{self.get_pose()}"
    
def targetPoseReached(curr_pose:Pose, goal_pose:Pose, epsilon):
    return math.sqrt((goal_pose.x-curr_pose.x)**2 + (goal_pose.y-curr_pose.y)**2 + (goal_pose.z-curr_pose.z)**2) < epsilon


class RobotController():
    def __init__(self, ip_address, do_open_max=0, do_open_mid=1, do_open_min=2, do_open_tiny=4, do_close=3) -> None:
        self.ip_address = ip_address
        self.rtde_frequency = 500.0
        self.rtde_c = RTDEControl(self.ip_address, self.rtde_frequency, RTDEControl.FLAG_USE_EXT_UR_CAP)
        self.rtde_r = RTDEReceive(self.ip_address)
        self.rtde_io = RTDEIo(self.ip_address)
        self.openGrippeTinyDO = do_open_tiny
        self.openGrippeMinDO = do_open_min
        self.openGrippeMidDO = do_open_mid
        self.openGrippeMaxDO = do_open_max
        self.closeGripperDO = do_close

    def __del__(self):
        self.rtde_c.disconnect()
        self.rtde_r.disconnect()
        self.rtde_io.disconnect()
        logger.info("Robot disconnected.")
        

    def send_pose(self, pose:Pose, speed=0.25, acceleration=1.2, epsilon=0.001, asynchronous = False, verbose=False):
        if self.rtde_c.isConnected():
            self.rtde_c.moveL(pose, speed, acceleration, asynchronous)
            # while not targetPoseReached(Pose(*self.get_tcp_pose()), Pose(*pose), epsilon):
            #     pass
            if verbose:
                logger.info(f"Goal pose {pose} reached.")

    def send_waypoints(self, waypoints, epsilon=0.05, asynchronous = False, verbose=False):
        if self.rtde_c.isConnected():
            self.rtde_c.moveL(waypoints, asynchronous)
            target_pose = waypoints[-1][:6]
            while not targetPoseReached(Pose(*self.get_tcp_pose()), Pose(*target_pose), epsilon):
                pass
            if verbose:
                logger.info(f"Path executed.")

    # def isTargetPoseReached(self, target_pose, epsilon):
    #     curr_pose = self.get_tcp_pose()



    def send_joints(self, joint_angles, speed=1.05, acceleration=1.4, epsilon=0.001, asynchronous = False, verbose=False):
        if self.rtde_c.isConnected():
            self.rtde_c.moveJ(joint_angles, speed, acceleration, asynchronous)
            # while not self.rtde_c.isSteady():
            #     pass
            if verbose:
                logger.info(f"Goal joints {joint_angles} reached")

    def get_tcp_pose(self):
        if self.rtde_r.isConnected():
            return self.rtde_r.getActualTCPPose()
        return None
    
    def get_tcp_vel(self):
        if self.rtde_r.isConnected():
            return self.rtde_r.getActualTCPSpeed()
        return None
    
    
    def get_tcp_acc(self):
        if self.rtde_r.isConnected():
            try:  
                return self.rtde_r.getTargetTCPAcceleration()
            except:
                return [0] * 6  # Fallback if not available
        return None
    
    def get_tcp_force(self):
        if self.rtde_r.isConnected():
            return self.rtde_r.getActualTCPForce()
        return None

    def get_joint_positions(self):
        if self.rtde_r.isConnected():
            return self.rtde_r.getActualQ()
        return None

    def get_joint_vel(self):
        if self.rtde_r.isConnected():
            return self.rtde_r.getActualQd()
        return None
    
    def get_joint_acc(self):
        if self.rtde_r.isConnected():
            return self.rtde_r.getTargetQdd()
        return None
    
    def get_joint_current(self):
        if self.rtde_r.isConnected():
            return self.rtde_r.getActualCurrent()
        return None

    def open_gripper(self, mode, verbose=False):
        if mode == "max":
            do = self.openGrippeMaxDO
        elif mode == "mid":
            do = self.openGrippeMidDO
        elif mode == "min":
            do = self.openGrippeMinDO
        elif mode == "tiny":
            do = self.openGrippeTinyDO
        else:
            do = self.openGrippeMaxDO
            logger.warning(f"Unknown Digital Output: {mode} (default 'max').")
            
        if not self.rtde_r.getDigitalOutState(do):
            self.rtde_io.setStandardDigitalOut(do, True)
            time.sleep(0.01)
            while self.rtde_r.getDigitalOutState(do):
                pass
            if verbose:
                logger.info(f"Gripper opened with {mode} mode.")

    def close_gripper(self, verbose=False):
        if not self.rtde_r.getDigitalOutState(self.closeGripperDO):
            self.rtde_io.setStandardDigitalOut(self.closeGripperDO, True)
            time.sleep(0.01)
            while self.rtde_r.getDigitalOutState(self.closeGripperDO):
                pass
            if verbose:
                logger.info("Gripper closed.")


    def pick(self, gripper_mode, object_pose:Pose, offset, speed=0.25, acceleration=1.2, asynchronous = False):
        self.open_gripper(mode=gripper_mode)
        # object_pose.set_x(object_pose.x + offset[0])
        # object_pose.set_y(object_pose.y + offset[1])
        object_pose.set_z(object_pose.z + offset[2])

        self.send_pose(object_pose.get_pose(), speed=speed, acceleration=acceleration, asynchronous=asynchronous)

        object_pose.set_z(object_pose.z - offset[2])

        # check stopped gripper

        self.send_pose(object_pose.get_pose(), speed=speed, acceleration=acceleration, asynchronous=asynchronous)

        self.close_gripper()

        object_pose.set_z(object_pose.z + offset[2])
        self.send_pose(object_pose.get_pose(), speed=speed, acceleration=acceleration, asynchronous=asynchronous)


    def place(self, gripper_mode, delivery_pose:Pose, offset, speed=0.25, acceleration=1.2, asynchronous = False):
        delivery_pose.set_z(delivery_pose.z + offset[2])
        self.send_pose(delivery_pose.get_pose(), speed=speed, acceleration=acceleration, asynchronous=asynchronous)
        
        delivery_pose.set_z(delivery_pose.z - offset[2])
        self.send_pose(delivery_pose.get_pose(), speed=speed, acceleration=acceleration, asynchronous=asynchronous)
        
        self.open_gripper(mode=gripper_mode)

        delivery_pose.set_z(delivery_pose.z + offset[2])
        self.send_pose(delivery_pose.get_pose(), speed=speed, acceleration=acceleration, asynchronous=asynchronous)
        # self.send_joints(home_joints)

    def go_home(self, home_joints, speed=1.05, acceleration=1.4, asynchronous = False):
        self.send_joints(home_joints, speed=speed, acceleration=acceleration, asynchronous=asynchronous)

    
if DEMO:
    from demo_classes import DEMO_RobotController
    RobotController = DEMO_RobotController

# if __name__ == "__main__":

#     UR5e = RobotController("172.16.0.2", 0, 1)
#     UR5e.close_gripper()
#     UR5e.open_gripper()

#     curr_pose = UR5e.get_tcp_pose()
#     print(f'Current pose: {curr_pose}')
#     next_pose = curr_pose.copy()
#     next_pose[2] = next_pose[2] - 0.1
#     print(f'Next pose: {next_pose}')
#     UR5e.send_pose(next_pose)

#     curr_joints = UR5e.get_joint_positions()
#     print(f'Current joints: {curr_joints}')