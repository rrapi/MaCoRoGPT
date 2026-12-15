# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from utils import *
# import env.setup as setup
import importlib
from robot_controller import RobotController, Pose

class Env():
    def __init__(self, home_joints, delivery_pose, object_positions, pose_workspace_base):
        self.home_joints = home_joints
        self.delivery_pose = delivery_pose
        self.object_positions = object_positions
        self.pose_workspace_base = pose_workspace_base

    def fromWorkspaceToRobotBase(self, Pws):
        return [self.pose_workspace_base[0]-Pws[0], self.pose_workspace_base[1]-Pws[1], self.pose_workspace_base[2]+Pws[2]] 


def main(args):
    
    args                            = GeneralUtils.parse_args(args)
    robot_ip                        = args.ip
    USE_CASE                        = args.use_case
    DATA_DIR                        = 'data'                            
    EXP_DIR                         = USE_CASE.replace(" ", "_")
    setup                           = importlib.import_module(f"{DATA_DIR}.{EXP_DIR}.input.workspace_setup")
    
    env = Env(home_joints=setup.home_joints, delivery_pose=setup.delivery_pose, object_positions=setup.object_positions, pose_workspace_base=setup.pose_workspace_base)

    UR5e = RobotController(robot_ip, do_open=0, do_close=1)
    UR5e.open_gripper()
    UR5e.send_joints(PoseUtils.array_deg_to_rad(env.home_joints))

    # components = ["6056475","6286272","6056492","6330455","6330456","4648231","6330458","6226661","4610745","6330459","4648238","6335170","6192849","6335178","6086771"]
    # components = ["1","2","3","4","5","6","7","8","9"]

    for component in [*env.delivery_pose.keys()]:

        print(f"Going to component with ID: {component}")

        bring_components = len(env.object_positions[component][0]) > 0

        while bring_components:

            try:
                pose_cm = env.object_positions[component][0].pop(0)
            except IndexError:
                print(f"[Warning] No more poses available for key: '{component}'")
                continue
            except KeyError:
                print(f"[Warning] Key '{component}' not found in positions dictionary.")
                continue
            except TypeError as e:
                print(f"Invalid data format: {e}")
                continue

            print(f"Pose: {pose_cm}")
            pose_m = PoseUtils.array_cm_to_m(env.fromWorkspaceToRobotBase(pose_cm))

            object_pose =  np.append(pose_m, PoseUtils.array_deg_to_rad(setup.tool_orientation)).tolist()

            target_pose = Pose(*object_pose)
            offset = [0, 0, PoseUtils.cm_to_m(setup.PICK_HEIGHT)]

            target_pose.set_x(target_pose.x + offset[0])
            target_pose.set_z(target_pose.z + offset[2])

            UR5e.send_pose(target_pose.get_pose())

            bring_components = len(env.object_positions[component][0]) > 0

            print("Press [ENTER] key to proceed...")
            input()

            if not env.object_positions[component][1]:
                break
            # elif bring_components:
            #     print("Press [ENTER] key to proceed...")
            #     input()
            # else:
            #     pass


            


        # print("Press [ENTER] key to proceed...")
        # input()
    
    

if __name__ == '__main__':
   main(sys.argv[1:])
