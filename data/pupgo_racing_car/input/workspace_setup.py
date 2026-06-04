# object poses in cm wrt to workspace (top-right corner)
# at first index we have the object poses
# at second index we have the boolean var in case the same multiple objects must be given to the human at the same time
# at third index we have the gripper open mode ("max" = 100mm, "mid" = 80mm, "min" = 55mm)
object_positions = {}                                          

object_positions["1"] = [[[23.3, 14.7, -0.88]], False, "max"]                                  # 1 chassis
object_positions["2"] = [[[15.4, 34.8, -0.1]], False, "mid"]                                   # 2 engine
object_positions["3"] = [[[36.3, 14.7, -0.55]], False, "max"]                                    # 3 body
object_positions["4"] = [[[6, 44.9, 0.0], [16, 44.9, 0.0], 
                          [26, 44.9, 0.0], [36, 44.9, 0.0]], True, "min"]                     # 4 wheels

object_positions["5"] = [[[3.6, 34.8, -0.1]], False, "mid"]                                    # 5 intake
object_positions["6"] = [[[39, 34.8, -0.1]], False, "min"]                                   # 6 front bumber
object_positions["7"] = [[[9.8, 21, -0.25]], False, "mid"]                                    # 7 roof
object_positions["8"] = [[[27.2, 34.8, -0.1]], False, "max"]                                     # 8 spoiler

object_positions["9"] = [[[5, 9.2, 0.65], [14, 9.2, 0.65]], True, "tiny"]                                     # 9 lateral bumpers


pose_workspace_base = [16.8, -10.8, 0] # pose in cm of the workspace (top-right corner) wrt robot base

delivery_pose = [51, 37.3, 2.7] # delivery pose in cm wrt to workspace (top-right corner)

tool_orientation = [0, 180, 0] # in deg

home_joints = [20.3, -117.4, 113.2, -84.5, -90.6, -20.6] # in deg

PICK_HEIGHT = 8 # in cm