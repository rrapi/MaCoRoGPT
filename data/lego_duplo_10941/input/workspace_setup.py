# object poses in cm wrt to workspace (top-right corner)
# at first index we have the object poses
# at second index we have the boolean var in case the same multiple objects must be given to the human at the same time
object_positions = {}                                          

object_positions["6056475"] = [[[36, 9.6, 0.45]], False, "min"]                                  # brick 1
object_positions["6286272"] = [[[26, 9.6, 0.45]], False, "min"]                                   # brick 2
object_positions["6056492"] = [[[16, 9.6, 0.45]], False, "min"]                                    # brick 3
object_positions["6330455"] = [[[6, 9.6, 0.45]], False, "min"]                                   # brick 4

object_positions["6330456"] = [[[36, 14.7, 0.45]], False, "min"]                                    # brick 5
object_positions["4648231"] = [[[26, 14.7, 0.45]], False, "min"]                                   # brick yellow
object_positions["6330458"] = [[[16, 14.7, 0.45]], False, "min"]                                    # gift blue
object_positions["6226661"] = [[[6, 14.7, 0.45]], False, "min"]                                     # gift white

object_positions["4610745"] = [[[36, 24.8, 0.45]], False, "mid"]                                     # red vagon
object_positions["6330459"] = [[[26, 24.8, 0.45]], False, "min"]                                       # black engine
object_positions["4648238"] = [[[16, 24.8, 0.45]], False, "mid"]                                    # yellow dome
object_positions["6335170"] = [[[6, 24.8, 0.45]], False, "mid"]                                     # blue cupcake

object_positions["6192849"] = [[[36, 37.1, 0.45]], False, "tiny"]                                     # flame
object_positions["6335178"] = [[[26, 37.1, 0.45]], False, "min", "6086771"]                          # red train base
object_positions["6086771"] = [[[16, 37.1, 0.45], [6, 37.1, 0.45]], False, "min", "6335178"]         # yellow train base


pose_workspace_base = [16.8, -10.8, 0] # pose in cm of the workspace (top-right corner) wrt robot base

delivery_pose = [51, 37.3, 2.7] # delivery pose in cm wrt to workspace (top-right corner)

tool_orientation = [0, 180, 0] # in deg

home_joints = [20.3, -117.4, 113.2, -84.5, -90.6, -20.6] # in deg

PICK_HEIGHT = 8 # in cm