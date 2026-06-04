# -*- coding: utf-8 -*-
import sys
from utils import *
from reverse import *
from logger import LOGGER
import logging
import agents
import importlib
import constants
import os
import textwrap
import matplotlib
import matplotlib.pyplot as plt
from plotter import NBPlot
import time
from datetime import datetime
import cv2


try:
    import winsound
except ImportError:
    def playsound(freq, duration):
        os.system('play -n synth %s sin %s' % (duration/1000, freq))
        # os.system('play -nq -t alsa synth {} sine {}'.format(duration/1000, freq))
else:
    def playsound(freq, duration):
        winsound.Beep(freq, duration)
    

class Env():
    def __init__(self, home_joints, delivery_pose, object_positions, pose_workspace_base):
        self.home_joints = home_joints
        self.delivery_pose = delivery_pose
        self.object_positions = object_positions
        self.pose_workspace_base = pose_workspace_base

    def fromWorkspaceToRobotBase(self, P_ws):
        return [self.pose_workspace_base[0]-P_ws[0], self.pose_workspace_base[1]-P_ws[1], self.pose_workspace_base[2]+P_ws[2]]



def main(args, user_id, test_name):
    """Main entry point allowing external calls

    Args:
      args ([str]): command line parameter list
    """

    os.environ["OPENAI_API_KEY"]    = constants.APIKEY

    args                            = GeneralUtils.parse_args(args)
    robot_ip                        = args.ip
    robot_data                      = args.output_robot
    top_camera_id                   = args.top_id
    side_camera_id                  = args.side_id
    assembly_data                   = args.output_assembly
    check_state                     = args.check_state
    extract_features                = args.extract_features
    save_log                        = args.save_log
    language                        = args.language
    sampling_frequency              = args.frequency
    sampling_period                 = 1.0 / sampling_frequency
    DATA_DIR                        = 'data'                            
    USE_CASE                        = args.use_case.replace(" ", "_").lower()
    setup                           = importlib.import_module(f"{DATA_DIR}.{USE_CASE}.input.workspace_setup")
    DEMO                            = args.demo

    
    cwd                                 = os.getcwd()
    input_path                          = os.path.join(cwd, DATA_DIR, USE_CASE, 'input')
    output_path                         = os.path.join(cwd, DATA_DIR, USE_CASE, 'output')

    test_path = os.path.join(output_path, user_id, test_name)
    if not os.path.isdir(test_path):
        os.makedirs(test_path)

    
    robot_log_file                      = os.path.join(test_path, robot_data)
    assembly_log_file                   = os.path.join(output_path, assembly_data)
    sequence_images_path                = os.path.join(test_path, 'Assembly_sequence_images')
    if not os.path.isdir(sequence_images_path):
        os.makedirs(sequence_images_path)

    logger = logging.getLogger(__name__)
    
    instructions_path                   = os.path.join(input_path, 'visual_instructions')

    def extract_integer(filename):
        return int(filename.split('.')[0].split('_')[1])
    
    for ext in [".png", ".jpg"]:
        file_components = os.path.join(input_path, f"components{ext}")
        if os.path.isfile(file_components):
            base64_image_component_list = ImageUtils.encode_image(file_components)
            break
    else:
        raise FileNotFoundError("components.(png/jpg) not found")
    
    for ext in [".png", ".jpg"]:
        file_final_instruction = os.path.join(instructions_path, f"final_instruction{ext}")
        final_instruction_exist = os.path.isfile(file_final_instruction)
        if final_instruction_exist:
            break
    
    task_files                          = sorted([e for e in os.listdir(instructions_path) if 'task' in e], key=extract_integer)
    result_files                        = sorted([e for e in os.listdir(instructions_path) if 'result' in e], key=extract_integer)

    
    if DEMO:
        from demo_classes import DEMO_RealSenseCamera as RealSenseCamera
        from demo_classes import DEMO_RobotController as RobotController
        from demo_classes import DEMO_client
        from robot_controller import Pose
    else:
        from camera import RealSenseCamera
        from robot_controller import RobotController, Pose
        from openai import OpenAI
    

    camera1=RealSenseCamera(
        device_id=top_camera_id,
        # device_id='109122072393',
        # width=640,
        # height=480,
        # fps = 15
        )
    camera1.connect()

    camera2=RealSenseCamera(
        device_id=side_camera_id,
        # device_id='043322071223',
        # width=640,
        # height=480,
        # fps = 15
        )
    camera2.connect()

    product               = agents.SceneAgent(name=args.use_case)
    task                  = agents.TaskAgent(name="assembly", domain="manufacturing")
    checker               = agents.CheckerAgent()
    recognition           = agents.RecognitionAgent()
    prediction            = agents.PredictionAgent()

    env = Env(home_joints=setup.home_joints, delivery_pose=setup.delivery_pose, object_positions=setup.object_positions, pose_workspace_base=setup.pose_workspace_base)

    pl = NBPlot(language)

    UR5e = RobotController(robot_ip)
    UR5e.send_joints(PoseUtils.array_deg_to_rad(env.home_joints), asynchronous=True)
    UR5e.open_gripper(mode="mid")

    delivery_pose_tmp = np.append(PoseUtils.array_cm_to_m(env.fromWorkspaceToRobotBase(env.delivery_pose)), PoseUtils.array_deg_to_rad(setup.tool_orientation)).tolist()

    if DEMO:
        client = DEMO_client()
    else:
        client = OpenAI()

    model = "gpt-5.1"

    robot_kb = KnowledgeBase(os.path.join(cwd, DATA_DIR))

    # Get current date
    now = datetime.now()
    current_date = now.strftime("%d/%m/%Y")  # Format it as Day/Month/Year

    #### START
    if DEMO: logger.info("       DEMO | cameras setup, next step is running scene_perception")

    log_obj = LOGGER(sampling_period, UR5e, user_id, test_name, model, current_date)
    log_obj.start_log()

    logger.info(f"User ID: {user_id}")
    logger.info(f"Experiment: {test_name}")
    logger.info(f"LLM: {model}")
    logger.info(f"Date: {current_date}")

    if extract_features:
        logger.info(">>> Running LLM Agent...")
        t1_scene = time.time() - log_obj.t_start
        product.extractAvailableComponents(client, model, base64_image_component_list)
        t2_scene = time.time() - log_obj.t_start

        log_obj.scene_agent_time.append([t1_scene, t2_scene])
        log_obj.agent_time.append([log_obj.id, log_obj.test, log_obj.model, log_obj.date, t1_scene, "Scene", "", round(t2_scene-t1_scene, 5)]) # [timestamp, agent, component, time]
    else:
        task_id, match = robot_kb.search_assembly_data(file_components)
        print(match)
        if match:
            logger.info(">>> [KB HIT]: Same use case found. Retrieving existing agent data.")
            assert match[0]['use_case'] == USE_CASE
            assert match[0]['agent'] == "Scene"
            if isinstance(match[0]['data'], str):
                scene_raw_data = json.loads(match[0]['data'])
            else:
                scene_raw_data = match[0]['data']
            product.set_status("", agents.ProductFormat(**scene_raw_data))
        else:
            logger.info(">>> [KB MISS]: New use case detected. Running LLM Agent...")
            t1_scene = time.time() - log_obj.t_start
            product.extractAvailableComponents(client, model, base64_image_component_list)
            t2_scene = time.time() - log_obj.t_start
            log_obj.scene_agent_time.append([t1_scene, t2_scene])
            log_obj.agent_time.append([log_obj.id, log_obj.test, log_obj.model, log_obj.date, t1_scene, "Scene", "", round(t2_scene-t1_scene, 5)]) # [timestamp, agent, component, time]
            robot_kb.insert_assembly_data(task_id, USE_CASE, "Scene", file_components, product.answer)
    logger.info(product)

    if DEMO: logger.info("       DEMO | scene_perception has run! now we will start the loop on the instruction pages")

    try:
        
        for k in range(len(task_files)):
            t_task_start = time.time()
            if DEMO: logger.info(f"       DEMO | starting new task file: {task_files[k]}")

            task.reset_status()
            recognition.reset_status()
            prediction.reset_status()

            image_instructions_path             = os.path.join(instructions_path, task_files[k])
            image_instructions_img              = plt.imread(image_instructions_path)

            base64_image_visual_instructions    = ImageUtils.encode_image(image_instructions_path)
            base64_image_task_result            = ImageUtils.encode_image(os.path.join(instructions_path, result_files[k]))
        
            if DEMO: logger.info(f"       DEMO | running instruction_agent")

            if extract_features:
                logger.info(">>> Running LLM Agent...")
                t1_task = time.time() - log_obj.t_start
                task.extractTaskFeatures(client, model, base64_image_visual_instructions, product)
                t2_task = time.time() - log_obj.t_start

                log_obj.task_agent_time.append([t1_task, t2_task])
                log_obj.agent_time.append([log_obj.id, log_obj.test, log_obj.model, log_obj.date, t1_task, "Task", "", round(t2_task-t1_task, 5)])
            else:
                task_id, match = robot_kb.search_assembly_data(image_instructions_path)
                if match:
                    logger.info(">>> [KB HIT]: Same use case found. Retrieving existing agent data.")
                    assert match[0]['use_case'] == USE_CASE
                    assert match[0]['agent'] == "Task"
                    if isinstance(match[0]['data'], str):
                        task_raw_data = json.loads(match[0]['data'])
                    else:
                        task_raw_data = match[0]['data']
                    task.set_status("", agents.TaskFormat(**task_raw_data))
                else:
                    logger.info(">>> [KB MISS]: New use case detected. Running LLM Agent...")
                    t1_task = time.time() - log_obj.t_start
                    task.extractTaskFeatures(client, model, base64_image_visual_instructions, product)
                    t2_task = time.time() - log_obj.t_start

                    log_obj.task_agent_time.append([t1_task, t2_task])
                    log_obj.agent_time.append([log_obj.id, log_obj.test, log_obj.model, log_obj.date, t1_task, "Task", "", round(t2_task-t1_task, 5)])
                    robot_kb.insert_assembly_data(task_id, USE_CASE, "Task", image_instructions_path, task.answer)
            logger.info(task)


            if len(task.current_status.valid_sequence) == 0:
                logger.warning(f"Valid sequence not found for the {task.name} of the {product.name}.")

            step = 1
            brought_objec   = []
            full_set        = task.current_status.required_components
            component       = None 

            if DEMO:
                if USE_CASE == "lego_duplo_10941":
                    required_components = [
                        ["6086771", "6330459", "4610745"],
                        ["6335178", "6335170", "4648231", "4648238", "6192849"],
                        ["6086771", "6056475", "6286272", "6056492", "6330455", "6330456", "6226661"],
                    ]
                    full_set = required_components[k]

            if DEMO: logger.info(f"       DEMO | entering while loop: loop until the current instructions are finished")

            while True:

                t_step_start          = time.time()
                
                image_top                       = camera1.get_image_bundle()    
                image_side                      = camera2.get_image_bundle()

                image_top['rgb']                = ImageUtils.center_crop(image_top['rgb'], (640, 480))
                image_side['rgb']               = ImageUtils.center_bottom_crop(image_side['rgb'], (640, 480))

                cv2.imwrite(os.path.join(sequence_images_path, 'current_cam1.png'), image_top['rgb'])
                cv2.imwrite(os.path.join(sequence_images_path, f'task{k+1}-step{step}_cam1.png'), image_top['rgb'])
                base64_image_current_step1 = ImageUtils.encode_image(os.path.join(sequence_images_path, 'current_cam1.png'))
                

                cv2.imwrite(os.path.join(sequence_images_path, 'current_cam2.png'), image_side['rgb'])
                cv2.imwrite(os.path.join(sequence_images_path, f'task{k+1}-step{step}_cam2.png'), image_side['rgb'])
                base64_image_current_step2 = ImageUtils.encode_image(os.path.join(sequence_images_path, 'current_cam2.png'))


                #### CURRENT STATE VALIDATION
                if (prediction.current_status is not None) and check_state:
                    if DEMO: logger.info(f"       DEMO | running checker to see if the current state is valid")
                    
                    t1_check = time.time() - log_obj.t_start          
                    checker.isValidState( \
                        client, \
                        model, \
                        language, \
                        base64_image_current_step1, \
                        base64_image_current_step2, \
                        base64_image_task_result, \
                        task, \
                        product, \
                        prediction \
                    )
                    t2_check = time.time() - log_obj.t_start
                    log_obj.checker_agent_time.append([t1_check, t2_check])
                    log_obj.components_time[component][0].append([t1_check, t2_check])
                    log_obj.agent_time.append([log_obj.id, log_obj.test, log_obj.model, log_obj.date, t1_check, "Checker", component, round(t2_check-t1_check, 5)])
                    if not checker.current_status.valid_state:
                        t1_human = time.time() - log_obj.t_start
                        logger.info(checker)
                        
                        text_instructions = checker.current_status.recover_instruction
                        text_instructions = textwrap.wrap(text_instructions, width=50)
                        text_instructions = "\n".join(text_instructions)

                        text_instructions = f"Istruzioni: {text_instructions}"

                        pl.plot(image_instructions=image_instructions_img, instructions=text_instructions)

                        msg = pl.plot_pipe.recv()
                        if msg == "ready":
                            pass
                        t2_human = time.time() - log_obj.t_start
                        log_obj.human_time.append([t1_human, t2_human])
                        log_obj.components_time[component][4].append([t1_human, t2_human])
                        log_obj.agent_time.append([log_obj.id, log_obj.test, log_obj.model, log_obj.date, t1_human, "Human", component, round(t2_human-t1_human, 5)])

                if DEMO: logger.info(f"       DEMO | running recognition to see what's on the table")
                
        
                t1_rec = time.time() - log_obj.t_start          
                recognition.inspectAssembledComponents( \
                    llm_client=client, \
                    llm_model=model, \
                    top_view_img=base64_image_current_step1, \
                    side_view_img=base64_image_current_step2, \
                    task=task, \
                    product=product \
                )
                t2_rec = time.time() - log_obj.t_start
                log_obj.recognition_agent_time.append([t1_rec, t2_rec])
                logger.info(recognition)

                if DEMO: logger.info(f"       DEMO | running graph checker to add invisible components")
                
                t1_pred = time.time() - log_obj.t_start
                prediction.update_prediction(task_agent=task, recognition_agent=recognition)
                prediction.update_assembled_components(recognition_agent=recognition)

                if DEMO: logger.info(f"       DEMO | running planner agent to predict next components to assemble")
                
                if GeneralUtils.isEqualSet(set(prediction.assembled_components), set(task.current_status.required_components)):
                    if DEMO: logger.info(f"       DEMO | we have mounted all needed components (and exactly only the needed components)")
                    if prediction.current_status is not None:
                        prediction.update_status(None, "")
                    else:
                        t2_pred = time.time() - log_obj.t_start
                        log_obj.prediction_agent_time.append([t1_pred, t2_pred])
                        logger.info(prediction)
                        break
                else:
                    prediction.predict_next_component(task_agent=task)
                    status = {
                            "instruction": ""
                        }
                    prediction.current_status = agents.InstructionFormat(**status)
                    if prediction.next_component is not None: 
                        if len(env.object_positions[prediction.next_component][0]) == 0: 
                            log_obj.agent_time.append([log_obj.id, log_obj.test, log_obj.model, log_obj.date, t1_rec, "Recognition", '', round(t2_rec-t1_rec, 5)])
                            continue
                        prediction.generateNextInstruction(client, model, language, base64_image_visual_instructions, task, product)
              
                t2_pred = time.time() - log_obj.t_start
                log_obj.prediction_agent_time.append([t1_pred, t2_pred])

                
                if DEMO:
                    prediction.current_status.next_component = full_set[step-1]
                logger.info(prediction)
                component = prediction.next_component
            
                text_instructions = prediction.current_status.instruction

                if DEMO:
                    text_instructions = f"Next component: Chassis\nInstructions: {text_instructions}\n\nThen press Enter."
                else:
                    comp_name = product.get_info_from_ID(product.info.name, component) if component is not None else None
                    if "italian" in language:
                        text_instructions = f"Prossimo pezzo: {comp_name}\n\nIstruzioni: {text_instructions}\n\nPoi premi Invio."
                    elif "english" in language:
                        text_instructions = f"Next component: {comp_name}\n\nInstructions: {text_instructions}\n\nThen press Enter."
                    else:
                        text_instructions = f"Next component: {comp_name}\n\nInstructions: {text_instructions}\n\nThen press Enter."

                pl.plot(image_instructions=image_instructions_img, instructions=text_instructions)
                

                if not GeneralUtils.isEqualSet(set(brought_objec), set(prediction.assembled_components)):
                    diff_set = list(GeneralUtils.setDifference(set(brought_objec), set(prediction.assembled_components)))
                    logger.warning(f"The recognized processed components does not match with the brought components. Mismatch components: {diff_set}. Check the assembly process please!!!")

                if component is None:
                    if DEMO: logger.info(f"       DEMO | found no 'next_component', so breaking out of the while loop")
                    break

                assert component in full_set

               
                if component not in log_obj.components_time:
                    log_obj.components_time[component] = [[], [], [], [], [], []]   # Checker, Recognition, Prediction, Robot, Human, HRC

                log_obj.components_time[component][1].append([t1_rec, t2_rec])
                log_obj.components_time[component][2].append([t1_pred, t2_pred])

                log_obj.agent_time.append([log_obj.id, log_obj.test, log_obj.model, log_obj.date, t1_rec, "Recognition", component, round(t2_rec-t1_rec, 5)])
                log_obj.agent_time.append([log_obj.id, log_obj.test, log_obj.model, log_obj.date, t1_pred, "Prediction", component, round(t2_pred-t1_pred, 5)])

                if DEMO: logger.info(f"       DEMO | preparing to grab the needed object")

                NUM_COMPONENTS = len(env.object_positions[component][0])

                if NUM_COMPONENTS == 0: continue

                gripper_mode = env.object_positions[component][2]

                HRC_enabled = NUM_COMPONENTS > 1 and env.object_positions[component][1]

                if HRC_enabled:
                    delivery_poses_ = PoseUtils.generate_delivery_poses(setup.delivery_pose, NUM_COMPONENTS)
                else:
                    delivery_poses_ = [setup.delivery_pose]

                t1_robot = time.time() - log_obj.t_start
                for i in range(NUM_COMPONENTS):
                    pose_cm = PoseUtils.getPose(env.object_positions, component)
                    pose_m = PoseUtils.array_cm_to_m(env.fromWorkspaceToRobotBase(pose_cm))
                    object_pose =  np.append(pose_m, PoseUtils.array_deg_to_rad(setup.tool_orientation)).tolist()
                    target_pose = Pose(*object_pose)
                    offset = [0, 0, PoseUtils.cm_to_m(setup.PICK_HEIGHT)]
                    UR5e.pick(gripper_mode, target_pose, offset, speed=0.6, acceleration=1.8)

                    delivery_pose_tmp = np.append(PoseUtils.array_cm_to_m(env.fromWorkspaceToRobotBase(delivery_poses_[i])), PoseUtils.array_deg_to_rad(setup.tool_orientation)).tolist()
                    target_pose = Pose(*delivery_pose_tmp)
                    UR5e.place(gripper_mode, target_pose, [0, 0, PoseUtils.cm_to_m(setup.PICK_HEIGHT)], speed=0.6, acceleration=1.8)

                    if not HRC_enabled: break
                    if i == 0 and HRC_enabled:
                        t1_human = time.time() - log_obj.t_start

                UR5e.go_home(PoseUtils.array_deg_to_rad(env.home_joints).tolist(), speed=1.5, acceleration=3.5)
                t2_robot = time.time() - log_obj.t_start
                
                if not HRC_enabled:
                    t1_human = time.time() - log_obj.t_start

                msg = pl.plot_pipe.recv()
                if msg == "ready":
                    pass
                t2_human = time.time() - log_obj.t_start

                if HRC_enabled:
                    log_obj.robot_time.append([t1_robot, t1_human])
                    log_obj.components_time[component][3].append([t1_robot, t1_human])
                    log_obj.agent_time.append([log_obj.id, log_obj.test, log_obj.model, log_obj.date, t1_robot, "Robot", component, round(t1_human-t1_robot, 5)])

                    log_obj.hrc_time.append([t1_human, t2_robot])
                    log_obj.components_time[component][5].append([t1_human, t2_robot])
                    log_obj.agent_time.append([log_obj.id, log_obj.test, log_obj.model, log_obj.date, t1_human, "HRC", component, round(t2_robot-t1_human, 5)])

                    log_obj.human_time.append([t2_robot, t2_human])
                    log_obj.components_time[component][4].append([t2_robot, t2_human])
                    log_obj.agent_time.append([log_obj.id, log_obj.test, log_obj.model, log_obj.date, t2_robot, "Human", component, round(t2_human-t2_robot, 5)])
                else:
                    log_obj.robot_time.append([t1_robot, t2_robot])
                    log_obj.components_time[component][3].append([t1_robot, t2_robot])
                    log_obj.agent_time.append([log_obj.id, log_obj.test, log_obj.model, log_obj.date, t1_robot, "Robot", component, round(t2_robot-t1_robot, 5)])

                    log_obj.human_time.append([t1_human, t2_human])
                    log_obj.components_time[component][4].append([t1_human, t2_human])
                    log_obj.agent_time.append([log_obj.id, log_obj.test, log_obj.model, log_obj.date, t1_human, "Human", component, round(t2_human-t1_human, 5)])
            

                if DEMO: logger.info(f"       DEMO | the robot has picked the component and placed it in the common area")


                if component not in brought_objec: brought_objec.append(component)
                logger.info(f"\n[-STATE-] Brought components: {brought_objec} (t = {round(time.time()-t_step_start, 4)}s)")


                if GeneralUtils.isEqualSet(set(full_set), set(brought_objec)) and DEMO:
                    if DEMO: logger.info(f"       DEMO | we have mounted all needed components (and exactly only the needed components)")
                    break
                
                    
                # playsound(5000, 200)
                step += 1

            """
            Here I delete the poses of the components that were assembled before the robot-assisted assembly (e.g. halfway assembly)
            """
            list_del_poses = list(set(prediction.assembled_components) - set(brought_objec))
            for c in list_del_poses:    
                _ = PoseUtils.getPose(env.object_positions, c)
            
            if DEMO: logger.info(f"       DEMO | while loop finished: this step is complete!")
            logger.info(f"Task {k+1} for {(task.name).capitalize()} of {product.name} finished in {round(time.time()-t_task_start, 4)}s.")

            image_instructions_img = np.ones_like(image_instructions_img)
            if k == len(task_files)-1:
                if language == "italian": text_instructions = "Assemblaggio finito. Premi Invio."
                else: text_instructions = "Assembly finished. Press Enter."    
            else:
                if language == "italian": text_instructions = "Sposta l'oggetto assemblato fuori dall'area di lavoro. Poi premi Invio."
                else: text_instructions = "Move the assembled object out of the work area. Then press Enter."
               
            text_instructions = textwrap.wrap(text_instructions, width=50)
            text_instructions = "\n".join(text_instructions)
            pl.plot(image_instructions=image_instructions_img, instructions=text_instructions)
            
            msg = pl.plot_pipe.recv()
            if msg == "ready":
                pass

        if DEMO: logger.info(f"       DEMO | for loop finished: all instruction pages were used!")

        
        if final_instruction_exist:

            if DEMO: logger.info(f"       DEMO | there is actually a final instruction page")
            if DEMO: logger.info(f"       DEMO | running planner agent (special for last step)")

            base64_image_results = []
            for f in result_files:
                base64_image_results.append(ImageUtils.encode_image(os.path.join(instructions_path, f)))
            
            base64_image_final_instruction 	= ImageUtils.encode_image(file_final_instruction)

            task_id, match = robot_kb.search_assembly_data(file_final_instruction)
            if match:
                logger.info(">>> [KB HIT]: Same use case found. Retrieving existing agent data.")
                assert match[0]['use_case'] == USE_CASE
                assert match[0]['agent'] == "Prediction"
                answer_final = match[0]['data']
            else:
                logger.info(">>> [KB MISS]: New use case detected. Running LLM Agent...")
                t1_pred = time.time() - log_obj.t_start
                answer_final = prediction.assembleFiniteProducts(client, model, language, base64_image_final_instruction, task, product)
                t2_pred = time.time() - log_obj.t_start
                log_obj.prediction_agent_time.append([t1_pred, t2_pred])
                log_obj.agent_time.append([log_obj.id, log_obj.test, log_obj.model, log_obj.date, t1_pred, "Prediction",'', round(t2_pred-t1_pred, 5)])
                robot_kb.insert_assembly_data(task_id, USE_CASE, "Prediction", file_final_instruction, answer_final)
            logger.info(f"\n[-STATE-] Final instruction: {answer_final}")

            image_instructions_path = file_final_instruction
            image_instructions_img = plt.imread(image_instructions_path)
            
            text_instructions = answer_final
            text_instructions = textwrap.wrap(text_instructions, width=50)
            text_instructions = "\n".join(text_instructions)

            if "italian" in language:
                text_instructions = f"Istruzioni: {text_instructions}\n\nPoi premi Invio."
            elif "english" in language:
                text_instructions = f"Instructions: {text_instructions}\n\nThen press Enter."
            else:
                text_instructions = f"Instructions: {text_instructions}\n\nThen press Enter."

            pl.plot(image_instructions=image_instructions_img, instructions=text_instructions)
            
            t1_human = time.time() - log_obj.t_start
            msg = pl.plot_pipe.recv()
            if msg == "ready":
                pass
            t2_human = time.time() - log_obj.t_start
            log_obj.human_time.append([t1_human, t2_human])
            log_obj.agent_time.append([log_obj.id, log_obj.test, log_obj.model, log_obj.date, t1_human, "Human",'', round(t2_human-t1_human, 5)])


        pl.plot(finished=True)
        if DEMO: logger.info(f"       DEMO | assembly task finished. Closing everything!")

        client.close()
        log_obj.end_log()
        if save_log: log_obj.save_log(robot_log_file=robot_log_file, assembly_log_file=assembly_log_file)
        logger.info(log_obj)

    except KeyboardInterrupt:
        client.close()
        log_obj.end_log()
        if save_log: log_obj.save_log(robot_log_file=robot_log_file, assembly_log_file=assembly_log_file)
        logger.info(log_obj)
    

if __name__ == '__main__':

    args                            = GeneralUtils.parse_args(sys.argv[1:])
    DATA_DIR                        = 'data'                            
    USE_CASE                        = args.use_case.replace(" ", "_").lower()

    user_id = input("[INPUT] Operator/user ID: ")
    test_name = input("[INPUT] Experiment name: ")
   
    cwd                                 = os.getcwd()
    output_path                         = os.path.join(cwd, DATA_DIR, USE_CASE, 'output')
    test_path                           = os.path.join(output_path, user_id, test_name)
    log_file                            = os.path.join(test_path, "test.log")

    if not os.path.isdir(test_path):
        os.makedirs(test_path)

    LOGGER.setup_logging(log_file=log_file)
    main(sys.argv[1:], user_id, test_name)