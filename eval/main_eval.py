# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import argparse
from utils import *
from checker_data import checker_gt_car, checker_gt_lego
from reverse import *
from agents_lego import *
import constants
import os
import json
from openai import OpenAI
import matplotlib
import matplotlib.pyplot as plt

from agent_evaluator import MultiAgentHRCEvaluator

import time
from datetime import datetime

def parse_args(args):
    """Parse command line parameters

    Args:
    args ([str]): command line parameters as list of strings

    Returns:
    :obj:`argparse.Namespace`: command line parameters namespace
    """
    parser = argparse.ArgumentParser(
        description="Evaluation run")
    parser.add_argument(
        "-n",
        "--num_experiments",
        dest="num_experiments",
        help="Number of the experiment to perform",
        type=str)
    parser.add_argument(
        "-o",
        "--output_eval",
        dest="output_eval",
        help="data output (.csv) file to write to (default is \"eval_data.csv\"",
        type=str,
        default="eval_data.csv",
        metavar="<data output file>")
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
        help='Choose the interaction language (default: %(default)s)')
    parser.add_argument(
        "--eval_scene",
        dest="eval_scene",
        help="In case you want to extract scene data",
        action="store_true")
    parser.add_argument(
        "--eval_task",
        dest="eval_task",
        help="In case you want to extract task data",
        action="store_true")
    parser.add_argument(
        "--eval_prediction",
        dest="eval_prediction",
        help="In case you want to extract prediction data",
        action="store_true")
    parser.add_argument(
        "--eval_recognition",
        dest="eval_recognition",
        help="In case you want to extract recognition data",
        action="store_true")
    parser.add_argument(
        "--eval_checker",
        dest="eval_checker",
        help="In case you want to check if the current state is valid",
        action="store_true")
    
    return parser.parse_args(args)

def load_experiment(path, test_id):
    file_gt = os.path.join(path, f"gt_{test_id}.json")
    file_results = os.path.join(path, f"results_{test_id}.json")
    try:
        with open(file_gt, 'r') as f:
            gt = json.load(f)
        with open(file_results, 'r') as f:
            results = json.load(f)
        return gt, results
    except:
        return None, None
    
# --- 3. THE UNIFIED BENCHMARK LOOP ---
def run_scene_comparison(exp_id:int, model, client, product:SceneAgent, evaluator:MultiAgentHRCEvaluator, base64_img):

    response = None
    evaluator.newEvaluation()

    try:
        # Start timer
        start_time = time.perf_counter()
        product.extractAvailableComponents(client, model, base64_img)
        end_time = time.perf_counter()

        latency = end_time - start_time
        data = product.info
        response = product.answer

        print(product)
        print(f"[SCENE] Latency: {round(latency, 4)}s")
        
        # Grade the reasoning
        evaluator.evaluate_scene(data)
        
        evaluator.currentEval["id"] = exp_id
        evaluator.currentEval["agent"] = "Scene"
        evaluator.currentEval["model"] = model
        evaluator.currentEval["response"] = data
        evaluator.currentEval["latency (s)"] = f"{round(latency, 4)}"
        evaluator.currentEval["status"] = "Success"
        evaluator.updateReport()

    except Exception as e:
        evaluator.currentEval["id"] = exp_id
        evaluator.currentEval["agent"] = "Scene"
        evaluator.currentEval["model"] = model
        evaluator.currentEval["status"] = "Failed"
        evaluator.updateReport()
        print(f"Error occurred: {str(e)}")
        return response

    # print(response)
    return response

def run_task_comparison(exp_id:int, model, client, task:TaskAgent, product:SceneAgent, evaluator:MultiAgentHRCEvaluator, base64_img):

    response = None
    evaluator.newEvaluation()

    try:
        # Start timer
        start_time = time.perf_counter()
        task.extractTaskFeatures(client, model, base64_img, product)
        end_time = time.perf_counter()

        latency = end_time - start_time
        data = task.current_status
        response = task.answer

        print(task)
        print(f"[TASK] Latency: {round(latency, 4)}s")
        
        # Grade the reasoning
        evaluator.evaluate_task(data)

        evaluator.currentEval["id"] = exp_id
        evaluator.currentEval["agent"] = "Task"
        evaluator.currentEval["model"] = model
        evaluator.currentEval["response"] = data
        evaluator.currentEval["latency (s)"] = f"{round(latency, 4)}"
        evaluator.currentEval["status"] = "Success"
        evaluator.updateReport()

    except Exception as e:

        evaluator.currentEval["id"] = exp_id
        evaluator.currentEval["agent"] = "Task"
        evaluator.currentEval["model"] = model
        evaluator.currentEval["status"] = "Failed"
        evaluator.updateReport()
        print(f"Error occurred: {str(e)}")
        return response

    # print(response)
    return response

def run_checker_comparison(id:int, test:int, gt, client, model, language, base64_img_top, base64_img_side, base64_instr, checker:CheckerAgent, task:TaskAgent, product:SceneAgent, evaluator:MultiAgentHRCEvaluator):

    response = None
    evaluator.newEvaluation()

    try:

        gt_assembled = list(gt['assembled_components'].keys())
        gt_next = list(gt['next_component'].keys())[0]

        next_info = {gt_next: product.info.description[product.get_ID_index(gt_next)]}

        direct_parents = evaluator.task_ground_truth.dependencies[evaluator.task_ground_truth.required_components.index(gt_next)]
        siblings = []
        for comp in gt_assembled:
            parents = evaluator.task_ground_truth.dependencies[evaluator.task_ground_truth.required_components.index(comp)]
            for p in parents:
                if p in direct_parents and not comp in siblings:
                    siblings.append(comp)
                    continue
        direct_predecessors = direct_parents + siblings

        preds_info = {}
        for pred in direct_predecessors:
            preds_info[pred] = product.info.description[product.get_ID_index(pred)]
        
        print(">>> [CHECKER] Running LLM Agent...")
        # Start timer
        start_time = time.perf_counter()
        checker.isValidState_gt(client, model, language, next_info, preds_info, base64_img_top, base64_img_side, base64_instr, task, product)
        end_time = time.perf_counter()

        latency = end_time - start_time
        data = checker.current_status
        response = checker.answer

        print(checker)
        print(f">>> [CHECKER] Latency: {round(latency, 4)}s")
        
        # Grade the reasoning
        evaluator.evaluate_checker(gt, checker, product)
        
        evaluator.currentEval["id"] = id
        evaluator.currentEval["test"] = test
        evaluator.currentEval["agent"] = "Checker"
        evaluator.currentEval["model"] = model
        evaluator.currentEval["response"] = response
        evaluator.currentEval["latency (s)"] = f"{round(latency, 4)}"
        evaluator.currentEval["status"] = "Success"
        evaluator.updateReport()

    except Exception as e:
        evaluator.currentEval["id"] = id
        evaluator.currentEval["test"] = test
        evaluator.currentEval["agent"] = "Checker"
        evaluator.currentEval["model"] = model
        evaluator.currentEval["status"] = "Failed"
        evaluator.updateReport()
        print(f"Error occurred: {str(e)}")
        return response

    # print(response)
    return response

def run_recognition_comparison(model, client, recognition:RecognitionAgent, product:SceneAgent, task:TaskAgent, evaluator:MultiAgentHRCEvaluator, base64_top_view_img, base64_side_view_img, step):

    response = None
    evaluator.newEvaluation()

    try:
        # Start timer
        start_time = time.perf_counter()
        recognition.inspectAssembledComponents( \
            llm_client=client, \
            llm_model=model, \
            top_view_img=base64_top_view_img, \
            side_view_img=base64_side_view_img, \
            task=task, \
            product=product \
        )
        end_time = time.perf_counter()

        latency = end_time - start_time
        response = RecognitionFormat(**recognition.answer)

        print(recognition)
        print(f"[RECOGNITION] Latency: {round(latency, 4)}s")
        
        # Grade the reasoning
        evaluator.evaluate_recognition(response, step)
        
        evaluator.currentEval["agent"] = "Recognition"
        evaluator.currentEval["model"] = model
        evaluator.currentEval["response"] = response
        evaluator.currentEval["latency (s)"] = f"{round(latency, 4)}"
        evaluator.currentEval["status"] = "Success"
        evaluator.updateReport()

    except Exception as e:
        evaluator.currentEval["agent"] = "Recognition"
        evaluator.currentEval["model"] = model
        evaluator.currentEval["status"] = "Failed"
        evaluator.updateReport()
        print(f"Error occurred: {str(e)}")
        return response

    # print(response)
    return response

def run_recognition_comparison_gt(exp_id:int, model, evaluator:MultiAgentHRCEvaluator, gt_data, response_data):
    rec_true = gt_data["recognized_components"]
    rec_found = response_data["recognized_components"]
    # for multiple recognition attempts
    N = len(rec_found)
    for i in range(N):
        evaluator.newEvaluation()
        rec_found_ = rec_found[i] # pick one attempt
        
        answer = f"recognized_components='{rec_found_}'"
        print(answer)
        
        # Grade the reasoning
        evaluator.evaluate_recognition_gt(rec_found_, rec_true)
        
        evaluator.currentEval["id"] = exp_id
        evaluator.currentEval["agent"] = "Recognition"
        evaluator.currentEval["model"] = model
        evaluator.currentEval["response"] = answer
        evaluator.currentEval["status"] = "Success"
        evaluator.updateReport()
    # print(response)
    return rec_found_

def run_prediction_comparison(model, client, language, prediction:PredictionAgent, recognition:RecognitionAgent, product:SceneAgent, task:TaskAgent, evaluator:MultiAgentHRCEvaluator, base64_img, task_req_ids, step):

    response = None
    evaluator.newEvaluation()

    try:
        # Start timer
        start_time = time.perf_counter()
        prediction.update_prediction(task_agent=task, recognition_agent=recognition)
        prediction.update_assembled_components(recognition_agent=recognition)
        prediction.predict_next_component(task_agent=task)
        prediction.generateNextInstruction(client, model, language, base64_img, task, product)
        end_time = time.perf_counter()

        latency = end_time - start_time
        response = PredictionFormat(**prediction.answer)

        print(prediction)
        print(f"[PREDICTION] Latency: {round(latency, 4)}s")
        
        # Grade the reasoning
        evaluator.evaluate_prediction(response, task_req_ids, step)
        
        evaluator.currentEval["agent"] = "Prediction"
        evaluator.currentEval["model"] = model
        evaluator.currentEval["response"] = response
        evaluator.currentEval["latency (s)"] = f"{round(latency, 4)}"
        evaluator.currentEval["status"] = "Success"
        evaluator.updateReport()

    except Exception as e:
        evaluator.currentEval["agent"] = "Prediction"
        evaluator.currentEval["model"] = model
        evaluator.currentEval["status"] = "Failed"
        evaluator.updateReport()
        print(f"Error occurred: {str(e)}")
        return response

    return response


def run_prediction_comparison_gt(exp_id:int, model, evaluator:MultiAgentHRCEvaluator, product:SceneAgent, task:TaskAgent, prediction:PredictionAgent, assembled, gt_data, response_data):
    possible_next = gt_data["next_component"]
    next_found = response_data["next_component"]
    instr_found = response_data["instruction"]

    answer = f"next_component='{next_found}' instruction='{instr_found}'"

    evaluator.newEvaluation()
    print(answer)
    
    # Grade the reasoning
    evaluator.evaluate_prediction_gt(assembled, possible_next, next_found, instr_found, product, task, prediction)
    
    evaluator.currentEval["id"] = exp_id
    evaluator.currentEval["agent"] = "Prediction"
    evaluator.currentEval["model"] = model
    evaluator.currentEval["response"] = answer
    evaluator.currentEval["status"] = "Success"
    evaluator.updateReport()

    # print(response)
    return next_found


def main(args, model, attributes, verbose=False):
    """Main entry point allowing external calls

    Args:
      args ([str]): command line parameter list
    """

    os.environ["OPENAI_API_KEY"]    = constants.APIKEY

    args                            = parse_args(args)
    output_file                     = args.output_eval
    eval_scene                      = args.eval_scene
    eval_task                       = args.eval_task
    eval_recognition                = args.eval_recognition
    eval_prediction                 = args.eval_prediction
    eval_checker                    = args.eval_checker
    language                        = args.language
    DATA_DIR                        = 'data'                            
    USE_CASE                        = args.use_case.replace(" ", "_").lower()

    cwd                                 = os.getcwd()
    parent_dir                          = os.path.dirname(cwd)
    input_path                          = os.path.join(parent_dir, DATA_DIR, USE_CASE, 'input')
    output_path                         = os.path.join(parent_dir, DATA_DIR, USE_CASE, 'output')
    experiment_path                     = os.path.join(parent_dir, DATA_DIR, USE_CASE, 'experiments')

    if not os.path.isdir(output_path):
        os.makedirs(output_path)

    # test_path = os.path.join(output_path, user_id, test_name)
    # if not os.path.isdir(test_path):
    #     os.makedirs(test_path)

    eval_log_file                   = os.path.join(output_path, output_file)

    # logger = logging.getLogger(__name__)
    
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
    
    # dir_files                           = sorted(os.listdir(instructions_path), key=extract_integer)
    task_files                          = sorted([e for e in os.listdir(instructions_path) if 'task' in e], key=extract_integer)
    result_files                        = sorted([e for e in os.listdir(instructions_path) if 'result' in e], key=extract_integer)

    gt_files = list(Path(experiment_path).glob('gt_*.json'))
    response_files = list(Path(experiment_path).glob('results_*.json'))

    # To get a list of full absolute paths:
    gt_full_paths = [f.resolve() for f in gt_files]
    gt_files = [str(f).split("/")[-1] for f in gt_full_paths]
    gt_files = sorted([f for f in gt_files if 'gt_' in f], key=extract_integer)
    results_full_paths = [f.resolve() for f in response_files]
    response_files = [str(f).split("/")[-1] for f in results_full_paths]
    response_files = sorted([f for f in response_files if 'results_' in f], key=extract_integer)

    test_ids = []
    for file in gt_files:
        id = extract_integer(filename=file)
        test_ids.append(id)    

    evaluator = MultiAgentHRCEvaluator(attributes)

    robot_kb = KnowledgeBase(os.path.join(parent_dir, DATA_DIR))

    # Get current date
    now = datetime.now()
    current_date = now.strftime("%d/%m/%Y")  # Format it as Day/Month/Year

    print(f"Use case: {USE_CASE}")
    print(f"LLM: {model}")
    print(f"Date: {current_date}")

    results = []

    # gt, results = load_experiment(experiment_path, 32)

    if eval_checker:

        try:

            N_TESTS = 10  
            output_file = "checker_eval_data.csv"

            checker = CheckerAgent()
            product = SceneAgent(name=args.use_case)
            task = TaskAgent(name="assembly", domain="manufacturing")

            checker_path = os.path.join(output_path, 'CheckerImages')
            checker_imgs = [e for e in os.listdir(checker_path) if '.png' in e]

            attributes = [
                "id", "test", "agent", "model", "response", "latency (s)", "status", # general
                "is_correct_identified", "is_correct_position", "is_correct_orientation", "is_valid_state", "instruction_grounded", "instruction_length_ok"
            ]

            evaluator = MultiAgentHRCEvaluator(attributes)
            
            evaluator.set_agent_gt("Scene", USE_CASE, file_components, robot_kb)
            product.set_status(None, evaluator.scene_ground_truth)

            if "car" in USE_CASE:
                gt = checker_gt_car
            elif "lego" in USE_CASE:
                gt = checker_gt_lego
            else:
                print("Not uploaded Checker ground truth")
                return

            for i in range(int(len(checker_imgs)/2)):
                gt_test = gt[str(i+1)]
                img_top                         = f"step{i+1}_cam1.png"
                img_side                        = f"step{i+1}_cam2.png"
                img_instr                       = gt_test["instr_path"]

                print(f"TOP V: {img_top}")
                print(f"INSTR: {img_instr}")

                visual_instr_img_path = os.path.join(instructions_path, img_instr)
                evaluator.set_agent_gt("Task", USE_CASE, visual_instr_img_path, robot_kb)
                task.set_status(None, evaluator.task_ground_truth)

                base64_checker_top_view         = ImageUtils.encode_image(os.path.join(checker_path, img_top))
                base64_checker_side_view        = ImageUtils.encode_image(os.path.join(checker_path, img_side))
                base64_visual_instr             = ImageUtils.encode_image(visual_instr_img_path)
                
                for j in range(N_TESTS):
                    
                    client = OpenAI()
                    print(f">>> [INFO] ID: {i+1} Test: {j+1}")

                    run_checker_comparison( \
                        id=int(i+1), \
                        test=int(j+1), \
                        gt=gt_test, \
                        client=client, \
                        model=model, \
                        language=language, \
                        base64_img_top=base64_checker_top_view, \
                        base64_img_side=base64_checker_side_view, \
                        base64_instr=base64_visual_instr, \
                        checker=checker, \
                        task=task, \
                        product=product, \
                        evaluator=evaluator \
                    )

                    client.close()
            evaluator.save_log(output_path, output_file)

        except KeyboardInterrupt:
            client.close()
            evaluator.save_log(output_path, output_file)

    else:

        try:

            # for i_exp in range(int(num_experiments)):
            for i_exp in range(len(response_files)):

                if eval_scene:          product = SceneAgent(name=args.use_case)
                if eval_task:           task = TaskAgent(name="assembly", domain="manufacturing")
                if eval_recognition:    recognition = RecognitionAgent()
                if eval_prediction:     prediction = PredictionAgent()

                exp_id = extract_integer(response_files[i_exp])
                gt, results = load_experiment(experiment_path, exp_id)
                
                client = OpenAI()
                print(f">>> [INFO] Experiment: {i_exp}")

                evaluator.set_agent_gt("Scene", USE_CASE, file_components, robot_kb)

                if eval_scene:
                    product.reset_status()
                    print(">>> [SCENE] Running LLM Agent...")
                    scene_out = run_scene_comparison(int(exp_id), model, client, product, evaluator, base64_image_component_list)
                    if verbose: print(scene_out)
                    
                for k in range(len(task_files)):

                    assembled = []
                    
                    if eval_task: task.reset_status()
                    if eval_prediction: prediction.reset_status()
                    if eval_recognition: recognition.reset_status()

                    assembly_gt = gt[str(k+1)]
                    assembly_results = results[str(k+1)]

                    
                    image_instructions_path             = os.path.join(instructions_path, task_files[k])
                    image_instructions_img              = plt.imread(image_instructions_path)

                    base64_image_visual_instructions    = ImageUtils.encode_image(image_instructions_path)
                    base64_image_task_result            = ImageUtils.encode_image(os.path.join(instructions_path, result_files[k]))
                
                    evaluator.set_agent_gt("Task", USE_CASE, image_instructions_path, robot_kb)

                    if eval_task:
                        print(">>> [TASK] Running LLM Agent...")
                        task_out = run_task_comparison(int(exp_id), model, client, task, product, evaluator, base64_image_visual_instructions)
                        if verbose: print(task_out)

                    for assembly_step in range(len(assembly_gt)):

                        gt_data         = assembly_gt[str(assembly_step+1)]
                        response_data   = assembly_results[str(assembly_step+1)]

                        if eval_recognition:
                            print(">>> [RECOGNITION] Running LLM Agent...")
                            run_recognition_comparison_gt(int(exp_id), model, evaluator, gt_data, response_data)

                        if eval_prediction:
                            print(">>> [PREDICTION] Running LLM Agent...")
                            next_comp = run_prediction_comparison_gt(int(exp_id), model, evaluator, product, task, prediction, assembled, gt_data, response_data)
                            if next_comp and next_comp != 'None': assembled.append(next_comp)
                    
                    # if set(evaluator.task_ground_truth.required_components) != set(assembled):
                    #     print(f">>>[{exp_id}] Task {str+1} not completed (missing components: {set(evaluator.task_ground_truth.required_components)-set(assembled)}).")

                # if final_instruction_exist:

                #     base64_image_results = []
                #     for f in result_files:
                #         base64_image_results.append(ImageUtils.encode_image(os.path.join(instructions_path, f)))
                    
                #     base64_image_final_instruction 	= ImageUtils.encode_image(file_final_instruction)

                #     print("Running LLM Agent...")
                #     t1_pred = time.time() - log_obj.t_start
                #     answer_final = prediction.assembleFiniteProducts(client, model, language, base64_image_final_instruction, task, product)
                #     t2_pred = time.time() - log_obj.t_start
                #     log_obj.prediction_agent_time.append([t1_pred, t2_pred])
                #     log_obj.agent_time.append([log_obj.id, log_obj.test, log_obj.model, log_obj.date, t1_pred, "Prediction",'', round(t2_pred-t1_pred, 5)])
                #     print(f"\n[-STATE-] Final instruction: {answer_final}")

                client.close()
            evaluator.save_log(output_path, output_file)

        except KeyboardInterrupt:
            client.close()
            evaluator.save_log(output_path, output_file)

    
    

if __name__ == '__main__':

    args                            = parse_args(sys.argv[1:])

    model = "gpt-5.1"

    attributes = [
        "id", "agent", "model", "latency (s)", "status", # general
        "id_precision", "quantity_accuracy", "names_accuracy", # scene
        "length_match", "completeness", "dependency_violation", "missing_critical_dependency", "topological_validity", "similarity_score", "extra_logic_paths", "missing_logic_paths", # task
        "precision", "recall", "f1_score", "false_positive_ids", "false_negative_ids", "safety_violation", # recognition
        "is_valid_next_step", "is_hallucinated", "instruction_grounded", "instruction_length_ok" # prediction
    ]

    main(sys.argv[1:], model, attributes, verbose=False)