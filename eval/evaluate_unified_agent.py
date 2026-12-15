# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import argparse
from utils import *
from reverse import *
from logger import LOGGER
import logging
from agents_lego import *
import constants
import os
import json
from openai import OpenAI
import matplotlib
import matplotlib.pyplot as plt

import time
from datetime import datetime

from agent_evaluator import MultiAgentHRCEvaluator

logger = logging.getLogger(__name__)

# class MultiAgentHRCEvaluator(MultiAgentHRCEvaluator):

#     def __init__(self, attributes):
#         super.__init__(attributes)

#         self.unified_ground_truth:UnifiedFormat = None


#     def evaluate_unified_agent(self, output: UnifiedFormat, step) -> Dict[str, Any]:

#         detected = set(output.recognized_components)
#         actual = set(self.recognition_ground_truth["recognized_components"][step])
        
#         tp = len(detected & actual)  # True Positives
#         fp = len(detected - actual)  # False Positives (The "Danger" metric)
#         fn = len(actual - detected)  # False Negatives (The "Efficiency" metric)

#         precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
#         recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
#         f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 1.0

#         """
#         # Metric	# Ideal HRC Value   # Human Impact
#         Precision	1.0	                Essential for robot safety and preventing hardware damage.
#         Recall	    > 0.9	            Important for smooth workflow; prevents redundant human checks.
#         F1-Score	> 0.95	            The overall indicator of the agent's "Reliability."
#         """
#         self.currentEval["precision"] = round(precision, 4) # Focus on high precision for safety
#         self.currentEval["recall"] = round(recall, 4)      # Focus on high recall for speed
#         self.currentEval["f1_score"] = round(f1, 4)        # Overall balance
#         self.currentEval["false_positive_ids"] = list(detected - actual)
#         self.currentEval["false_negative_ids"] = list(actual - detected)
#         self.currentEval["safety_violation"] = fp > 0        # Binary flag for report heatmaps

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
        default="unified_eval_data.csv",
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


def run_comparison(exp_id:int, model, client, language, agent:UnifiedAgent, product:SceneAgent, task:TaskAgent, evaluator:MultiAgentHRCEvaluator, base64_instruction_img, base64_top_view_img, base64_side_view_img, gt_data, results_data, assembled):

    evaluator.newEvaluation()
    next_true = None
    # Start timer
    start_time = time.perf_counter()

    try:
        agent.inspectAndGenerateInstruction( \
            llm_client=client, \
            llm_model=model, \
            language=language, \
            top_view_img=base64_top_view_img, \
            side_view_img=base64_side_view_img, \
            visual_instruction_img=base64_instruction_img, \
            task=task, \
            product=product \
        )
        end_time = time.perf_counter()
        latency = end_time - start_time

        logger.info(agent)
        logger.info(f"Latency: {round(latency, 4)}s")

        rec_pred = agent.current_status.recognized_components
        rec_true = gt_data["recognized_components"]
        try:
            evaluator.evaluate_recognition_gt(rec_true, rec_pred)
        except Exception as eval_err:
            logger.error(f"Error during recognition evaluation: {eval_err}")


        possible_next = gt_data["next_component"]
        assembled_found = set(agent.current_status.assembled_components)
        next_found = agent.current_status.next_component
        instr_found = agent.current_status.instruction
        next_true = results_data["next_component"]

        logger.info(f"Assembled: {assembled}")
        logger.info(f"Possibile next: {possible_next}")
        logger.info(f"Next found: {next_found}")
        logger.info(f"Instr found: {instr_found}")

        try:
            evaluator.evaluate_prediction_gt(assembled, possible_next, next_found, instr_found, product, task)
            assembled_true = set(assembled)
            evaluator.currentEval["assembled_pred_ok"] = assembled_found == assembled_true
        except Exception as eval_err:
            logger.error(f"Error during prediction evaluation: {eval_err}")

        evaluator.currentEval["id"] = exp_id
        evaluator.currentEval["agent"] = "Unified"
        evaluator.currentEval["model"] = model
        evaluator.currentEval["response"] = agent.answer
        evaluator.currentEval["latency (s)"] = f"{round(latency, 4)}"
        evaluator.currentEval["status"] = "Success"
        evaluator.updateReport()

    except Exception as e:
        end_time = time.perf_counter()
        latency = end_time - start_time
        evaluator.currentEval["id"] = exp_id
        evaluator.currentEval["agent"] = "Unified"
        evaluator.currentEval["model"] = model
        evaluator.currentEval["response"] = f"Error: {e}"
        evaluator.currentEval["latency (s)"] = f"{round(latency, 4)}"
        evaluator.currentEval["status"] = "Failed"
        evaluator.updateReport()
        logger.error(f"Error occurred: {str(e)}")

    return next_true

def main(args, model, attributes, verbose=False):
    """Main entry point allowing external calls

    Args:
      args ([str]): command line parameter list
    """

    os.environ["OPENAI_API_KEY"]    = constants.APIKEY

    args                            = parse_args(args)
    output_file                     = args.output_eval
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

    if verbose:
        logger.info(f"Use case: {USE_CASE}")
        logger.info(f"LLM: {model}")
        logger.info(f"Date: {current_date}")

    # gt, results = load_experiment(experiment_path, 32)
    # trials_to_avoid = []
    # if 'lego' in args.use_case.lower(): trials_to_avoid = ['75', '77', '78']
    # elif 'car' in args.use_case.lower(): trials_to_avoid = ['49']

    try:

        # for i_exp in range(int(num_experiments)):
        for i_exp in range(len(gt_files)):

            product = SceneAgent(name=args.use_case)
            task = TaskAgent(name="assembly", domain="manufacturing")
            
            # recognition = RecognitionAgent()
            # prediction = PredictionAgent()
            agent = UnifiedAgent()

            exp_id = extract_integer(gt_files[i_exp])
            gt, results = load_experiment(experiment_path, exp_id)

            # if str(exp_id) in trials_to_avoid: continue

            base_path = os.path.join(output_path, str(exp_id))

            # List all entries in the operator directory
            if os.path.exists(base_path):
                entries = os.listdir(base_path)

                # Filter for directories whose names are purely numeric ('1', '2', etc.)
                test_folders = [
                    entry
                    for entry in entries
                    if entry.isdigit() and os.path.isdir(os.path.join(base_path, entry))
                ]

                if test_folders:
                    # Find the folder with the highest numeric value
                    latest_test = max(test_folders, key=int)
                    logger.info(f"Selected test folder: {latest_test}")
                else:
                    logger.warning(f"No numeric test subdirectories found under {base_path}")
                    return
            else:
                logger.warning(f"Directory {base_path} does not exist.")
                return

            sequence_path = os.path.join(base_path, latest_test, 'Assembly_sequence_images')
            # sequence_imgs = [e for e in os.listdir(sequence_path) if '.png' in e]
            
            client = OpenAI()
            logger.info(f">>> [INFO] ID experiment: {i_exp}")

            evaluator.set_agent_gt("Scene", USE_CASE, file_components, robot_kb)
            product.set_status(None, evaluator.scene_ground_truth)
                
            for k in range(len(task_files)):

                logger.info(f">>> [INFO] Task: {k+1}")

                assembled = []
                
                task.reset_status()
                agent.reset_status()
                # prediction.reset_status()
                # recognition.reset_status()

                assembly_gt = gt[str(k+1)]
                assembly_results = results[str(k+1)]

                
                image_instructions_path             = os.path.join(instructions_path, task_files[k])
                image_instructions_img              = plt.imread(image_instructions_path)

                base64_image_visual_instructions    = ImageUtils.encode_image(image_instructions_path)
                base64_image_task_result            = ImageUtils.encode_image(os.path.join(instructions_path, result_files[k]))
            
                evaluator.set_agent_gt("Task", USE_CASE, image_instructions_path, robot_kb)
                task.set_status(None, evaluator.task_ground_truth)

                logger.info(task)

                for assembly_step in range(len(assembly_gt)):

                    img_top                         = f"task{k+1}-step{assembly_step+1}_cam1.png"
                    img_side                        = f"task{k+1}-step{assembly_step+1}_cam2.png"

                    top_path                        = os.path.join(sequence_path, img_top)
                    side_path                       = os.path.join(sequence_path, img_side)

                    base64_image_top                = ImageUtils.encode_image(top_path)
                    base64_image_side               = ImageUtils.encode_image(side_path)

                    gt_data                         = assembly_gt[str(assembly_step+1)]
                    results_data                    = assembly_results[str(assembly_step+1)]

                    next_comp = run_comparison(int(exp_id), model, client, language, agent, product, task, evaluator, base64_image_visual_instructions, base64_image_top, base64_image_side, gt_data, results_data, assembled)

                    if next_comp and next_comp != 'None': assembled.append(next_comp)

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
        "is_valid_next_step", "assembled_pred_ok", "is_hallucinated", "instruction_grounded", "instruction_length_ok" # prediction
    ]

    cwd                                 = os.getcwd()
    parent_dir                          = os.path.dirname(cwd)
    log_file                            = os.path.join(parent_dir, "test.log")

    LOGGER.setup_logging(log_file=log_file)
    main(sys.argv[1:], model, attributes, verbose=False)