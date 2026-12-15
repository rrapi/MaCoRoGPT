import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import re
import networkx as nx
from typing import Dict, Any
from utils import *
from reverse import *
from agents_lego import *
import os
import json
import logging
logger = logging.getLogger(__name__)
from sentence_transformers import SentenceTransformer, util

class MultiAgentHRCEvaluator:

    def __init__(self, attributes):
        self.attributes = attributes
        self.report = []
        self.currentEval = None
        self.scene_ground_truth:ProductFormat = None
        self.task_ground_truth:TaskFormat = None
        self.recognition_ground_truth:RecognitionFormat = None
        self.prediction_ground_truth:PredictionFormat = None
        self.checker_ground_truth:CheckerFormat = None

        # Load a lightweight model
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

    
    def get_complex_grounding_score(self, instruction, target_name):
        target_name = target_name.lower()
        instruction = instruction.lower().replace(',', '').replace('.', '')
        
        # 1. Direct match (Fastest for complex strings)
        if target_name in instruction:
            return 1.0
        
        # 2. Semantic Windowing
        instr_words = instruction.split()
        target_words = target_name.split()
        window_size = len(target_words)
        
        target_emb = self.model.encode(target_name, convert_to_tensor=True)
        best_score = 0.0
        
        # Sliding window of the same size as the target name
        for i in range(len(instr_words) - window_size + 1):
            window_text = " ".join(instr_words[i : i + window_size])
            window_emb = self.model.encode(window_text, convert_to_tensor=True)
            score = util.cos_sim(window_emb, target_emb).item()
            best_score = max(best_score, score)
            
        # 3. Keyword Overlap (Fallback for "Yellow brick" vs "Yellow 2x2 brick")
        # If the windowing fails, check if the most important words (nouns/colors) exist
        important_keywords = [w for w in target_words if len(w) > 3] # Filter out 'with', 'the', 'a'
        matches = sum(1 for k in important_keywords if k in instruction)
        keyword_score = matches / len(important_keywords) if important_keywords else 0
        
        return max(best_score, keyword_score)
    
    def evaluate_grounding_complete(self, instruction, target_id, predecessor_ids, product:SceneAgent):
        # Helper to get the full name from the DB
        def get_db_name(id, product:SceneAgent):
            index = product.get_ID_index(id)
            return str(product.info.name[index])

        target_name = get_db_name(target_id, product)
        
        # 1. Evaluate Target
        target_score = self.get_complex_grounding_score(instruction, target_name)
        logger.info(f"Target: {target_name} ==> Score: {target_score}")
        
        # 2. Evaluate all Predecessors
        pred_results = {}
        for pid in predecessor_ids:
            p_name = get_db_name(pid, product)
            # We use the same complex windowing function
            p_score = self.get_complex_grounding_score(instruction, p_name)
            pred_results[pid] = {
                "name": p_name,
                "score": round(p_score, 3),
                "is_grounded": p_score > 0.50
            }
            logger.info(f"Pred: {p_name} ==> Score: {p_score}")
        
        
        # 3. Final Grounding Status
        # all_preds_grounded = all(p["is_grounded"] for p in pred_results.values())
        # is_fully_grounded = (target_score > 0.75) and all_preds_grounded

        if not pred_results:
            at_least_one_pred_grounded = True # No predecessor
        else:
            at_least_one_pred_grounded = any(p["is_grounded"] for p in pred_results.values())

        is_fully_grounded = (target_score > 0.50) and at_least_one_pred_grounded

        logger.info(f"Instruction grounded: {is_fully_grounded}")

        return {
            "is_fully_grounded": is_fully_grounded,
            "target_score": round(target_score, 3),
            "predecessor_details": pred_results
        }

    def set_agent_gt(self, agent, use_case, file, robot_kb:KnowledgeBase):
        _, match = robot_kb.search_assembly_data(file)
        if match:
            logger.info(">>> [KB HIT]: Same use case found. Retrieving existing agent data.")
            assert match[0]['use_case'] == use_case
            assert match[0]['agent'] == agent
            if isinstance(match[0]['data'], str):
                raw_data = json.loads(match[0]['data'])
            else:
                raw_data = match[0]['data']
            if agent == "Scene":
                self.scene_ground_truth = ProductFormat(**raw_data)
            elif agent == "Task":
                self.task_ground_truth = TaskFormat(**raw_data)
            elif agent == "Recognition":
                self.recognition_ground_truth = RecognitionFormat(**raw_data)
            elif agent == "Prediction":
                self.prediction_ground_truth = PredictionFormat(**raw_data)
            elif agent == "Checker":
                self.checker_ground_truth = CheckerFormat(**raw_data)
            logger.info(f"{agent} ground truth found for {use_case}.")
        else:
            logger.warning(f"{agent} ground truth not found for {use_case}.")
        

    def newEvaluation(self):
        self.currentEval = {attr: None for attr in self.attributes}
    
    def updateReport(self):
        self.report.append(self.currentEval)

    def save_log(self, path, filename, mode="w"):
        df = pd.DataFrame(self.report)
        df.to_csv(os.path.join(path, filename), index=False, mode=mode)
        logger.info(f"Data saved to {filename}")
        logger.info(df)

    
    def evaluate_scene(self, output: ProductFormat) -> Dict[str, float]:
        """Validates if the scene agent saw the right parts and quantities."""
        
        # Check ID match rate and Quantity error (MAE)
        found_ids = set(output.ID)
        true_ids = set(self.scene_ground_truth.ID)

        found_names = output.name
        true_names =self.scene_ground_truth.name
        assert(len(true_names) == len(found_names))

        id_precision = len(found_ids & true_ids) / len(found_ids) if found_ids else 0
        quantity_accuracy = sum(x == y for x, y in zip(output.quantity, self.scene_ground_truth.quantity)) / len(output.quantity)
        # colors_gt = []
        # for c_ in self.scene_ground_truth.color:
        #     colors_gt.append(re.split(r'[;,\s/]+', c_.replace("and", "")))
        # for c in output.color:

        # color_accuracy = sum(x == y for x, y in zip(output.color, self.scene_ground_truth.color)) / len(output.color)

        names_results = [0] * len(found_names)
        for i in range(len(found_names)):
            o_name = found_names[i]
            t_name = true_names[i]

            score = self.get_complex_grounding_score(t_name, o_name)
            logger.info(f"Name: {o_name} ==> Score: {score}")

            if score > 0.50:
                names_results[i] = 1

        names_accuracy = sum(names_results) / len(found_names) if names_results else 0

        self.currentEval["id_precision"] = id_precision
        self.currentEval["quantity_accuracy"] = quantity_accuracy
        self.currentEval["names_accuracy"] = names_accuracy

    
    
    def evaluate_task(self, output: TaskFormat, verbose=True) -> Dict[str, Any]:        
        # 1. Create the Ground Truth DAG
        gt_dag = nx.DiGraph()
        
        for comp, deps in zip(self.task_ground_truth.required_components, self.task_ground_truth.dependencies):
            for d in deps:
                gt_dag.add_edge(d, comp) # Dependency d must precede comp

        # Compute Transitive Closure of Ground Truth (The "Allowed" dependencies)
        gt_closure = nx.transitive_closure(gt_dag)

        # 2. Create the Model's DAG from output
        model_dag = nx.DiGraph()
        dep_map = dict(zip(output.required_components, output.dependencies))
        for comp, deps in dep_map.items():
            for d in deps:
                model_dag.add_edge(d, comp)

        # 3. Validation Logic
        self.currentEval["length_match"] = len(output.required_components) == len(output.dependencies)
        self.currentEval["completeness"] = set(output.valid_sequence) == set(output.required_components)
        self.currentEval["dependency_violation"] = False # Is there an edge in model NOT in GT closure
        self.currentEval["missing_critical_dependency"] = False # Is a GT edge missing from model closure
        self.currentEval["topological_validity"] = nx.is_directed_acyclic_graph(model_dag)

        # Check for Violations (False Positives)
        # Does the model claim a dependency that is IMPOSSIBLE in the GT?
        for u, v in model_dag.edges():
            if not gt_closure.has_edge(u, v):
                self.currentEval["dependency_violation"] = True
                if verbose:
                    logger.info(f"Model edge ({u}, {v}) not in GT closure (Check for Violations (False Positives)).")
                break

        # Check for Completeness (False Negatives)
        # Does the model's reachability cover all paths required by GT?
        model_closure = nx.transitive_closure(model_dag)
        for u, v in gt_dag.edges():
            if not model_closure.has_edge(u, v):
                self.currentEval["missing_critical_dependency"] = True
                if verbose:
                    logger.info(f"GT edge ({u}, {v}) not in model closure (Check for Completeness (False Negatives)).")
                break

        ## Jaccard Similarity of the Transitive Closures
        # Extract edge sets for comparison
        gt_edges = set(gt_closure.edges())
        model_edges = set(model_closure.edges())

        # Calculate Jaccard Similarity
        intersection = len(gt_edges.intersection(model_edges))
        union = len(gt_edges.union(model_edges))
        
        similarity = intersection / union if union > 0 else 1.0

        self.currentEval["similarity_score"] = round(similarity, 4)
        self.currentEval["extra_logic_paths"] = list(model_edges - gt_edges) # Hallucinated deps
        self.currentEval["missing_logic_paths"] = list(gt_edges - model_edges) # Forgotten deps

    
    def evaluate_recognition(self, output: RecognitionFormat, step) -> Dict[str, Any]:
        detected = set(output.recognized_components)
        actual = set(self.recognition_ground_truth["recognized_components"][step])
        
        tp = len(detected & actual)  # True Positives
        fp = len(detected - actual)  # False Positives (The "Danger" metric)
        fn = len(actual - detected)  # False Negatives (The "Efficiency" metric)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 1.0

        """
        # Metric	# Ideal HRC Value   # Human Impact
        Precision	1.0	                Essential for robot safety and preventing hardware damage.
        Recall	    > 0.9	            Important for smooth workflow; prevents redundant human checks.
        F1-Score	> 0.95	            The overall indicator of the agent's "Reliability."
        """

        
        self.currentEval["precision"] = round(precision, 4) # Focus on high precision for safety
        self.currentEval["recall"] = round(recall, 4)      # Focus on high recall for speed
        self.currentEval["f1_score"] = round(f1, 4)        # Overall balance
        self.currentEval["false_positive_ids"] = list(detected - actual)
        self.currentEval["false_negative_ids"] = list(actual - detected)
        self.currentEval["safety_violation"] = fp > 0        # Binary flag for report heatmaps

    def evaluate_recognition_gt(self, gt_data, response) -> Dict[str, Any]:
        detected = set(response)
        actual = set(gt_data)
        
        tp = len(detected & actual)  # True Positives
        fp = len(detected - actual)  # False Positives (The "Danger" metric)
        fn = len(actual - detected)  # False Negatives (The "Efficiency" metric)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 1.0

        """
        # Metric	# Ideal HRC Value   # Human Impact
        Precision	1.0	                Essential for robot safety and preventing hardware damage.
        Recall	    > 0.9	            Important for smooth workflow; prevents redundant human checks.
        F1-Score	> 0.95	            The overall indicator of the agent's "Reliability."
        """

        self.currentEval["precision"] = round(precision, 4) # Focus on high precision for safety
        self.currentEval["recall"] = round(recall, 4)      # Focus on high recall for speed
        self.currentEval["f1_score"] = round(f1, 4)        # Overall balance
        self.currentEval["false_positive_ids"] = list(detected - actual)
        self.currentEval["false_negative_ids"] = list(actual - detected)
        self.currentEval["safety_violation"] = fp > 0        # Binary flag for report heatmaps
    
    
    def evaluate_prediction(self, output: PredictionFormat, task_req_ids: dict, step) -> Dict[str, Any]:
        available_components = self.prediction_ground_truth["next_component"][step]
        is_correct_next = False
        is_hallucinated = False
        is_grounded = False
        is_correct_length = False

        if output:
            # Check 1: ID Validity
            # Did the model pick an ID that actually exists in the scene?
            is_hallucinated = output.next_component not in available_components
            
            # Check 2: Logic Accuracy
            # Is the suggested component one of the logically available next steps?
            is_correct_next = output.next_component in available_components
            
            # Check 3: Instruction Quality
            # Does the instruction actually contain the ID of the component? (Grounding)
            if output.next_component == 'None' or output.next_component == '':
                is_grounded = output.instruction == ''
                is_correct_length = len(output.instruction) == 0
            else:
                component_name = task_req_ids[output.next_component]
                is_grounded = bool(re.search(rf"\b{component_name.lower()}\b", output.instruction.lower()))
                is_correct_length = 5 < len(output.instruction) < 150

        self.currentEval["is_valid_next_step"] = is_correct_next
        self.currentEval["is_hallucinated"] = is_hallucinated
        self.currentEval["instruction_grounded"] = is_grounded
        self.currentEval["instruction_length_ok"] = is_correct_length

    def evaluate_prediction_gt(self, assembled_components, gt_data, next_component, instruction, product: SceneAgent, task: TaskAgent) -> Dict[str, Any]:
        req_ids_names = task.getRequiredComponentsName(product)
        available_components = gt_data
        is_correct_next = False
        is_hallucinated = False
        is_grounded = False
        is_correct_length = False

        # Normalize next_component
        if next_component == 'None' or next_component == '':
            next_component = None

        # Check 1: ID Validity
        # Did the model pick an ID that actually exists in the scene?
        if next_component and available_components is not None: is_hallucinated = next_component not in available_components
        
        # Check 2: Logic Accuracy
        # Is the suggested component one of the logically available next steps?
        if next_component and available_components is not None: is_correct_next = next_component in available_components
        else: is_correct_next = (available_components is None or available_components == []) and (next_component is None or next_component == 'None' or next_component == '')
        
        # Check 3: Instruction Quality
        # Does the instruction actually contain the ID of the component? (Grounding)
        if next_component:
            # component_name = req_ids_names[next_component]
            # is_grounded = bool(re.search(rf"\b{component_name.lower()}\b", instruction.lower()))
            if next_component != 'None': 
                # logger.info(self.task_ground_truth.dependencies)
                # logger.info(product.get_ID_index(next_component))
                # logger.info(self.task_ground_truth.required_components.index(next_component))
                # direct_predecessors = task.current_status.dependencies[product.get_ID_index(next_component)]
             
                direct_parents = self.task_ground_truth.dependencies[self.task_ground_truth.required_components.index(next_component)]
                
                # 2. Find siblings (Brothers)
                # They must be in 'assembled' AND have the same parents AND not be the target itself
                siblings = []
                for comp in assembled_components:
                    parents = self.task_ground_truth.dependencies[self.task_ground_truth.required_components.index(comp)]
                    for p in parents:
                        if p in direct_parents and not comp in siblings:
                            siblings.append(comp)
                            continue
                direct_predecessors = direct_parents + siblings
                logger.info(f"Direct parents: {direct_parents}")
                logger.info(f"Sibilings: {siblings}")
                logger.info(f"Direct preds: {direct_predecessors}")
                res_grounded = self.evaluate_grounding_complete(instruction, next_component, direct_predecessors, product)
                is_grounded = res_grounded["is_fully_grounded"]
            is_correct_length = 5 < len(instruction) < 150            
        else:
            is_grounded = instruction == ''
            is_correct_length = len(instruction) == 0

        self.currentEval["is_valid_next_step"] = is_correct_next
        self.currentEval["is_hallucinated"] = is_hallucinated
        self.currentEval["instruction_grounded"] = is_grounded
        self.currentEval["instruction_length_ok"] = is_correct_length

    def evaluate_checker(self, gt, checker:CheckerAgent, product:SceneAgent) -> Dict[str, Any]:

        gt_assembled = list(gt['assembled_components'].keys())
        gt_next = list(gt['next_component'].keys())[0]
        gt_identified = gt["identified"]
        gt_position = gt["valid_position"]
        gt_orientation = gt["valid_orientation"]
        gt_state = gt["valid_state"]


        instruction = checker.current_status.recover_instruction

        is_correct_identified = gt_identified == checker.current_status.identified
        is_correct_position = gt_position == checker.current_status.valid_position
        is_correct_orientation = gt_orientation == checker.current_status.valid_orientation
        is_correct_state = gt_state == checker.current_status.valid_state

        is_grounded = False
        is_correct_length = False
        
        
        if not checker.current_status.valid_state:    

            direct_parents = self.task_ground_truth.dependencies[self.task_ground_truth.required_components.index(gt_next)]
            
            # 2. Find siblings (Brothers)
            # They must be in 'assembled' AND have the same parents AND not be the target itself
            siblings = []
            for comp in gt_assembled:
                parents = self.task_ground_truth.dependencies[self.task_ground_truth.required_components.index(comp)]
                for p in parents:
                    if p in direct_parents and not comp in siblings:
                        siblings.append(comp)
                        continue
            direct_predecessors = direct_parents + siblings
            logger.info(f"Assembled: {gt_assembled}")
            logger.info(f"Target: {gt_next}")
            logger.info(f"Direct parents: {direct_parents}")
            logger.info(f"Sibilings: {siblings}")
            logger.info(f"Direct preds: {direct_predecessors}")
            res_grounded = self.evaluate_grounding_complete(instruction, gt_next, direct_predecessors, product)
            
            is_grounded = res_grounded["is_fully_grounded"]
            is_correct_length = len(instruction) > 25          
        else:
            is_grounded = instruction == ''
            is_correct_length = len(instruction) == 0


        self.currentEval["is_correct_identified"] = is_correct_identified
        self.currentEval["is_correct_position"] = is_correct_position
        self.currentEval["is_correct_orientation"] = is_correct_orientation
        self.currentEval["is_valid_state"] = is_correct_state
        self.currentEval["instruction_grounded"] = is_grounded
        self.currentEval["instruction_length_ok"] = is_correct_length