from typing import List
from pydantic import BaseModel
from reverse import *
import pandas as pd

import logging
logger = logging.getLogger(__name__)


########### - LLM FORMAT RESPONSE - ############

class ProductFormat(BaseModel):
   ID: List[str]
   name: List[str]
   description: List[str]
   quantity: List[int]
   color: List[str]

class TaskFormat(BaseModel):
   required_components: List[str]
   dependencies: List[List[str]]
   valid_sequence: List[str]

class CheckerFormat(BaseModel):
   identified: bool = False
   valid_position: bool = False 
   valid_orientation: bool = False
   valid_state: bool = False
   recover_instruction: str = ""

class RecognitionFormat(BaseModel):
   recognized_components: List[str]

class PredictionFormat(BaseModel):
   next_component: str
   instruction: str

class InstructionFormat(BaseModel):
   instruction: str

class UnifiedFormat(BaseModel):
   recognized_components: List[str]
   assembled_components: List[str]
   next_component: str
   instruction: str


#################################################

################ - LLM AGENTS - #################    

class SceneAgent():
    def __init__(self, name, info:ProductFormat=None):
        self.name = name
        self.info = info
        self.answer = None

    def set_status(self, answer, new_info:ProductFormat):
        self.info = new_info
        self.answer = answer

    def reset_status(self):
        self.info = None
        self.answer = None

    def print_resume_table(self, headers=['ID', 'Name', 'Quantity', 'Color']):
        print()
        print(f"@@ --> Resume table of {self.name} components <-- @@")
        df = pd.DataFrame({headers[0]: self.info.ID, headers[1]: self.info.name, headers[2]: self.info.quantity, headers[3]: self.info.color})
        print(df)
        print()

    def get_resume_table(self):
        headers=['ID', 'Name', 'Quantity', 'Color']
        df = pd.DataFrame({headers[0]: self.info.ID, headers[1]: self.info.name, headers[2]: self.info.quantity, headers[3]: self.info.color})
        return df.to_string()
    
    def get_ID_index(self, id):
        try:
            return self.info.ID.index(id)
        except ValueError:
            logger.exception(f"Component with ID:{id} not in components list")

    def get_IDs_indices(self, id_list):
        return [self.get_ID_index(id) for id in id_list]
    
    def get_info_from_IDs(self, info, id_list):
        indices = self.get_IDs_indices(id_list)
        return [info[index] for index in indices]
    
    def get_info_from_ID(self, info, id):
        if id is None:
            return None
        index = self.get_ID_index(id)
        return info[index]
    
    def getListComponentsInfo(self, verbose=False):
        if self.info is None:
            return None
        else:
            res = {}
            for i in range(len(self.info.ID)):
                id = self.info.ID[i]
                assert id not in res
                res[id] = {
                    "name": self.info.name[i], 
                    "color": self.info.color[i]
                }
            if verbose:
                logger.info(res)
            return res
        
    def getListComponentsDescription(self, verbose=False):
        if self.info is None:
            return None
        else:
            res = {}
            for i in range(len(self.info.ID)):
                id = self.info.ID[i]
                assert id not in res
                res[id] = self.info.description[i]
            if verbose:
                logger.info(res)
            return res    
        

    def __str__(self):

        res = f"\n@@ --> Resume table of {self.name} components <-- @@\n" \
            + f"{self.get_resume_table()}\n"
        
        components = self.getListComponentsDescription()
        for id in components:
            res += f"\nComponent {id}: {components[id]}"

        return res
    
    def extractAvailableComponents(self, llm_client, llm_model, component_list_img):
        
        system_prompt = f"""
        You are a scene perception agent in collaborative robotics for the manufacturing domain.

        Your task is to analyze an image showing available {self.name} components and extract structured information.

        For each component visible in the image, extract:
        - ID
        - name (short, factual)
        - description (very descriptive, describing component features, design, shape, color, etc)
        - quantity
        - dominant color

        Rules:
        - IDs must be unique; one ID = one type of component.
        - Quantities must be integers.
        - If a property is not visually determinable, leave it empty or best-estimate.
        - Do not invent components not present in the image.
        - Only include components that are clearly visible.
        - Output must strictly follow the ProductFormat schema.
        """

        user_prompt = f"""
        The image shows all available {self.name} components with:
        - identification numbers (ID)
        - quantities

        Extract structured data for all visible components.
        """

        response = llm_client.beta.chat.completions.parse(
            model=llm_model, 
            messages=[
                
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                "role": "user",
                "content": [
                    {
                        "type": "text", 
                        "text": user_prompt
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{component_list_img}",
                            "detail": "high"
                        },
                    }
                ]}
            ],
            response_format=ProductFormat,
            max_completion_tokens=800,
            temperature=0,
            top_p=0.0001,
            seed=123
            )
        
        answer = response.__dict__['choices'][0].__dict__['message'].__dict__['content']
        self.set_status(answer, response.choices[0].message.parsed)


class TaskAgent():
    def __init__(self, name, domain, current_status:TaskFormat=None):
        self.name = name
        self.domain = domain
        self.current_status = current_status
        self.answer = None


    def set_status(self, answer, new_status:TaskFormat):
        self.current_status = new_status
        self.answer = answer

    def reset_status(self):
        self.current_status = None
        self.answer = None

    def get_sequence_string(self, sep=' -> '):
        return sep.join(map(str, self.current_status.valid_sequence))

    def get_dependency_table(self):
        headers=['Components', 'Depends On']
        try:
            df = pd.DataFrame({headers[0]: self.current_status.required_components, headers[1]: self.current_status.dependencies})
        except ValueError as e:
            logger.error(f"Invalid data format: {e}. \nRequired components: {self.current_status.required_components}. \nDependencies: {self.current_status.dependencies}")
            df = pd.DataFrame({headers[0]: [], headers[1]: []})        
        return df.to_string()

    def __str__(self):
        res = f"\n@@ --> Current task dependency table for {self.name} in {self.domain} domain <-- @@\n" \
            + f"{self.get_dependency_table()}\n"
        
        res += f"\n### Required components: {self.current_status.required_components}\n"

        if len(self.current_status.valid_sequence) > 0:
            res += f"### Possible valid sequence: {self.get_sequence_string()}\n"
        
        return res
    
    
    def getComponents(self, product:SceneAgent):
        if self.current_status is None:
            return None
        else:
            return {
                "ID": product.get_info_from_IDs(product.info.ID, self.current_status.required_components),
                "name": product.get_info_from_IDs(product.info.name, self.current_status.required_components),
                "color": product.get_info_from_IDs(product.info.color, self.current_status.required_components)
            }
        
    def getRequiredComponentsInfo(self, product:SceneAgent):
        if self.current_status is None:
            return None
        else:
            res = {}
            for id in self.current_status.required_components:
                assert id not in res
                index_id = product.get_ID_index(id)
                res[id] = {
                    "name": product.info.name[index_id],
                    "color": product.info.color[index_id]
                }
                
            return res
        
    def getRequiredComponentsDescription(self, product:SceneAgent):
        if self.current_status is None:
            return None
        else:
            res = {}
            for id in self.current_status.required_components:
                assert id not in res
                index_id = product.get_ID_index(id)
                res[id] = product.info.description[index_id]
                
            return res
        
    def getRequiredComponentsName(self, product:SceneAgent):
        if self.current_status is None:
            return None
        else:
            res = {}
            for id in self.current_status.required_components:
                assert id not in res
                index_id = product.get_ID_index(id)
                res[id] = product.info.name[index_id]
                
            return res
    
    def extractTaskFeatures(self, llm_client, llm_model, visual_instruction_img, product:SceneAgent):

        system_prompt = f"""
            You are a helpful task understanding agent for the {product.name} {self.name} in the {self.domain} industry domain for collaborative robotics.

            Your goal is to analyze the provided visual instruction and:
            1. Identify the required components,
            2. Infer ONLY the visually evident dependencies between them,
            3. Generate ONE valid assembly sequence that respects those dependencies.

            *** GENERAL RULES ***
            - All answers must be based ONLY on the provided image.
            - NEVER invent components or relationships not shown.
            - DO NOT use external world knowledge.
            - DO NOT assume functionality or semantics.
            - DO NOT infer dependencies because “it makes sense”.
            - DO NOT optimize or simplify the dependency graph.
            - len(dependencies) == len(required_components)
            - Every ID in dependencies must exist in required_components

            *** REQUIRED COMPONENT IDENTIFICATION ***
            - Use the component list dictionary as the ONLY source of valid component IDs and corresnponding features description.
            - A component is required ONLY if it is clearly visible in the visual instruction image.
            - In case of sequential numbered assembly steps, a required component may be obstructed at a certain step, but still it's required.
            - Components MUST match exactly by visual features such as:
                - dominant color,
                - shape,
                - number and placement of studs, holes, connectors,
                - markings or labels.
            - Similar-looking components MUST be carefully disambiguated.
            - If two or more components match equally well, the component MUST be excluded.
            - A component may be selected ONLY if it matches uniquely and unambiguously.
            - The IDs are unique for each component, so they appear in the list just once.
            - They must belong to the available components list.

            *** HOW TO RECOGNIZE DEPENDENCIES ***
            ** Temporal Precedences
            In case of sequential numbered assembly steps:
                - Component B assembled at step N and component A assembled at step N+1 (B before A)
                - Component B inserted into C at step N and component A mounted on top C and B at step N+1 (C before B and B before A)
                - If multiple components assembled at same step N, refer to spatial assembly precedences
            In case of obstructed component B at step N:
                - Step N-1: Component B inserted into C, then B visible (C before B)
                - Step N: Component A mounted on top of B or C, then B obstructed.
                - It means it is an assembly chain sequence with B obstructed between C and A (C before B and B before A)
            ** Spatial Precedences
            Infer a dependency ONLY when the visual instruction CLEARLY shows:
                - An arrow pointing from A to B (B before A).
                - Component A mounted on top of B (B before A).
                - Component A inserted into B (B before A).
                - Component A supporting B (A before B).

            If a relationship is not visually evident, DO NOT infer it.
            The first component to be assembled has empty list [] of dependencies.

            *** CRITICAL ALIGNMENT RULE ***
            - The dependencies list MUST have EXACTLY the same length as required_components.
            - The i-th entry of dependencies corresponds ONLY to required_components[i].
            - You MUST generate dependencies strictly in the same order as required_components.
            - If a component has no dependencies, its corresponding dependencies entry MUST be an empty list [].
            - You MUST verify length equality before producing the final output.
            - If lengths do not match, you MUST fix the output.

            *** ASSEMBLY SEQUENCE RULES ***
            - Permutation of required component IDs.
            - Must respect the dependency graph.
            - No duplicates.
            - No missing components.
            - Any valid topological ordering is acceptable.

            If ALL dependency lists are empty, return an empty valid_sequence [].

            *** OUTPUT FORMAT ***
            Return ONLY the TaskFormat JSON.
        """

        user_prompt = f"""
            *** INPUTS ***
            You have at your disposal:
            1. The component list dictionary of all the available components with IDs and corresnponding features description: {product.getListComponentsDescription()}.
            2. The visual instruction of the current assembly task (image).

            *** TASK ***
            Perform the following steps:
            1. Identify all the components that are required for the current {self.name} step.
            - Only include components that are visibly referenced in the visual instruction.
            - Exclude components not shown.
            2. For EACH required component, predict ONLY the dependencies that are CLEARLY indicated in the visual instruction.
            - If dependency uncertain → []
            3. Construct a dependency graph:
            - dependencies[i] contains the list of component IDs that must be assembled BEFORE required_components[i]
            4. Compute a valid assembly sequence that satisfies the dependency graph.
            - No duplicates
            - No cycles
            - Any valid topological order is acceptable
            - [] if no dependencies exist

            *** IMPORTANT CONSTRAINTS ***
            - All components and dependencies must be visually justified
            - Do NOT invent missing data
            - If uncertain, leave empty []
            - Output MUST match TaskFormat JSON schema exactly

            *** OUTPUT ***
            Return ONLY the following fields in JSON:
            1. required_components
            2. dependencies
            3. valid_sequence

            Example:
            {{
            "required_components": ["1","2","3"],
            "dependencies": [[],["1"],["1","2"]],
            "valid_sequence": ["1","2","3"]
            }}
        """

        response = llm_client.beta.chat.completions.parse(
            model=llm_model, 
            messages=[
                # --- System role ---
                {
                    "role": "system",
                    "content": system_prompt
                },
                # --- Task instruction + image ---
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text", 
                            "text": user_prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{visual_instruction_img}",
                                "detail": "high"
                            }
                        }
                    ]
                }

            ],
            response_format=TaskFormat,
            max_completion_tokens=600,
            top_p=0.0001,
            temperature=0,
            seed=123
            )
        
        answer = response.__dict__['choices'][0].__dict__['message'].__dict__['content']
        self.set_status(answer, response.choices[0].message.parsed)

class RecognitionAgent():
    def __init__(self, current_status:RecognitionFormat=None):
        self.current_status = current_status
        self.answer = None

    def set_status(self, answer, new_status:RecognitionFormat):
        self.current_status = new_status
        self.answer = answer

    def reset_status(self):
        self.current_status = None
        self.answer = None
    def __str__(self):
        res = f"\n[-STATE-] Recognized components: {self.current_status.recognized_components}"      
        return res
    
    def getRecognizedComponentsDescription(self, product:SceneAgent):
        if self.current_status is None:
            return None
        else:
            res = {}
            for id in self.current_status.recognized_components:
                assert id not in res
                index_id = product.get_ID_index(id)
                res[id] = product.info.description[index_id]
                
            return res

    def inspectAssembledComponents_(self, llm_client, llm_model, top_view_img, side_view_img, task:TaskAgent, product:SceneAgent):
    
        system_prompt = f"""
            You are a component recognition agent for {product.name} in {task.domain}.
            
            *** GOAL ***
            Identify assembled components using IDs from the provided list based ONLY on visual evidence.
            
            *** REASONING STEPS (Perform these before generating JSON) ***
            1. ANALYZE: Describe the workspace.
            2. SCAN: Locate features for each ID: {task.getRequiredComponentsDescription(product=product)}.
            3. VERIFY: Confirm at least one local distinguishing feature per match.
            4. EVALUATE: Ensure 90% confidence (clear) or 50% (occluded).
            
            *** RULES ***
            - No False Positives. If unsure, exclude.
            - No external knowledge.
            - Use ONLY the provided IDs.
        """

        user_prompt = "Identify the assembled components in the workspace images according to the required list."

        response = llm_client.beta.chat.completions.parse(
            model=llm_model, 
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{top_view_img}", "detail": "high"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{side_view_img}", "detail": "high"}}
                ]}
            ],
            response_format=RecognitionFormat,
            max_completion_tokens=1000, # Increased for reasoning headroom
            seed=123,
            # temperature and top_p removed for GPT-5.1 stability
        )
        
        answer = response.__dict__['choices'][0].__dict__['message'].__dict__['content']
        self.set_status(answer, response.choices[0].message.parsed)

    def inspectAssembledComponents(self, llm_client, llm_model, top_view_img, side_view_img, task:TaskAgent, product:SceneAgent):

        system_prompt = f"""
            You are a an helpful component recognition agent during the {product.name} {task.name} in {task.domain} industry domain for collaborative robotics.

            Your goal is to visually analyze the provided images to determine which required components are currently assembled.

            *** GENERAL RULES ***
            - All answers must be based ONLY on the provided images.
            - NEVER invent components not shown.
            - DO NOT use external world knowledge.
            - DO NOT assume functionality or semantics.
            - Avoid False Positives, is better to have High Precision.

            *** ASSEMBLED COMPONENT IDENTIFICATION ***
            - Use the required component list as the ONLY source of valid component IDs and corresponding features description.
            - A component is assembled ONLY if it is visible in AT LEAST ONE of the workspace images.
            - Components MUST match exactly by visual features such as: dominant color, shape, markings or labels.
            - Similar-looking components MUST be carefully disambiguated.
            - A component may be selected ONLY if it matches uniquely and unambiguously.
            - If two or more components match equally well, the component MUST be excluded.
            - The IDs are unique for each component, so they appear in the list just once.
            - The IDs must belong to the required components list.

            Before confirming a component match, you MUST verify at least ONE local distinguishing feature.
            If no local distinguishing feature is clearly visible, exclude the component.

            *** OUTPUT FORMAT ***
            Return ONLY the RecognitionFormat JSON.
        """

        user_prompt = f"""
            *** INPUTS ***
            You have at your disposal:
            1. The list of the required components with IDs and corresponding features description: {task.getRequiredComponentsDescription(product=product)}.
            2. Current workspace from top and side views (first and second images).

            *** TASK ***
            The following are the steps to perform:
            1. Use the list of all available components as reference for comparison.
            2. Verify, for EACH of the required components, if they are assembled in the current {task.name} step.
                - A component is considered assembled ONLY if it is visible in AT LEAST ONE of the current workspace images.

            *** IMPORTANT RESTRICTIONS ***
            - Do NOT infer presence from:
                - Previously assembled components
                - Task context
                - Logical expectation
                - Textual description
            - Use ONLY the provided images for evidence.
            - It is acceptable to return an empty list.
                
            *** OUTPUT ***
            The following are the output results:
            1. IDs of the current assembled components.
        """
                
        response = llm_client.beta.chat.completions.parse(
            model=llm_model, 
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text", 
                            "text": user_prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{top_view_img}",
                                "detail": "high"
                            }
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{side_view_img}",
                                "detail": "high"
                            }
                        }
                    ]
                }
                ],
            response_format=RecognitionFormat,
            max_completion_tokens=400,
            temperature=0,
            seed=123,
            top_p=1
        )

        answer = response.__dict__['choices'][0].__dict__['message'].__dict__['content']
        self.set_status(answer, response.choices[0].message.parsed)

class PredictionAgent():
    def __init__(self, current_status=None):
        self.current_status = current_status
        self.answer = None
        self.next_component = None
        self.predicted_components = []
        self.assembled_components = []

    def set_status(self, answer, new_status:InstructionFormat):
        self.current_status = new_status
        self.answer = answer

    def set_next(self, next_comonent):
        self.next_component = next_comonent

    def update_status(self, next_component, instruction):
        if self.current_status is not None:
            self.next_component = next_component
            self.current_status.instruction = instruction

    def reset_status(self):
        self.current_status = None
        self.answer = None
        self.next_component = None
        self.predicted_components = []
        self.assembled_components = []

    def getAssembledComponentsName(self, product:SceneAgent):
        if self.assembled_components == []:
            return None
        else:
            res = {}
            for id in self.assembled_components:
                assert id not in res
                index_id = product.get_ID_index(id)
                res[id] = product.info.name[index_id]
                
            return res
        
    def getNextComponentName(self, product:SceneAgent):
        if self.next_component is None:
            return None
        else:
            res = {}
            index_id = product.get_ID_index(self.next_component)
            res[id] = product.info.name[index_id]  
            return res

    def update_prediction(self, task_agent:TaskAgent, recognition_agent:RecognitionAgent):
        self.predicted_components = self.predict_hidden_components(task_agent, recognition_agent)

    def update_assembled_components(self, recognition_agent:RecognitionAgent):
        self.assembled_components = list(set(recognition_agent.current_status.recognized_components).union(set(self.predicted_components)))

    def predict_hidden_components(self, task_agent:TaskAgent, recognition_agent:RecognitionAgent):
        recognized_components = recognition_agent.current_status.recognized_components
        dependencies = task_agent.current_status.dependencies
        required_components = task_agent.current_status.required_components

        return merge_dependency_chains(required_components, dependencies, recognized_components)
    
    def predict_next_component(self, task_agent:TaskAgent):
        dependencies = task_agent.current_status.dependencies
        required_components = task_agent.current_status.required_components

        candidates = predict_next_component_candidates(required_components, dependencies, self.assembled_components)

        if len(candidates) > 0:
            self.set_next(select_best_candidate(candidates, task_agent.current_status.valid_sequence))
        else:
            self.set_next(None)


    def __str__(self):
        res = f"\n[-STATE-] Assembled components: {self.assembled_components}\n" \
            + f"[-STATE-] Next component: {self.next_component}\n" \
            + f"[-STATE-] Instruction: {self.current_status.instruction if self.current_status is not None else ''}\n"
        
        return res
    
    def predictNextComponent(self, llm_client, llm_model, language, visual_instruction_img, task:TaskAgent, product:SceneAgent): # instruction_img

        system_prompt = f"""
            You are a prediction agent in collaborative robotics for human-robot assembly.

            Your task is to determine which component the human should assemble next,
            based on current assembled components, required components, and dependency graph.

            *** GENERAL RULES ***
            - All answers must be based ONLY on the provided data.
            - NEVER invent components not present.
            - DO NOT use external world knowledge.
            - DO NOT assume functionality or semantics.

            *** NEXT COMPONENT SELECTION ***
            - Use the required component list as the ONLY source of valid component IDs and corresponding component names.
            - The dependency graph specifies, for each required component, the list of component IDs that must be assembled BEFORE that component.
            - Must be a required component.
            - Must NOT be already assembled.
            - Must NOT violate the dependence relationships specified in the dependency graph.
            - ALL its direct predecessors must be ALREADY assembled.
            - Return a single ID.

            *** INSTRUCTION GENERATION ***
            Generate a simplified text instruction (in {language}) explaining how the operator should assemble the choosen next component,
            based on the dependencies, current assembled components and visual instruction.
            Instructions should be:
            - brief
            - clear
            - actionable
            - not generic
            - reference relative position or orientation when possible with respect to its direct predecessor components already assembled
            - max 10/15 words

            *** OUTPUT FORMAT ***
            Return ONLY the PredictionFormat JSON.

            If no valid component can be selected, return:
            - next_component: None
            - instruction: ""
        """

        user_prompt = f"""
            *** INPUTS ***
            1. Assembled components:
            {self.assembled_components}

            2. Required components:
            {task.getRequiredComponentsName(product)}

            3. Dependency graph:
            {task.current_status.dependencies}
            The dependency graph specifies, for each required component, the list of component IDs that must be assembled BEFORE that component.

            4. Visual instruction image.

            *** TASK ***
            1. Predict the next component the operator should assemble,
            without violating the dependency constraints.
            2. Provide a brief text instruction in {language} describing how to assemble it.

            *** OUTPUT ***
            The following are the output results:
            1. ID of the next component.
            2. Text instruction.
        """

        response = llm_client.beta.chat.completions.parse(
            model=llm_model, 
            messages=[                        
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text", 
                            "text": user_prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{visual_instruction_img}",
                                "detail": "low"
                            }
                        }
                    ],
                }
            ],
            response_format=PredictionFormat,
            max_completion_tokens=200,
            temperature=0,
            top_p=0,
            seed=123
            )
        answer = response.__dict__['choices'][0].__dict__['message'].__dict__['content']
        self.set_status(answer, response.choices[0].message.parsed)

    def generateNextInstruction_(self, llm_client, llm_model, language, visual_instruction_img, task:TaskAgent, product:SceneAgent):
        # PRE-COMPUTE: Identify immediate neighbors for spatial anchoring
        try:
            idx = task.current_status.required_components.index(self.next_component)
            target_deps_ids = task.current_status.dependencies[idx]
            target_deps_names = [product.get_info_from_ID(product.info.name, d) for d in target_deps_ids]
        except (ValueError, IndexError):
            target_deps_names = []

        system_prompt = f"""
            You are a Collaborative Robotics Assistant for {product.name} assembly.
            Goal: Brief, natural and actionable instructions (max 12 words) in {language}.
            
            *** RULES ***
            - Reference the Next Component by name.
            - RELATE it to its prerequisites: {', '.join(target_deps_names) if target_deps_names else 'the workspace'}.
            - Use directional adverbs (above, left, into, flush).
            - Return ONLY InstructionFormat JSON.
        """

        user_prompt = f"""
            Next Component: {self.getNextComponentName(product)}
            Prerequisites already in place: {', '.join(target_deps_names)}
            
            Task: Based on the Visual Instruction (manual), write the assembly step.
        """

        response = llm_client.beta.chat.completions.parse(
            model=llm_model, 
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/png;base64,{visual_instruction_img}",
                        "detail": "low" 
                    }}
                ]},
            ],
            response_format=InstructionFormat,
            max_completion_tokens=150,
            seed=123,
            reasoning_effort="none" # Toggle this for GPT-5.1 speed
        )

        # OPTIMIZED ACCESS: No more __dict__ nesting
        parsed_output = response.choices[0].message.parsed
        self.set_status(parsed_output.instruction, parsed_output)
    
    def generateNextInstruction(self, llm_client, llm_model, language, visual_instruction_img, task:TaskAgent, product:SceneAgent):
        try:
            idx = task.current_status.required_components.index(self.next_component)
            target_deps_ids = task.current_status.dependencies[idx]
        except (ValueError, IndexError):
            target_deps_ids = []

        system_prompt = f"""
            You are a Collaborative Robotics Assistant for the {product.name} assembly.
            Your goal: Generate a high-precision assembly instruction for the next component to be assembled by a human operator.
            
            *** GENERAL RULES ***
            - All answers must be based ONLY on the provided data.
            - NEVER invent components not present.
            - DO NOT use external world knowledge.
            - DO NOT assume functionality or semantics.

            *** INSTRUCTION GENERATION ***
            Generate a simplified text instruction (in {language}) explaining how the operator should assemble the next component,
            based on the dependencies, current assembled components and visual instruction.
            Instructions should be:
            - brief
            - clear
            - actionable
            - not generic
            - reference relative position or orientation when possible with respect to its direct predecessor components already assembled
            - max 10/15 words

            *** OUTPUT FORMAT ***
            Return ONLY the InstructionFormat JSON.
        """
        user_prompt = f"""
            *** INPUTS ***
            1. Assembled components with ID and corresponding name:
            {self.getAssembledComponentsName(product)}

            2. Direct ID predecessors already assembled: {target_deps_ids}

            3. Visual Instruction (image): is the official technical manual to identify the specific insertion point for {self.next_component} relative to its neighbors.

            4. Next component ID and name: {self.getNextComponentName(product)}.

            *** TASK ***
            Based on the visual instruction, provide a brief text instruction in {language} describing how the operator should assemble the next component.
            
            *** OUTPUT ***
            The following are the output results:
            1. Text instruction.
        """

        response = llm_client.beta.chat.completions.parse(
            model=llm_model, 
            messages=[                        
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text", 
                            "text": user_prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{visual_instruction_img}",
                                "detail": "low"
                            }
                        }
                    ],
                }
            ],
            response_format=InstructionFormat,
            max_completion_tokens=50,
            temperature=0,
            seed=123
            )
        parsed_output = response.choices[0].message.parsed
        self.set_status(parsed_output.instruction, parsed_output)

    def assembleFiniteProducts(self, llm_client, llm_model, language, final_instruction_img, task:TaskAgent, product:SceneAgent):

        system_prompt = f"""
            You are a final assembly assistant agent for the {product.name} {task.name} in the {task.domain} domain for collaborative robotics.

            Your role is to generate **clear, ordered, and visually grounded text instructions** to assemble together the finite sub-products shown in the final visual instruction image.

            *** GENERAL RULES ***
            - All instructions MUST be based ONLY on what is explicitly visible in the image.
            - DO NOT assume hidden mechanisms, snap forces, or internal connections.
            - DO NOT use external knowledge about LEGO, products, or typical assemblies.
            - DO NOT invent steps that are not visually justified.
            - If a connection or orientation is not clearly visible, describe it as "align" or "place" without assuming how it locks.

            *** INSTRUCTION STYLE ***
            - Use short, atomic steps.
            - Each step should describe exactly ONE action.
            - Refer to sub-products by visible features (color, shape, position), NOT by assumed names.
            - Use neutral, descriptive language suitable for human-robot collaboration.

            *** SAFETY & EXECUTION AWARENESS ***
            - Avoid ambiguous verbs (e.g., “attach firmly”).
            - Prefer observable actions (e.g., “place on top”, “insert into”, “align with”).
            - Maintain a logical and safe assembly order based on the image.

            Your output must be understandable and executable by a human or a robot following step-by-step instructions.
            """

        user_prompt = f"""
            The uploaded image shows the final visual instruction for assembling a finite product composed of multiple sub-products.

            *** TASK ***
            Generate simplified and clear step-by-step text instructions (in {language}) to assemble together all visible sub-products shown in the image.

            *** INSTRUCTIONS ***
            - Describe only what is clearly visible.
            - Assume all sub-products are already individually assembled.
            - Focus only on how the sub-products are combined together.
            - Use a numbered list.
            - One action per step.

            *** OUTPUT FORMAT ***
            - Numbered steps (1., 2., 3., ...)
            - Plain text only
            - No explanations or assumptions
            """


        response_final = llm_client.beta.chat.completions.parse(
            model=llm_model, 
            messages=[
                
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text", 
                            "text": user_prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{final_instruction_img}",
                                "detail": "high"
                            },
                        }
                    ],
                }
            ],
            max_completion_tokens=300,
            top_p=0,
            temperature=0,
            seed=123
        )
        answer_final = response_final.__dict__['choices'][0].__dict__['message'].__dict__['content']
        return answer_final
    
class UnifiedAgent():
    def __init__(self, current_status:UnifiedFormat=None):
        self.current_status = current_status
        self.answer = None

    def set_status(self, answer, new_status:UnifiedFormat):
        self.current_status = new_status
        self.answer = answer

    def reset_status(self):
        self.current_status = None
        self.answer = None

    def __str__(self):
        res = f"\n[-STATE-] Recognized components: {self.current_status.recognized_components}\n" \
            + f"[-STATE-] Assembled components: {self.current_status.assembled_components}\n" \
            + f"[-STATE-] Next component: {self.current_status.next_component}\n" \
            + f"[-STATE-] Instruction: {self.current_status.instruction}\n"    
        return res
    
    def getRecognizedComponentsDescription(self, product:SceneAgent):
        if self.current_status is None:
            return None
        else:
            res = {}
            for id in self.current_status.recognized_components:
                assert id not in res
                index_id = product.get_ID_index(id)
                res[id] = product.info.description[index_id]
                
            return res
        
    def getAssembledComponentsName(self, product:SceneAgent):
        if self.current_status is None:
            return None
        else:
            res = {}
            for id in self.current_status.assembled_components:
                assert id not in res
                index_id = product.get_ID_index(id)
                res[id] = product.info.name[index_id]
                
            return res
        
    def getNextComponentName(self, product:SceneAgent):
        if self.current_status is None:
            return None
        else:
            res = {}
            next_id = self.current_status.next_component
            index_id = product.get_ID_index(self.current_status.next_component)
            res[next_id] = product.info.name[index_id]  
            return res


    def inspectAndGenerateInstruction(
        self, 
        llm_client, 
        llm_model, 
        language: str, 
        top_view_img: str, 
        side_view_img: str, 
        visual_instruction_img: str, 
        task: TaskAgent, 
        product: SceneAgent
    ):
        """
        Unified VLM agent function that performs:
        1. Visual component recognition from workspace images.
        2. State inference of all assembled components using visual evidence (from the recognized components) and the task dependency graph.
        3. Next component prediction based on dependencies and current assembly progress.
        4. Textual instruction generation for the next component aided by the visual instruction manual.
        """

        system_prompt = f"""
        You are a Collaborative Robotics Assistant and component recognition agent for the {product.name} {task.name} in the {task.domain} industry domain.

        Your goal is to perform a comprehensive multimodal reasoning process:
        1. RECOGNIZE: Visually identify which required components are currently visible and assembled in the workspace images (top and side views).
        2. INFER ASSEMBLED: Determine the complete set of assembled components (including non-visible prerequisite components implied by the task dependency graph).
        3. PREDICT NEXT: Determine the next component to be assembled based on the task dependency graph and current assembled components.
        4. GENERATE INSTRUCTION: Create a brief, clear, actionable text instruction in {language} for assembling the next component, referencing relative positions/orientation to direct predecessors using the visual instruction image.

        *** GENERAL RULES ***
        - All answers must be based ONLY on the provided data and images.
        - NEVER invent components not present.
        - DO NOT use external world knowledge.
        - Avoid False Positives; prioritize High Precision.
        - The dependency graph specifies, for each component, the list of component IDs that must be assembled BEFORE that component. If a component is assembled, all its prerequisite dependencies are also considered assembled.

        *** OUTPUT FORMAT ***
        Return ONLY the UnifiedFormat JSON matching the schema.
        """

        user_prompt = f"""
        *** INPUTS ***
        1. Required components list with IDs and descriptive features: {task.getRequiredComponentsDescription(product=product)}. 
           Component IDs and names are: {list(task.getRequiredComponentsName(product=product).values())}.
        2. Task dependency graph: {task.current_status.dependencies}.
        3. Workspace images: Top view (Image 1) and side view (Image 2).
        4. Visual instruction manual (Image 3): Official technical manual showing the specific insertion point for the next component relative to its neighbors.

        *** TASK STEPS ***
        1. Identify recognized visible components from the workspace images (refer ONLY their IDs).
        2. Compute all assembled components (combining visible recognitions with dependency graph closure).
        3. Determine the next component ID to assemble.
        4. Generate a brief text instruction (max 10-15 words, in {language}) on how to assemble the next component (refer its name) relative to its predecessors.

        *** OUTPUT ***
        Provide the result matching the UnifiedFormat structure.
        """

        response = llm_client.beta.chat.completions.parse(
            model=llm_model, 
            messages=[                        
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text", 
                            "text": user_prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{top_view_img}",
                                "detail": "high"
                            }
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{side_view_img}",
                                "detail": "high"
                            }
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{visual_instruction_img}",
                                "detail": "low"
                            }
                        }
                    ],
                }
            ],
            response_format=UnifiedFormat,
            max_completion_tokens=600,
            temperature=0,
            seed=123,
            top_p=1
        )

        parsed_output = response.choices[0].message.parsed
        answer = response.__dict__['choices'][0].__dict__['message'].__dict__['content']

        self.set_status(answer, parsed_output)

class CheckerAgent():
    def __init__(self, current_status:CheckerFormat=None):
        self.current_status = current_status
        self.answer = None

    def set_status(self, answer, new_status:CheckerFormat):
        self.current_status = new_status
        self.answer = answer

    def reset_status(self):
        self.current_status = None
        self.answer = None

    def __str__(self):
        res = f"\n[-STATE RECOVER-] Identified: {self.current_status.identified}\n"  
        res += f"[-STATE RECOVER-] Valid position: {self.current_status.valid_position}\n" 
        res += f"[-STATE RECOVER-] Valid orientation: {self.current_status.valid_orientation}\n" 
        res += f"[-STATE RECOVER-] Valid state: {self.current_status.valid_state}\n"  
        res += f"[-STATE RECOVER-] Instruction: {self.current_status.recover_instruction}\n"    
        return res
    
    def isValidState(self, llm_client, llm_model, language, top_view_img, side_view_img, visual_instruction_img, task:TaskAgent, product:SceneAgent, prediction:PredictionAgent):
        
        system_prompt = f"""
            You are an helpful validation agent during the {task.name} of a {product.name} in {task.domain} industry domain for collaborative robotics.

            Based on the top and side views of the workspace, the visual instruction, the last assembled component, and the previously assembled components, your job is to check if 
            the current assembly status is valid.

            *** CORRECT ASSEMBLY RULES ***
            - Check the workspace images with the visual instruction image to establish if the current assembly status is valid or not.
            - An assembly status is valid if the last assembled component in the workspace images is assembled in the right way, as established in the visual instruction.
            - A component is assembled in the right way if:
                1. it is visible in at least one of the workspace images
                2. the position and orientation is the same as in the visual instruction image
            - In case the current assembly status is valid, no instruction is needed to recover. If it is not valid, generate an accurate text instruction 
            (in {language}) explaining step-by-step how to recover from the invalid state.

            *** OUTPUT FORMAT ***
            Return ONLY the CheckerFormat JSON.
        """

        user_prompt = f"""
            *** INPUTS ***
            1. Previously assembled components with ID and corresponding name:
            {prediction.getAssembledComponentsName(product)}

            2. Last assembled component with ID and corresponding name: {prediction.getNextComponentName(product)}

            3. Current workspace status with top view (first image) and side view (second image).
            
            4. Visual Instruction: is the official technical manual to be used as reference (third image).


            *** TASK ***
            Based on the visual instruction and current state, return if the current assembly state is valid or not.
            Only in case of invalid state, provide a brief recovery text instruction in {language} describing how the operator should recover from the last assembled component.
            
            *** OUTPUT ***
            The following are the output results:
            1. valid_state
            1. recover_instruction
        """

        response = llm_client.beta.chat.completions.parse(
            model=llm_model, 
            messages=[                        
                {
                    "role": "system",
                    "content": f"{system_prompt}"
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text", 
                            "text": f"{user_prompt}"   
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{top_view_img}",
                                "detail": "high"
                            }
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{side_view_img}",
                                "detail": "high"
                            }
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{visual_instruction_img}",
                                "detail": "low"
                            }
                        }
                    ],
                }
            ],
            response_format=CheckerFormat,
            max_completion_tokens=300,
            seed=123
            )
        self.set_status(response.choices[0].message.parsed)


    def isValidState_gt(self, llm_client, llm_model, language, next_info, preds_info, top_view_img, side_view_img, visual_instruction_img, task:TaskAgent, product:SceneAgent):
        system_prompt = f"""
            You are an expert Industrial Quality Assurance Agent. Your task is to perform a visual inspection at current {product.name} assembly step.            
            You are a PESSIMIST agent, assuming that the current state is not valid (so default variables are False) and MUST prove the opposite by inspection tasks. 

            *** GENERAL RULES ***
            - All answers must be based ONLY on the provided images.
            - NEVER invent components not shown.
            - DO NOT use external world knowledge.
            - Avoid False Positives, is better to have High Precision.

            *** INSPECTION TASKS ***
            1. Search if the target component is physically present the workspace.
                - A component is idetified ONLY if it is visible in AT LEAST ONE of the workspace views (Images 1 & 2).
                - The component MUST match exactly by visual features such as: dominant color, shape, markings or labels.
                - Similar-looking components MUST be carefully disambiguated.
                - A component may be identified ONLY if it matches uniquely and unambiguously.
                - If idetified, set 'identified: true', otherwise skip directly to the last task.
            2. Extract the target component's positioning description from workspace views (Images 1 & 2) and store it in 'desc1'. Describe the exact peg/hole or mounting point location and its relative position to its sibilings (if any).
            3. Identify the target component in the Visual Instruction (Image 3), extract its positioning description and store it in 'desc2'. Describe the exact peg/hole or mounting point location and its relative position to its sibilings (if any).
            4. Are the positions of target component described in 'desc1' and 'desc2' be IDENTICAL? Their position is EXACTLY the same?
                - If YES, set 'valid_position: true', otherwise skip directly to the last task.
            5. Extract the target component's orientation/rotation description from workspace views (Images 1 & 2) and store it in 'desc1'. Describe the visible visual features (e.g., markers or labels) and/or the exact component "face" pointing direction.
            6. Identify the target component in the Visual Instruction (Image 3), extract its orientation/rotation description and store it in 'desc2'. Describe the visible visual features (e.g., markers or labels) and/or the exact component "face" pointing direction.
            7. Are the orientation/rotation of target component described in 'desc1' and 'desc2' be IDENTICAL? Their orientation/rotation is EXACTLY the same?
                - If YES, set 'valid_orientation: true'.
            8. Set 'valid_state': 'identified' AND 'valid_position' AND 'valid_orientation'. If 'valid_state: false', then provide a simple, direct and short recovery instruction in {language} describing how the operator should recover to correctly assembly the target component from current state (refer to assembled sibilings).


            Return ONLY CheckerFormat JSON.
        """

        user_prompt = f"""
            Compare the following images to validate the assembly of the target component.

            TARGET COMPONENT (ID with corresponding description): {next_info}
            
            IMAGE REFERENCE:
            - Image 1: Workspace Top View
            - Image 2: Workspace Side View
            - Image 3: Official Manual for Visual Instruction (The Ground Truth)

            ASSEMBLY CONTEXT:
            Sibilings (IDs with corresponding description): {preds_info}

            Perform the inpection tasks and only if 'valid_state' is False provide a recovery instruction.
        """

        response = llm_client.beta.chat.completions.parse(
            model=llm_model, 
            messages=[                        
                {
                    "role": "system",
                    "content": f"{system_prompt}"
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text", 
                            "text": f"{user_prompt}"   
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{top_view_img}",
                                "detail": "high"
                            }
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{side_view_img}",
                                "detail": "high"
                            }
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{visual_instruction_img}",
                                "detail": "high"
                            }
                        }
                    ],
                }
            ],
            response_format=CheckerFormat,
            max_completion_tokens=300,
            temperature=0,
            )
        answer = response.__dict__['choices'][0].__dict__['message'].__dict__['content']
        self.set_status(answer, response.choices[0].message.parsed)