# MaCoRoGPT: A multi-agent framework for collaborative robotics assembly based on Vision-Language Models

This repository contains all the code and instructions required to assist human in an assembly task using an VLM model (i.e., GPT-5.1) and an UR5e robotic arm from Universal Robot equipped with a OnRobot RG6 two-fingered gripper with two Realsense cameras fixed in the workspace.
The work presents the **Multi-agent Collaborative Robotics GPT (MaCoRoGPT), a framework for collaborative robot assistance with Vision Language Models (VLMs)**. 
The framework is composed by seven stages, including five VLM-based agents, i.e. **Component**, **Instruction**, **Recognition**, **Generation** and **Validation** agents. This system is able to assist operators (experienced and not, thanks to the generation of textual instructions) in assembly tasks
without requiring any markers or previous training.

<img src="flowchart.jpg" alt="architecture" width="800"/>

1. *Component Agent* perceive the compoments through one-shot analysis of prompted image of the current product assembly. It extract component information, such as identification number, name, description, quantity and color, that are usefult for the next steps.
2. *Instruction Agent*, thanks to the visual instructions prompted image, identify which of the all the components are necassary for the current assembly step, extract the component dependencies to perform the task and, if any, generate a possible valid sequence.
3. *Recognition Agent* leverages two prompted images of the current assembly status (top and side view) to recognize the assembled components.
4. Once choosen the next component to assemble, the *Generation Agent* leverages the visual instruction image to generate a textual instruction which is displayed to help the human operator.
5. *Validation Agent* (if activated with `--check_state`) leverages two prompted images of the current assembly status (top and side views) and the visual instruction image detect if the component has been assembled correctly.

At each step is displayed the current assembly status and the assembly images are saved in `Assembly_sequence_images` output folder of the specific test, and at the end the recorded robot data (i.e., trajectory) are saved into `robot_data.csv`.

The results of our work are presented and discussed in detail in our <a href=".">paper</a>.

In this repository is reported the code necessary to run the system with all the prompts and input images used. Furthermore, the pictures of each assembly step from both side and top views are saved in the `output` folder, enabling effective testing and evaluation of the framework. 


**EXPERIMENTAL SETUP**
1. Connect both RealSense cameras to PC USB ports.
2. Connect robot LAN cable to PC ETHERNET port.
3. Turn ON robot and then load URP program from the teach pendant to control the gripper.
4. Select the UR5e network profile from host PC for PC-robot communication.

**SOFTWARE SETUP**

The framework has been developed using Python 3.8.10. We run the experiments in a Docker container with Ubuntu 20.04 LTS.

1. Go to your path/to/src folder: 
      ```
      cd path/to/src/
      ```
2. Clone the MaCoRoGPT repository locally into your path/to/src folder:
      ```
      git clone git@github.com:rrapi/MaCoRoGPT.git
      ```
3. Clone the robot_container repository locally for Docker containerization (visit this GitHub <a href="https://github.com/rrapi/robot_container/tree/ai4hrc">repo</a>) as we did in our experiments (*):
      ```
      git clone -b ai4hrc --single-branch git@github.com:rrapi/robot_container.git
      ```
	Follow the instructions to install Docker.

   (*) Reproduce this step only if you want to run the experiments in a Docker container, otherwise skip it.

**ENVIRONMENT SETUP**

(*) Reproduce the steps 1-5 only if you want to run the experiments in a Docker container, otherwise skip them.

1. Go to docker folder (*): 
	```
	cd path/to/src/robot_container/docker/
      ```
2. In the corresponding docker-compose file (`dc_g11_<x11|vnc|nvidia>.yml`), modify properly the `path/to/MaCoRoGPT` in the `volumes` field (*).
3. Start the container (*):
      ```
      ./run_gazebo11.bash <x11|vnc|nvidia>
      ```

	In our experiments we run the container in `vnc` mode and connected at `http://localhost:3000/` web browser to visualize the HRI GUI.
4. Open another terminal window and attach to the container (*):
      ```
      docker exec -it simulator bash
      ```
5. Once inside the container, configure all devices and permissions (*):
      ```
      cd ~/src/MaCoRoGPT
      ./setup.sh robot
      ```
      (password: robot)

      Note: all devices must be connected before this command.
6. And install all required dependencies and libraries:
      ```
      ./installation.sh
      ```
      
      Note: to make executable a script file run:
      ```
      chmod +x script.sh
      ```
7. Set the OPENAI key and the GPT model in the `constants.py` file.
8. Two Intel Realsense D435i were used to take the photos of the mounting scenario; set the id of the cameras (you can find the id in the rear part of the camera) for the initialization of each camera object with the appropriate parse flag. Anyway, any RGB camera can be used to take pictures of the assembly scenario from two different viewpoints: from the side and from above.
	  
**EXPERIMENTAL TEST**

To begin a new assembly task, different from the two use cases tested by us, inside the `data` folder, create a new folder with `<USE_CASE>` name corresponding to `--use_case` parameter string value with underscore between words (e.g., if `--use_case="lego 10941"` &#8594; 'lego_10941' must be the folder name) and a subdirectory named `input`. In `data/<USE_CASE>/input` folder, be sure to provide all the data needed for the assembly task, such as component list image (named `components.<jpg|png>`), the workspace setup regarding the component positions in the scene (named `workspace_setup.py`), and visual instructions images (in another subdirectory named `visual_instructions`) including intermediate steps, corresponding results, and if needed, the final instruction (named `task_{i}.<jpg|png>`, `result_{i}.<jpg|png>`, and `final_instruction.<jpg|png>` dependong on task assembly steps). For a better and clear vision, have a look at the directory tree in the below example.

IMPORTANT: If the same assembly task is repeated, the output data are overwritten, so make sure to don't insert the same operator ID or test name/number.

Below, are listed all the arguments and values that can be passed for the experiment execution.

| Name | Flag | Dest | Type | Description | Choices | Default |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Robot IP** | `--robot_ip` | `ip` | str | IP address of the UR robot | N/A | N/A |
| **Top Camera ID** | `--top_camera_id` | `top_id` | str | ID of top view camera | N/A | N/A |
| **Side Camera ID** | `--side_camera_id` | `side_id` | str | ID of side view camera | N/A | N/A |
| **Robot Data** | `--output_robot` | `output_robot` | str | Data output (.csv) file to write to robot data | N/A | `robot_data.csv` |
| **Assembly Data** | `--output_assembly` | `output_assembly` | str | Data output (.csv) file to write to assembly data | N/A | `assembly_data.csv` |
| **Frequency** | `--frequency` | `frequency` | float | The frequency in Hz at which the data is sampled | N/A | `125.0` |
| **Use Case** | `--use_case` | `use_case` | str | Use-case or name of the experiment (corresponds to the experiment directory) | N/A | N/A |
| **Language** | `--language` | `language` | str | Choose the interaction language | `italian`<br>`english`<br>`french` | `english` |
| **Valid State** | `--check_state` | `check_state` | bool | In case you want to check if assembly step is valid (Validation agent enabled) | True/False | `False` |
| **Save Log** | `--save_log` | `save_log` | bool | In case you want to save the robot log and assembly step data | True/False | `False` |
| **Simulation** | `--demo` | `demo` | bool | All robot/vlm outputs are simulated | True/False | `False` |
| **Extract Features** | `--extract_features` | `extract_features` | bool | Extract component and task features (Component and Task agents enabled) even if already stored into the knowledge base (KB) | True/False | `False` |

1. Example of how to run the main program: 
      ```
      python main.py --robot_ip=<ROBOT_IP> --use_case=<USE_CASE> --top_camera_id=<TOP_CAMERA_ID> --side_camera_id=<SIDE_CAMERA_ID> --save_log
      ```
      Example:
      ```
      python main.py --robot_ip="172.xx.x.x" --use_case="pupgo racing car" --top_camera_id="109122072393" --side_camera_id="043322071223" --save_log
      ```  
2. At the beginning to each experiment you must insert some information:
	- Insert ID of the operator (e.g., 0001, operator1).
	- Insert test name/number (e.g., test1, 1).
3. Then, you will be asked to start the URP program from the teach pendant and the experiment begins.

If `--save_log` is enabled, the framework saves the robot data, test log and sequence images into the `data/<USE_CASE>/output/<ID_operator>/<test_name>` folder, while the assembly step data are saved into the `data/<USE_CASE>/output/assembly_data.csv` file.

In case of a new assembly task, it saves the components, task and prediction data related to the unseen assembly in the robot KB (`data/robot_kb.json`).

**EVALUATION**

To evaluate the single agents (also the unified one used for the ablation study), the framework performance (latency and accuracy analysis) and extract statistical data and plots, you can use the code and data present in `eval/`. In `eval/input/` folder there are all the csv files generated during all the experimental tests and used to calculate statistical data. In `eval/output/` folder instead, there are all the generated plots and csv files from the statistical study.

In particular, the following are the listed Python programs in `eval/`:

| Python program | Description |
| :--- | :--- |
| `accuracy_analysis.py` | Used to compute the accuracy statistics of the experimental tests |
| `agent_evaluator.py` | Used to define the `MultiAgentHRCEvaluator` class for the evaluation of the agents |
| `checker_data.py` | Used to define the ground truth for the *Validation Agent* based on the captured images of wrong/correct assembly steps saved in `data/<USE_CASE>/output/CheckerImages/` folder |
| `create_results_data.py` | Used to define: 1. structured ground truth based on the captured images during the assembly steps; 2. structured output/result data based on the agents outcome during each assembly step |
| `evaluate_success_rate.py` | Used to evaluate the success rate over all the experimental tests |
| `evaluate_unified_agent.py` | Used to evaluate and extract data of the unified agent from the simulation data of the experimental tests |
| `main_eval.py` | Used to evaluate and extract data of all the agents (except for the unified agent) from the ground truth and response during the experimental tests |
| `take_workspace_images.py` | Used to capture images of the workspace (correct/wrong assembly steps for the Checker agent) |
| `test_workspace_poses.py` | Used to test robot movements by reaching different object poses |
| `time_analysis.py` | Used to compute the latency statistics of the experimental tests |

This is an overview of the directory structure:
```
├── data
│   ├── lego_duplo_10941
│   ├── pupgo_racing_car
│   │   ├── input
│   │   │   ├── components.png
│   │   │   ├── workspace_setup.py
│   │   │   └── visual_instructions
│   │   │      ├── result_1.png
│   │   │      └── task_1.png
|   |   ├── output
│   │   │   ├── test_1/1
│   │   │   │   ├── Assembly_sequence_images
│   │   │   │   ├── test.log
│   │   │   │   └── robot_data.csv
│   │   │   ├── CheckerImages
│   │   │   ├── assembly_data.csv
│   │   │   ├── checker_eval_data.csv
│   │   │   ├── eval_data.csv
│   │   │   └── unified_eval_data.csv
│   │   └── experiments
│   │       ├── gt_1.json
│   │       └── results_1.json
│   └── robot_kb.json
├── eval
│   ├── input
│   ├── output
│   ├── accuracy_analysis.py
│   ├── agent_evaluator.py
│   ├── checker_data.py
│   ├── create_results_data.py
│   ├── evaluate_success_rate.py
│   ├── evaluate_unified_agent.py
|   ├── main_eval.py
│   ├── take_workspace_images.py
│   ├── test_workspace_poses.py
│   ├── time_analysis.py
├── LICENSE
├── README.md
├── agents.py
├── camera.py
├── constants.py
├── demo_classes.py
├── installation.sh
├── logger.py
├── main.py
├── plotter.py
├── requirements.txt
├── reverse.py
├── robot_controller.py
├── setup.sh
└── utils.py
```

# Issues and information
For any question, information or reporting any issue for the usage of this framework, please feel free to contact us.

# Bibliography
If you have found this work useful, please cite it:
```
@misc{rrapi2025,
      title={MaCoRoGPT: A multi-agent framework for collaborative robotics assembly based on Vision-Language Models}, 
      author={F. Rrapi and B. Portelli and G. Serra and L. Scalera},
      year={2026},
}
```

