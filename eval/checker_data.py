import json
import os


checker_gt_car = {}
checker_gt_car["1"] = {
    "assembled_components": {
        "1": "Chassis", 
        "2": "Motor", 
        "3": "Body",
        "4": "Wheels",
        "6": "Front bumper",
        "9": "Lateral bumpers"
    },
    "next_component": {
        "5": "Intake"
    }, 
    "instr_path": "task_1.jpg",
    "identified": True,
    "valid_position": False,
    "valid_orientation": False,
    "valid_state": False
}

checker_gt_car["2"] = {
    "assembled_components": {
        "1": "Chassis", 
        "2": "Motor", 
        "3": "Body",
        "4": "Wheels",
        "5": "Intake",
        "9": "Lateral bumpers"
    },
    "next_component": {
        "6": "Front bumper"
    }, 
    "instr_path": "task_1.jpg",
    "identified": True,
    "valid_position": False,
    "valid_orientation": False,
    "valid_state": False
}

checker_gt_car["3"] = {
    "assembled_components": {
        "1": "Chassis", 
        "2": "Motor", 
        "3": "Body",
        "4": "Wheels",
        "5": "Intake",
        "6": "Front bumper",
        "9": "Lateral bumpers"
    },
    "next_component": {
        "8": "Spoiler"
    }, 
    "instr_path": "task_1.jpg",
    "identified": True,
    "valid_position": True,
    "valid_orientation": False,
    "valid_state": False
}

checker_gt_car["4"] = {
    "assembled_components": {
        "1": "Chassis", 
        "2": "Motor", 
        "3": "Body",
        "4": "Wheels",
        "5": "Intake",
        "6": "Front bumper",
        "8": "Spoiler",
        "9": "Lateral bumpers"
    },
    "next_component": {
        "7": "Roof"
    }, 
    "instr_path": "task_1.jpg",
    "identified": True,
    "valid_position": True,
    "valid_orientation": False,
    "valid_state": False
}
checker_gt_car["5"] = {
    "assembled_components": {
        "1": "Chassis", 
        "2": "Motor", 
        "4": "Wheels"
    },
    "next_component": {
        "3": "Body"
    }, 
    "instr_path": "task_1.jpg",
    "identified": True,
    "valid_position": True,
    "valid_orientation": True,
    "valid_state": True
}
checker_gt_car["6"] = {
    "assembled_components": {
        "1": "Chassis", 
        "2": "Motor",
        "3": "Body", 
        "4": "Wheels"
    },
    "next_component": {
        "5": "Intake"
    }, 
    "instr_path": "task_1.jpg",
    "identified": True,
    "valid_position": True,
    "valid_orientation": True,
    "valid_state": True
}
checker_gt_car["7"] = {
    "assembled_components": {
        "1": "Chassis", 
        "2": "Motor",
        "3": "Body", 
        "4": "Wheels",
        "5": "Intake"
    },
    "next_component": {
        "6": "Front bumper"
    }, 
    "instr_path": "task_1.jpg",
    "identified": True,
    "valid_position": True,
    "valid_orientation": True,
    "valid_state": True
}
checker_gt_car["8"] = {
    "assembled_components": {
        "1": "Chassis", 
        "2": "Motor",
        "3": "Body", 
        "4": "Wheels",
        "5": "Intake"
    },
    "next_component": {
        "6": "Front bumper"
    }, 
    "instr_path": "task_1.jpg",
    "identified": False,
    "valid_position": False,
    "valid_orientation": False,
    "valid_state": False
}


checker_gt_lego = {}
checker_gt_lego["1"] = {
    "assembled_components": {
        "6086771": "Yellow wheeled chassis"
    },
    "next_component": {
        "6056475": "Blue 2x2 brick with number 1"
    }, 
    "instr_path": "task_3.png",
    "identified": True,
    "valid_position": False,
    "valid_orientation": True,
    "valid_state": False
}
checker_gt_lego["2"] = {
    "assembled_components": {
        "6086771": "Yellow wheeled chassis",
        "6056475": "Blue 2x2 brick with number 1"
    },
    "next_component": {
        "6286272": "Coral 2x2 brick with number 2"
    }, 
    "instr_path": "task_3.png",
    "identified": True,
    "valid_position": False,
    "valid_orientation": True,
    "valid_state": False
}
checker_gt_lego["3"] = {
    "assembled_components": {
        "6086771": "Yellow wheeled chassis",
        "6056475": "Blue 2x2 brick with number 1"
    },
    "next_component": {
        "6286272": "Coral 2x2 brick with number 2"
    }, 
    "instr_path": "task_3.png",
    "identified": True,
    "valid_position": False,
    "valid_orientation": False,
    "valid_state": False
}
checker_gt_lego["4"] = {
    "assembled_components": {
        "6086771": "Yellow wheeled chassis",
        "6056475": "Blue 2x2 brick with number 1",
        "6286272": "Coral 2x2 brick with number 2",
        "6056492": "Lime 2x2 brick with number 3"
    },
    "next_component": {
        "6330455": "Yellow 2x2 brick with number 4"
    }, 
    "instr_path": "task_3.png",
    "identified": True,
    "valid_position": False,
    "valid_orientation": True,
    "valid_state": False
}
checker_gt_lego["5"] = {
    "assembled_components": {
        "6086771": "Yellow wheeled chassis",
        "6056475": "Blue 2x2 brick with number 1",
        "6286272": "Coral 2x2 brick with number 2",
        "6056492": "Lime 2x2 brick with number 3",
        "6330455": "Yellow 2x2 brick with number 4"
    },
    "next_component": {
        "6330456": "Light aqua 2x2 brick with number 5"
    }, 
    "instr_path": "task_3.png",
    "identified": True,
    "valid_position": False,
    "valid_orientation": True,
    "valid_state": False
}
checker_gt_lego["6"] = {
    "assembled_components": {
        "6086771": "Yellow wheeled chassis"
    },
    "next_component": {
        "6330459": "Black train engine front"
    }, 
    "instr_path": "task_1.png",
    "identified": True,
    "valid_position": False,
    "valid_orientation": True,
    "valid_state": False
}
checker_gt_lego["7"] = {
    "assembled_components": {
        "6086771": "Yellow wheeled chassis",
        "6330459": "Black train engine front"
    },
    "next_component": {
        "4610745": "Red window frame"
    }, 
    "instr_path": "task_1.png",
    "identified": True,
    "valid_position": True,
    "valid_orientation": False,
    "valid_state": False
}
checker_gt_lego["8"] = {
    "assembled_components": {
        "6335178": "Red wheeled chassis",
        "6335170": "Blue cupcake cup piece"
    },
    "next_component": {
        "4648231": "Yellow 2x2 brick with star hole"
    }, 
    "instr_path": "task_2.png",
    "identified": True,
    "valid_position": True,
    "valid_orientation": True,
    "valid_state": True
}
checker_gt_lego["9"] = {
    "assembled_components": {
        "6335178": "Red wheeled chassis"
    },
    "next_component": {
        "6335170": "Blue cupcake cup piece"
    }, 
    "instr_path": "task_2.png",
    "identified": True,
    "valid_position": True,
    "valid_orientation": True,
    "valid_state": True
}
checker_gt_lego["10"] = {
    "assembled_components": {
        "6086771": "Yellow wheeled chassis",
        "6056475": "Blue 2x2 brick with number 1",
        "6286272": "Coral 2x2 brick with number 2"
    },
    "next_component": {
        "6056492": "Lime 2x2 brick with number 3"
    }, 
    "instr_path": "task_3.png",
    "identified": True,
    "valid_position": True,
    "valid_orientation": True,
    "valid_state": True
}
checker_gt_lego["11"] = {
    "assembled_components": {
        "6086771": "Yellow wheeled chassis",
        "6330459": "Black train engine front"
    },
    "next_component": {
        "4610745": "Red window frame"
    }, 
    "instr_path": "task_1.png",
    "identified": True,
    "valid_position": True,
    "valid_orientation": True,
    "valid_state": True
}
checker_gt_lego["12"] = {
    "assembled_components": {
        "6086771": "Yellow wheeled chassis",
        "6056475": "Blue 2x2 brick with number 1",
        "6286272": "Coral 2x2 brick with number 2",
        "6056492": "Lime 2x2 brick with number 3",
        "6330455": "Yellow 2x2 brick with number 4",
        "6330456": "Light aqua 2x2 brick with number 5"
    },
    "next_component": {
        "6226661": "White gift box brick"
    }, 
    "instr_path": "task_3.png",
    "identified": True,
    "valid_position": True,
    "valid_orientation": True,
    "valid_state": True
}

def save_experiment(path_car, path_lego):
    file_gt_car = os.path.join(path_car, f"gt.json")
    with open(file_gt_car, 'w') as f:
        json.dump(checker_gt_car, f, indent=4) # indent=4 lo rende leggibile a occhio nudo
    print(f"Checker ground truth CAR data saved to {file_gt_car}.")

    file_gt_lego = os.path.join(path_lego, f"gt.json")
    with open(file_gt_lego, 'w') as f:
        json.dump(checker_gt_lego, f, indent=4) # indent=4 lo rende leggibile a occhio nudo
    print(f"Checker ground truth LEGO data saved to {file_gt_lego}.")


# save_experiment("./data/pupgo_racing_car/CheckerImages", "./data/lego_duplo_10941/CheckerImages")
    