import json
import os


ground_truth, results = {}, {}

# ground_truth["1"] = {
#     # assembly steps
#     "1": {
#         "recognized_components": [],
#         "next_component": ["1"]
#     }, 
#     "2": {
#         "recognized_components": ["1"],
#         "next_component": ["2", "4"]
#     },
#     "3": {
#         "recognized_components": ["1", "2"],
#         "next_component": ["3", "4"]
#     },
#     "4": {
#         "recognized_components": ["1", "2", "4"],
#         "next_component": ["3"]
#     },
#     "5": {
#         "recognized_components": ["3", "4"],
#         "next_component": ["5", "6", "7", "8", "9"]
#     },
#     "6": {
#         "recognized_components": ["3", "4", "5"],
#         "next_component": ["6", "7", "8", "9"]
#     },
#     "7": {
#         "recognized_components": ["3", "4", "5", "6"],
#         "next_component": ["7", "8", "9"]
#     },
#     "8": {
#         "recognized_components": ["3", "4", "5", "6", "7"],
#         "next_component": ["8", "9"]
#     },
#     "9": {
#         "recognized_components": ["3", "4", "5", "6", "7", "8"],
#         "next_component": ["9"]
#     },
#     "10": {
#         "recognized_components": ["3", "4", "5", "6", "7", "8", "9"],
#         "next_component": None
#     }
# }

# results["1"] = {
#     # assembly steps
#     "1": {
#         "recognized_components": [[]],
#         "next_component": "1",
#         "instruction": "Place the chassis flat on the table, oriented with front facing you.",
#     }, 
#     "2": {
#         "recognized_components": [["1"]],
#         "next_component": "2",
#         "instruction": "Place motor on chassis front center, aligning pegs with matching holes.",
#     },
#     "3": {
#         "recognized_components": [["1", "2"]],
#         "next_component": "4",
#         "instruction": "Attach four yellow wheels to chassis corners, aligning holes with axle pegs.",
#     },
#     "4": {
#         "recognized_components": [["1", "2", "4"]],
#         "next_component": "3",
#         "instruction": "Place Body onto Motor and Chassis, aligning pegs, press firmly down.",
#     },
#     "5": {
#         "recognized_components": [["3", "4"]],
#         "next_component": "5",
#         "instruction": "Align Intake on car body top front; press down until fully seated.",
#     },
#     "6": {
#         "recognized_components": [["2", "3", "4", "5"]],
#         "next_component": "6",
#         "instruction": "Attach front bumper to body’s front underside, aligning side edges and screw holes.",
#     },
#     "7": {
#         "recognized_components": [["2", "3", "4", "5", "6"]],
#         "next_component": "7",
#         "instruction": "Place Roof on top of Body, aligning front edges and side studs.",
#     },
#     "8": {
#         "recognized_components": [["2", "3", "4", "5", "6", "7"]],
#         "next_component": "8",
#         "instruction": "Attach spoiler onto rear top of body, align holes, press down firmly.",
#     },
#     "9": {
#         "recognized_components": [["2", "3", "4", "5", "6", "7", "8"]],
#         "next_component": "9",
#         "instruction": "Attach lateral bumpers to chassis sides, aligning with body’s lower edges.",
#     },
#     "10": {
#         "recognized_components": [["2", "3", "4", "5", "6", "7", "8", "9"]],
#         "next_component": None,
#         "instruction": ""
#     }
# }


ground_truth["1"] = {
    # assembly steps
    "1": {
        "recognized_components": [],
        "next_component": ["6086771"]
    }, 
    "2": {
        "recognized_components": ["6086771"],
        "next_component": ["6330459", "4610745"]
    },
    "3": {
        "recognized_components": ["6086771", "6330459"],
        "next_component": ["4610745"]
    },
    "4": {
        "recognized_components": ["6086771", "6330459", "4610745"],
        "next_component": None
    }
}

ground_truth["2"] = {
    # assembly steps
    "1": {
        "recognized_components": [],
        "next_component": ["6335178"]
    }, 
    "2": {
        "recognized_components": ["6335178"],
        "next_component": ["6335170"]
    },
    "3": {
        "recognized_components": ["6335178", "6335170"],
        "next_component": ["4648231"]
    },
    "4": {
        "recognized_components": ["6335178", "6335170", "4648231"],
        "next_component": ["4648238"]
    },
    "5": {
        "recognized_components": ["6335178", "6335170", "4648238"],
        "next_component": ["6192849"]
    },
    "6": {
        "recognized_components": ["6335178", "6335170", "4648238", "6192849"],
        "next_component": None
    }
}

ground_truth["3"] = {
    # assembly steps
    "1": {
        "recognized_components": [],
        "next_component": ["6086771"]
    }, 
    "2": {
        "recognized_components": ["6086771"],
        "next_component": ["6056475", "6286272", "6056492"]
    },
    "3": {
        "recognized_components": ["6086771", "6056475"],
        "next_component": ["6286272", "6056492"]
    },
    "4": {
        "recognized_components": ["6086771", "6056475", "6286272"],
        "next_component": ["6056492"]
    },
    "5": {
        "recognized_components": ["6086771", "6056475", "6286272", "6056492"],
        "next_component": ["6330455", "6330456"]
    },
    "6": {
        "recognized_components": ["6086771", "6056475", "6286272", "6056492", "6330455"],
        "next_component": ["6330456"]
    },
    "7": {
        "recognized_components": ["6086771", "6056475", "6286272", "6056492", "6330455", "6330456"],
        "next_component": ["6226661"]
    },
    "8": {
        "recognized_components": ["6086771", "6056475", "6286272", "6056492", "6330455", "6330456", "6226661"],
        "next_component": None
    }
}

results["1"] = {
    # assembly steps
    "1": {
        "recognized_components": [[]],
        "next_component": "6086771",
        "instruction": "Place the yellow wheeled chassis on the workspace with studs facing upward.",
    }, 
    "2": {
        "recognized_components": [["6086771"]],
        "next_component": "6330459",
        "instruction": "Snap the black train engine front onto the yellow wheeled chassis studs.",
    },
    "3": {
        "recognized_components": [["6086771", "6330459"]],
        "next_component": "4610745",
        "instruction": "Attach the red window frame vertically onto the rear studs of chassis.",
    },
    "4": {
        "recognized_components": [["6330459", "4610745"]],
        "next_component": None,
        "instruction": ""
    }
}

results["2"] = {
    # assembly steps
    "1": {
        "recognized_components": [[]],
        "next_component": "6335178",
        "instruction": "Place the red wheeled chassis on the table with studs facing up.",
    }, 
    "2": {
        "recognized_components": [["6335178"]],
        "next_component": "6335170",
        "instruction": "Center the blue cupcake cup on top of the red wheeled chassis studs.",
    },
    "3": {
        "recognized_components": [["6335178", "6335170"]],
        "next_component": "4648231",
        "instruction": "Place yellow 2x2 brick centered on top studs of blue cupcake cup.",
    },
    "4": {
        "recognized_components": [["6335178", "6335170", "4648231"]],
        "next_component": "4648238",
        "instruction": "Place the yellow and white dome centered on top of the yellow brick.",
    },
    "5": {
        "recognized_components": [["6335178", "6335170", "4648238"]],
        "next_component": "6192849",
        "instruction": "Insert the yellow balloon stick vertically into the star hole on top.",
    },
    "6": {
        "recognized_components": [["6335178", "6335170", "4648238", "6192849"]],
        "next_component": None,
        "instruction": ""
    }
}
    

results["3"] = {
    # assembly steps
    "1": {
        "recognized_components": [[]],
        "next_component": "6086771",
        "instruction": "Place the yellow wheeled chassis on the workspace with studs facing up.",
    }, 
    "2": {
        "recognized_components": [["6086771"]],
        "next_component": "6056475",
        "instruction": "Place the blue 2x2 number 1 brick centered on the yellow chassis.",
    },
    "3": {
        "recognized_components": [["6086771", "6056475"]],
        "next_component": "6286272",
        "instruction": "Place the coral 2x2 number 2 brick in front of the blue 1.",
    },
    "4": {
        "recognized_components": [["6086771", "6056475", "6286272"]],
        "next_component": "6056492",
        "instruction": "Place lime 3 brick on chassis, front-right studs, number facing outward.",
    },
    "5": {
        "recognized_components": [["6086771", "6056475", "6286272", "6056492"]],
        "next_component": "6330455",
        "instruction": "Place yellow 2x2 brick with number 4 on top of blue number 1.",
    },
    "6": {
        "recognized_components": [["6086771", "6056475", "6286272", "6056492", "6330455"]],
        "next_component": "6330456",
        "instruction": "Place the light aqua 5 brick on top of the yellow 4 brick.",
    },
    "7": {
        "recognized_components": [["6086771", "6056475", "6286272", "6056492", "6330455", "6330456"]],
        "next_component": "6226661",
        "instruction": "Place the white gift box brick centered on top of the yellow brick.",
    },
    "8": {
        "recognized_components": [["6086771", "6056475", "6286272", "6056492", "6330455", "6330456", "6226661"]],
        "next_component": None,
        "instruction": ""
    }
}

def save_experiment(path, test_id):
    file_gt = os.path.join(path, f"gt_{test_id}.json")
    file_results = os.path.join(path, f"results_{test_id}.json")
    with open(file_gt, 'w') as f:
        json.dump(ground_truth, f, indent=4) # indent=4 lo rende leggibile a occhio nudo
    print(f"Experiment ground truth data saved to {file_gt}.")
    with open(file_results, 'w') as f:
        json.dump(results, f, indent=4) # indent=4 lo rende leggibile a occhio nudo
    print(f"Experiment ground truth data saved to {file_results}.")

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
    
def search(path):
    c = 0

    files = [e for e in os.listdir(path) if 'results_' in e]
    for filename in files:
        c += 1

        with open(os.path.join(path, filename), 'r') as f:
            data = json.load(f)

        for task in data:

            for assembly_step in data[task]:
                instr = data[task][assembly_step]["instruction"]

                print(f"{filename}: {instr.lower()}")

    print(c)


# save_experiment("./data/lego_duplo_10941/experiments", 86)
    