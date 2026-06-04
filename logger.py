import time
from utils import *
import threading
import logging

class LOGGER():
    def __init__(self, sampling_period, robot, id, test, model, date):
        self.sampling_period = sampling_period
        self.robot = robot
        self.id, self.test, self.model, self.date = id, test, model, date

        self.scene_agent_time = []
        self.task_agent_time = []
        self.prediction_agent_time = []
        self.recognition_agent_time = []
        self.checker_agent_time = []
        self.human_time = []
        self.robot_time = []
        self.hrc_time = []
        self.components_time = {}   # checker agent?, recognition agent, prediction agent, robot, human and HRC time for each component ID  

        self.agent_time = [] # [id, test, model, date, timestamp, agent, component, time]

        self.log_data = []
        self.log_active = False
        self.t_start = time.time()
        self.t_end = None


    def setup_logging(log_file="test.log"):
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(levelname)s | %(message)s"
        )

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)

        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)

        # Avoid duplicate handlers if setup is called twice
        if not root_logger.handlers:
            root_logger.addHandler(file_handler)
            root_logger.addHandler(console_handler)


    # Logging function (runs in a separate thread)
    def log_robot_traj_data(self):
        while self.log_active:
            timestamp = time.time() - self.t_start

            # end-effector data
            pose = self.robot.get_tcp_pose()
            pose = [round(x, 4) for x in pose]
            vel = self.robot.get_tcp_vel()
            vel = [round(x, 4) for x in vel]
            acc = self.robot.get_tcp_acc()
            acc = [round(x, 4) for x in acc]

            # joint data
            q = self.robot.get_joint_positions()
            q = [round(x, 4) for x in q]
            qd = self.robot.get_joint_vel()
            qd = [round(x, 4) for x in qd]
            qdd = self.robot.get_joint_acc()
            qdd = [round(x, 4) for x in qdd]
            c = self.robot.get_joint_current()
            c = [round(x, 4) for x in c]

            # self.log_data.append([timestamp] + pose + vel + acc + q + qd + qdd + c)
            self.log_data.append([self.id, self.test, self.model, self.date, timestamp, pose, vel, acc, q, qd, qdd, c])
            time.sleep(self.sampling_period)


    def get_duration_time(self, agent_time):
        return sum([t[1]-t[0] for t in agent_time])       

    def __str__(self):
        res = f"\n@@ Assembly TIME statistics @@\n" \
            + f"-- Scene Agent: {round(self.get_duration_time(self.scene_agent_time), 2)}s\n" \
            + f"-- Task Agent: {round(self.get_duration_time(self.task_agent_time), 2)}s\n" \
            + f"-- Checker Agent: {round(self.get_duration_time(self.checker_agent_time), 2)}s\n" \
            + f"-- Recognition Agent: {round(self.get_duration_time(self.recognition_agent_time), 2)}s\n" \
            + f"-- Prediction Agent: {round(self.get_duration_time(self.prediction_agent_time), 2)}s\n" \
            + f"-- Robot: {round(self.get_duration_time(self.robot_time), 2)}s\n" \
            + f"-- Human: {round(self.get_duration_time(self.human_time), 2)}s\n" \
            + f"-- HRC: {round(self.get_duration_time(self.hrc_time), 2)}s\n" \
            + f"-- Total assembly: {round(self.t_end-self.t_start, 4)}s\n\n" \
            + "@@ Components TIME statistics @@\n"
        
        for component in self.components_time:
            checker_time = self.get_duration_time(self.components_time[component][0])
            recognition_time = self.get_duration_time(self.components_time[component][1])
            prediction_time = self.get_duration_time(self.components_time[component][2])
            robot_time = self.get_duration_time(self.components_time[component][3])
            human_time = self.get_duration_time(self.components_time[component][4])
            hrc_time = self.get_duration_time(self.components_time[component][5])
            llm_time = checker_time+recognition_time+prediction_time
            tot_time = llm_time+human_time+robot_time+hrc_time

            res = res \
            + f"-- ID: {component} | " \
            + f"Checker: {round(checker_time, 2)}s | " \
            + f"Recognition: {round(recognition_time, 2)}s | " \
            + f"Prediction: {round(prediction_time, 2)}s | " \
            + f"Robot: {round(robot_time, 2)}s | " \
            + f"Human: {round(human_time, 2)}s | " \
            + f"HRC: {round(hrc_time, 2)}s | " \
            + f"LLMs: {round(llm_time, 2)}s | " \
            + f"Tot.: {round(tot_time, 2)}s\n"
        
        return res

    def start_log(self):
        self.log_active = True
        self.thread = threading.Thread(target=self.log_robot_traj_data)
        self.thread.start()

    def save_log_(self, filename, data, fields):
        
        if not os.path.isfile(filename):
            with open(filename, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(fields)

        # Save to CSV
        with open(filename, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(data)

        logger.info(f"Data saved to {filename}.")

    def end_log(self):
        self.log_active = False
        self.thread.join()
        self.t_end = time.time()

    def save_log(self, robot_log_file, assembly_log_file):
        
        logger.info("Logging stopped. Saving to file...")
        
        general_fields = ["id", "test", "model", "date", "timestamp"]

        fields_robot = ["tcp_pose", "tcp_speed", "tcp_acc", "joint_pose", "joint_speed", "joint_acc", "current"]        
        fields_assembly = ["agent", "component", "time"]

        self.save_log_(robot_log_file, self.log_data, general_fields+fields_robot)
        self.save_log_(assembly_log_file, self.agent_time, general_fields+fields_assembly)

        # FileUtils.save_log_robot(robot_log_file, self.log_data, fields_robot)
        # FileUtils.save_log_assembly(assembly_log_file, 
        #                             [self.scene_agent_time, self.task_agent_time, self.checker_agent_time, self.recognition_agent_time, self.prediction_agent_time, self.human_time, self.robot_time, self.hrc_time], 
        #                             fields_assembly)
        # FileUtils.save_log_components(component_log_file, 
        #                             [*list(dict_components_time.values())], 
        #                             fields_components)