import numpy as np
import yaml


class Config:
    def __init__(self, file_path) -> None:
        with open(file_path, "r") as f:
            config = yaml.load(f, Loader=yaml.FullLoader)

            self.control_dt = config["control_dt"]
            self.communication_dt = config["communication_dt"]

            self.lowcmd_topic = config["lowcmd_topic"]
            self.lowstate_topic = config["lowstate_topic"]
            self.policy_path = config["policy_path"]
            self.policy_type = config.get("policy_type", "mlp")
            self.rnn_hidden_size = config.get("rnn_hidden_size", 64)
            self.rnn_num_layers = config.get("rnn_num_layers", 1)

            self.leg_joint2motor_idx = config["leg_joint2motor_idx"]
            self.default_angles = np.array(config["default_angles"], dtype=np.float32)
            self.sit_angles = np.array(config["sit_angles"], dtype=np.float32)
            self.num_actions = config["num_actions"]

            self.stand_kp = self._as_action_array(config["stand_kp"])
            self.stand_kd = self._as_action_array(config["stand_kd"])
            self.ctrl_kp = self._as_action_array(config["ctrl_kp"])
            self.ctrl_kd = self._as_action_array(config["ctrl_kd"])

            self.ang_vel_scale = config["ang_vel_scale"]
            self.dof_pos_scale = config["dof_pos_scale"]
            self.dof_vel_scale = config["dof_vel_scale"]
            self.action_scale = config["action_scale"]
            self.cmd_scale = np.array(config["cmd_scale"], dtype=np.float32)
            self.auto_cmd = np.array(config.get("auto_cmd", [0.0, 0.0, 0.0]), dtype=np.float32)
            self.clip_observations = config.get("clip_observations", 100.0)
            self.clip_actions = config.get("clip_actions", 100.0)
            self.gait_period = config.get("gait_period", 0.8)
            
            self.num_single_obs = config["num_single_obs"]
            self.frame_stack = config["frame_stack"]
            self.state_transition_time = config.get("state_transition_time", 2.0)
            self.auto_start = config.get("auto_start", True)
            self.auto_damping_step = config.get("auto_damping_step", 50)
            self.auto_sit_step = config.get("auto_sit_step", 150)
            self.auto_stand_step = config.get("auto_stand_step", 250)
            self.auto_ctrl_step = config.get("auto_ctrl_step", 400)
            self.debug_interval = config.get("debug_interval", 50)

    def _as_action_array(self, value):
        if isinstance(value, list):
            arr = np.array(value, dtype=np.float32)
        else:
            arr = np.full(self.num_actions, value, dtype=np.float32)
        if arr.shape[0] != self.num_actions:
            raise ValueError(f"Expected {self.num_actions} gains, got {arr.shape[0]}")
        return arr
