import threading
import time

import numpy as np
import torch
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_, unitree_go_msg_dds__LowState_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_ as LowCmdGo
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_ as LowStateGo
from unitree_sdk2py.utils.crc import CRC
from unitree_sdk2py.utils.thread import RecurrentThread

from common.command_helper import create_damping_cmd, create_zero_cmd
from common.rotation_helper import get_gravity_orientation
from config import Config


locker = threading.Lock()

H1_NUM_MOTOR = 20
POS_STOP_F = 2.146e9
VEL_STOP_F = 16000.0


class H1JointIndex:
    # Right leg
    kRightHipYaw = 8
    kRightHipRoll = 0
    kRightHipPitch = 1
    kRightKnee = 2
    kRightAnkle = 11

    # Left leg
    kLeftHipYaw = 7
    kLeftHipRoll = 3
    kLeftHipPitch = 4
    kLeftKnee = 5
    kLeftAnkle = 10

    kWaistYaw = 6
    kNotUsedJoint = 9

    # Right arm
    kRightShoulderPitch = 12
    kRightShoulderRoll = 13
    kRightShoulderYaw = 14
    kRightElbow = 15

    # Left arm
    kLeftShoulderPitch = 16
    kLeftShoulderRoll = 17
    kLeftShoulderYaw = 18
    kLeftElbow = 19


WEAK_MOTORS = {
    H1JointIndex.kLeftAnkle,
    H1JointIndex.kRightAnkle,
    H1JointIndex.kRightShoulderPitch,
    H1JointIndex.kRightShoulderRoll,
    H1JointIndex.kRightShoulderYaw,
    H1JointIndex.kRightElbow,
    H1JointIndex.kLeftShoulderPitch,
    H1JointIndex.kLeftShoulderRoll,
    H1JointIndex.kLeftShoulderYaw,
    H1JointIndex.kLeftElbow,
}


class H1Controller:
    def __init__(self, config: Config, interface: str) -> None:
        self.config = config

        print("Loading policy network from:", config.policy_path)
        self.policy = torch.jit.load(config.policy_path, map_location="cpu")
        self.policy.eval()

        self.qj = np.zeros(config.num_actions, dtype=np.float32)
        self.dqj = np.zeros(config.num_actions, dtype=np.float32)
        self.action = np.zeros(config.num_actions, dtype=np.float32)
        self.target_dof_pos = config.default_angles.copy()
        self.euler = np.zeros(3, dtype=np.float32)
        self.phase = 0.0

        self.hidden_state = None
        self.cell_state = None
        if config.policy_type == "lstm":
            self.hidden_state = torch.zeros(
                config.rnn_num_layers, 1, config.rnn_hidden_size, dtype=torch.float32
            )
            self.cell_state = torch.zeros(
                config.rnn_num_layers, 1, config.rnn_hidden_size, dtype=torch.float32
            )

        self.state = "zero_torque"
        self.state_transition_total_steps = int(config.state_transition_time / config.control_dt)
        self.transition2sit_step = 0
        self.transition2sit_init_dof_pos = np.zeros(config.num_actions, dtype=np.float32)
        self.transition2stand_step = 0
        self.transition2stand_init_dof_pos = np.zeros(config.num_actions, dtype=np.float32)

        self.control_step_count = 0
        self.ctrl_debug_count = 0
        self.auto_timer = 0
        self.lowstate_count = 0
        self.last_lowstate_time = None
        self.low_cmd = unitree_go_msg_dds__LowCmd_()
        self.low_state = unitree_go_msg_dds__LowState_()

        self.init_low_cmd()

        self.lowcmd_publisher_ = ChannelPublisher(config.lowcmd_topic, LowCmdGo)
        self.lowcmd_publisher_.Init()

        self.lowstate_subscriber = ChannelSubscriber(config.lowstate_topic, LowStateGo)
        self.lowstate_subscriber.Init(self.low_state_go_handler, 10)

        self.lowCmdThread = RecurrentThread(
            interval=config.communication_dt,
            target=self.low_cmd_handler,
            name="LowCmdThread",
        )
        self.lowCmdThread.Start()

        self.mainControlThread = RecurrentThread(
            interval=config.control_dt,
            target=self.main_control_step,
            name="MainControlThread",
        )
        self.mainControlThread.Start()

    def init_low_cmd(self):
        self.low_cmd.head[0] = 0xFE
        self.low_cmd.head[1] = 0xEF
        self.low_cmd.level_flag = 0xFF
        self.low_cmd.gpio = 0
        for i in range(H1_NUM_MOTOR):
            self.low_cmd.motor_cmd[i].mode = 0x01 if i in WEAK_MOTORS else 0x0A
            self.low_cmd.motor_cmd[i].q = POS_STOP_F
            self.low_cmd.motor_cmd[i].kp = 0
            self.low_cmd.motor_cmd[i].dq = VEL_STOP_F
            self.low_cmd.motor_cmd[i].kd = 0
            self.low_cmd.motor_cmd[i].tau = 0

    def low_state_go_handler(self, msg: LowStateGo):
        self.low_state = msg
        self.lowstate_count += 1
        self.last_lowstate_time = time.time()

    def low_cmd_handler(self):
        try:
            self.low_cmd.crc = CRC().Crc(self.low_cmd)
            self.lowcmd_publisher_.Write(self.low_cmd)
        except Exception as e:
            import traceback

            traceback.print_exc()
            print(f"Error in LowCmdHandler: {e}")

    def damping_state(self):
        create_damping_cmd(self.low_cmd)

    def zero_torque_state(self):
        create_zero_cmd(self.low_cmd)

    def _set_leg_command(self, target_pos, kp, kd):
        dof_idx = self.config.leg_joint2motor_idx
        for j in range(self.config.num_actions):
            motor_idx = dof_idx[j]
            self.low_cmd.motor_cmd[motor_idx].q = float(target_pos[j])
            self.low_cmd.motor_cmd[motor_idx].dq = 0.0
            self.low_cmd.motor_cmd[motor_idx].kp = float(kp[j])
            self.low_cmd.motor_cmd[motor_idx].kd = float(kd[j])
            self.low_cmd.motor_cmd[motor_idx].tau = 0.0

    def move_to_sit_pos(self):
        alpha = min(self.transition2sit_step / self.state_transition_total_steps, 1.0)
        target_pos = self.transition2sit_init_dof_pos * (1.0 - alpha) + self.config.sit_angles * alpha
        self._set_leg_command(target_pos, self.config.stand_kp, self.config.stand_kd)
        self.transition2sit_step += 1

    def move_to_stand_pos(self):
        alpha = min(self.transition2stand_step / self.state_transition_total_steps, 1.0)
        target_pos = (
            self.transition2stand_init_dof_pos * (1.0 - alpha)
            + self.config.default_angles * alpha
        )
        self._set_leg_command(target_pos, self.config.stand_kp, self.config.stand_kd)
        self.transition2stand_step += 1

    def start_sit(self):
        if self.state != "damping":
            return

        print("Moving to sit pos.")
        dof_idx = self.config.leg_joint2motor_idx
        if self.lowstate_count > 0:
            for i in range(self.config.num_actions):
                self.transition2sit_init_dof_pos[i] = self.low_state.motor_state[dof_idx[i]].q
        else:
            self.transition2sit_init_dof_pos[:] = 0.0
            print("Warning: no lowstate received; sit transition starts from zero.")
        self.transition2sit_step = 0
        self.state = "sit"

    def start_stand(self):
        if self.state != "sit":
            return

        print("Moving to stand pos.")
        dof_idx = self.config.leg_joint2motor_idx
        if self.lowstate_count > 0:
            for i in range(self.config.num_actions):
                self.transition2stand_init_dof_pos[i] = self.low_state.motor_state[dof_idx[i]].q
        else:
            self.transition2stand_init_dof_pos[:] = self.config.sit_angles
            print("Warning: no lowstate received; stand transition starts from sit_angles.")
        self.transition2stand_step = 0
        self.state = "stand"

    def enter_ctrl(self):
        if self.state != "stand":
            return
        if self.lowstate_count == 0:
            print("Waiting for lowstate before ctrl; keep standing command.")
            return

        print("Entering control state.")
        self.state = "ctrl"

    def update_state_machine(self):
        if not self.config.auto_start:
            return

        if self.auto_timer == self.config.auto_damping_step and self.state == "zero_torque":
            print("\n>>> Auto flow: Damping <<<")
            self.state = "damping"

        if self.auto_timer == self.config.auto_sit_step:
            print("\n>>> Auto flow: Sit <<<")
            self.start_sit()

        if self.auto_timer == self.config.auto_stand_step:
            print("\n>>> Auto flow: Stand <<<")
            self.start_stand()

        if self.auto_timer == self.config.auto_ctrl_step:
            print("\n>>> Auto flow: Ctrl <<<")
            self.enter_ctrl()

    def main_control_step(self):
        self.auto_timer += 1

        if self.control_step_count == 50:
            lowstate_age = None
            if self.last_lowstate_time is not None:
                lowstate_age = time.time() - self.last_lowstate_time
            print(
                f"Current State: {self.state} | "
                f"lowstate_rx={self.lowstate_count} | "
                f"lowstate_age={lowstate_age}"
            )
            self.control_step_count = 0

        self.update_state_machine()

        locker.acquire()
        if self.state == "zero_torque":
            self.zero_torque_state()
        elif self.state == "damping":
            self.damping_state()
        elif self.state == "sit":
            self.move_to_sit_pos()
        elif self.state == "stand":
            self.move_to_stand_pos()
        elif self.state == "ctrl":
            self.calculate()
        locker.release()

        self.control_step_count += 1

    def _policy_forward(self, obs_tensor):
        with torch.no_grad():
            if self.config.policy_type == "lstm":
                out = self.policy(obs_tensor, self.hidden_state, self.cell_state)
                if not isinstance(out, tuple) or len(out) != 3:
                    raise RuntimeError(
                        "policy_type=lstm expects exported PolicyExporterLSTM: "
                        "forward(obs, hidden_state, cell_state) -> action, h, c"
                    )
                action, self.hidden_state, self.cell_state = out
                return action
            return self.policy(obs_tensor)

    def calculate(self):
        dof_idx = self.config.leg_joint2motor_idx
        for i in range(self.config.num_actions):
            self.qj[i] = self.low_state.motor_state[dof_idx[i]].q
            self.dqj[i] = self.low_state.motor_state[dof_idx[i]].dq

        quat = self.low_state.imu_state.quaternion
        ang_vel = np.array(self.low_state.imu_state.gyroscope, dtype=np.float32)
        self.euler = self.low_state.imu_state.rpy

        gravity_orientation = get_gravity_orientation(quat).astype(np.float32)
        qj_obs = (self.qj - self.config.default_angles) * self.config.dof_pos_scale
        dqj_obs = self.dqj * self.config.dof_vel_scale
        ang_vel = ang_vel * self.config.ang_vel_scale

        self.phase = (self.auto_timer * self.config.control_dt) % self.config.gait_period
        self.phase = self.phase / self.config.gait_period
        sin_phase = np.sin(2.0 * np.pi * self.phase)
        cos_phase = np.cos(2.0 * np.pi * self.phase)

        # Matches legged_gym.envs.h1.h1.H1Robot.compute_observations():
        # [ang_vel(3), projected_gravity(3), command(3), dof_pos(10),
        #  dof_vel(10), last_action(10), sin_phase(1), cos_phase(1)].
        obs = np.zeros(self.config.num_single_obs, dtype=np.float32)
        obs[0:3] = ang_vel
        obs[3:6] = gravity_orientation
        obs[6:9] = self.config.auto_cmd * self.config.cmd_scale
        obs[9:19] = qj_obs
        obs[19:29] = dqj_obs
        obs[29:39] = self.action
        obs[39] = sin_phase
        obs[40] = cos_phase

        obs = np.clip(obs, -self.config.clip_observations, self.config.clip_observations)
        cur_obs_tensor = torch.from_numpy(obs).float().unsqueeze(0)
        self.action = self._policy_forward(cur_obs_tensor).detach().cpu().numpy().squeeze()
        self.action = np.clip(self.action, -self.config.clip_actions, self.config.clip_actions)

        self.ctrl_debug_count += 1
        if self.ctrl_debug_count % self.config.debug_interval == 0:
            np.set_printoptions(precision=4, suppress=True)
            print("\n" + "=" * 60)
            print("H1 obs check")
            print(f"ang_vel(0:3):     {obs[0:3]}")
            print(f"gravity(3:6):     {obs[3:6]}")
            print(f"command(6:9):     {obs[6:9]}")
            print(f"dof_pos(9:19):    {obs[9:19]}")
            print(f"dof_vel(19:29):   {obs[19:29]}")
            print(f"action(29:39):    {obs[29:39]}")
            print(f"phase sin/cos:    {obs[39:41]}")
            print(f"target_q:         {self.config.default_angles + self.action * self.config.action_scale}")
            print("=" * 60 + "\n")

        target_dof_pos = self.config.default_angles + self.action * self.config.action_scale
        self._set_leg_command(target_dof_pos, self.config.ctrl_kp, self.config.ctrl_kd)
