# H1 Deploy Python

This is an H1-only deployment copy based on `/home/syh/go2_deploy_python`.

## What Changed

- Uses H1 motor mapping for the 10 leg joints trained in `legged_gym/envs/h1`.
- Builds the 41-dim observation used by `H1Robot.compute_observations`.
- Supports exported recurrent policy modules from `PolicyExporterLSTM`.
- Keeps the original Go2 deployment directory untouched.

## Joint Order

The policy joint order is:

```text
left_hip_yaw, left_hip_roll, left_hip_pitch, left_knee, left_ankle,
right_hip_yaw, right_hip_roll, right_hip_pitch, right_knee, right_ankle
```

The H1 motor indices are configured in `configs/h1.yaml`:

```text
[7, 3, 4, 5, 10, 8, 0, 1, 2, 11]
```

## Export Policy

For the current H1 config, the policy is recurrent. Export an LSTM JIT policy first:

```bash
cd /home/syh/h1_deploy_python
SIMULATOR=genesis python tools/export_h1_lstm_policy.py \
  --load-run May27_18-40-05_ \
  --ckpt -1 \
  --output ./models/h1_policy_lstm.pt
```

Change `--load-run` and `--ckpt` to the run/checkpoint you want.

## Run

Simulation/DDS loopback:

```bash
cd /home/syh/h1_deploy_python
python deploy.py --config h1.yaml --interface lo --domain 1
```

Robot/network interface:

```bash
python deploy.py --config h1.yaml --interface <your_ethernet> --domain 0
```

Review `configs/h1.yaml` before hardware use, especially `ctrl_kp`, `ctrl_kd`,
`sit_angles`, `auto_cmd`, and `auto_start`.
