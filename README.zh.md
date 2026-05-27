# H1 Python 部署

这是根据 `/home/syh/go2_deploy_python` 改出来的 H1 专用部署目录。

## 改动点

- 使用 H1 一代的 20 电机 low-level DDS 消息。
- 只控制训练里使用的 10 个腿部关节。
- 观测严格对齐 `legged_gym/envs/h1/h1.py` 里的 41 维 actor obs。
- 支持 `PolicyExporterLSTM` 导出的 recurrent policy。
- 不修改原来的 `/home/syh/go2_deploy_python`。

## 关节顺序

策略里的关节顺序是：

```text
left_hip_yaw, left_hip_roll, left_hip_pitch, left_knee, left_ankle,
right_hip_yaw, right_hip_roll, right_hip_pitch, right_knee, right_ankle
```

对应 H1 电机索引在 `configs/h1.yaml`：

```text
[7, 3, 4, 5, 10, 8, 0, 1, 2, 11]
```

## 导出策略

当前 H1 训练配置使用 `ActorCriticRecurrent`，部署前先导出 LSTM JIT：

```bash
cd /home/syh/h1_deploy_python
SIMULATOR=genesis python tools/export_h1_lstm_policy.py \
  --load-run May27_18-40-05_ \
  --ckpt -1 \
  --output ./models/h1_policy_lstm.pt
```

`--load-run` 和 `--ckpt` 按你要部署的 checkpoint 修改。

## 运行

仿真 / DDS loopback：

```bash
cd /home/syh/h1_deploy_python
python deploy.py --config h1.yaml --interface lo --domain 1
```

真实机器人网口：

```bash
python deploy.py --config h1.yaml --interface <your_ethernet> --domain 0
```

上真机前先检查 `configs/h1.yaml`，特别是 `ctrl_kp`、`ctrl_kd`、
`sit_angles`、`auto_cmd` 和 `auto_start`。
