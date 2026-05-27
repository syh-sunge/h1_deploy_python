import argparse
import os
import sys
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--legged-gym-root", default="/home/syh/LeggedGym-Ex")
    parser.add_argument("--load-run", required=True, help="Run folder under logs/h1, e.g. May27_18-40-05_")
    parser.add_argument("--ckpt", type=int, default=-1, help="-1 exports the latest checkpoint")
    parser.add_argument("--output", default="./models/h1_policy_lstm.pt")
    parser.add_argument("--cpu", action="store_true", default=True)
    args = parser.parse_args()

    sys.path.insert(0, args.legged_gym_root)

    from legged_gym import LEGGED_GYM_ROOT_DIR, SIMULATOR
    if SIMULATOR == "genesis":
        from legged_gym import gs

        gs.init(backend=gs.cpu, logging_level="warning")
    from legged_gym.envs import task_registry
    from legged_gym.utils.helpers import PolicyExporterLSTM

    task_args = SimpleNamespace(
        num_envs=1,
        debug=False,
        motion_file=None,
        num_student=None,
        max_iterations=None,
        resume=True,
        sync_wandb=False,
        ckpt=args.ckpt,
        load_run=args.load_run,
        distill=False,
        teacher_model_path=None,
        cpu=True,
        headless=True,
    )

    env_cfg, train_cfg = task_registry.get_cfgs(name="h1")
    env_cfg.env.num_envs = 1
    train_cfg.runner.resume = True
    train_cfg.runner.load_run = args.load_run
    train_cfg.runner.checkpoint = args.ckpt

    env, _ = task_registry.make_env(name="h1", args=task_args, env_cfg=env_cfg)
    runner, _ = task_registry.make_alg_runner(
        env=env,
        name="h1",
        args=task_args,
        train_cfg=train_cfg,
        log_root=os.path.join(LEGGED_GYM_ROOT_DIR, "logs", "h1"),
    )

    output_dir = os.path.dirname(os.path.abspath(args.output))
    exporter = PolicyExporterLSTM(runner.alg.actor_critic)
    exporter.export(output_dir)

    exported = os.path.join(output_dir, "policy_lstm_1.pt")
    if os.path.abspath(exported) != os.path.abspath(args.output):
        os.replace(exported, args.output)
    print(f"Exported H1 LSTM policy to: {args.output}")


if __name__ == "__main__":
    main()
