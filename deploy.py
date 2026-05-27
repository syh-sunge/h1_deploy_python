import argparse
import time

from controller import H1Controller
from config import Config
from unitree_sdk2py.core.channel import ChannelFactoryInitialize


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interface", "-i", type=str, default=None, help="network interface")
    parser.add_argument("--domain", type=int, default=None, help="DDS domain id")
    parser.add_argument("--config", type=str, default="h1.yaml", help="config file name in configs")
    args = parser.parse_args()

    config_path = f"./configs/{args.config}"
    config = Config(config_path)

    if args.interface is None:
        args.interface = "lo"
    domain_id = 1 if args.domain is None else args.domain
    print(f"DDS init: domain={domain_id}, interface={args.interface}")
    ChannelFactoryInitialize(domain_id, args.interface)

    controller = H1Controller(config, args.interface)

    while True:
        time.sleep(1)
