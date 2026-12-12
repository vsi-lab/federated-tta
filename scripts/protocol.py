"""Shared local-training controls for the three CIFAR-10 runners."""
import argparse
import math
import tempfile
from pathlib import Path


def options(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.01, help="Local SGD learning rate")
    parser.add_argument("--rounds", type=int, default=50)
    args = parser.parse_args(argv)
    if min(args.rounds, args.local_epochs) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("rounds, local epochs and learning rate must be positive and finite")
    return args


def new_run(method):
    Path("runs").mkdir(exist_ok=True)
    return tempfile.mkdtemp(prefix=method + "-", dir="runs")
