"""Keep PPO and the CAD bindings in different interpreters, as in the desktop."""

from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(find_spec("stable_baselines3") is None, reason="install requirements-rl.txt")
def test_ppo_integration():
    # Loading the native CAD bindings and optimizing a PyTorch model in one
    # interpreter causes nanobind lifetime warnings during interpreter shutdown.
    checks = Path(__file__).with_name("ppo_checks.py")
    subprocess.run([sys.executable, "-m", "pytest", "-q", str(checks)], check=True, timeout=120)
