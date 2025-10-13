#!/usr/bin/env python3
"""
Simple runner script to test ARCEnv with proper Python path setup.
Run from the arcagi directory:
    python run_test.py
"""

import sys
import os

# Add parent directories to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
env_package_dir = os.path.dirname(current_dir)
environments_dir = os.path.dirname(env_package_dir)
agent_system_dir = os.path.dirname(environments_dir)
project_root = os.path.dirname(agent_system_dir)

sys.path.insert(0, project_root)

# Now import and run the test
from agent_system.environments.env_package.arcagi.test_arcenv import main

if __name__ == "__main__":
    main()
