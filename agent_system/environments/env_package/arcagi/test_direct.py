#!/usr/bin/env python3
"""
Direct test of ARCEnv without import path issues.
Run this from the arcagi directory: python test_direct.py
"""

import os
import sys
sys.path.insert(0, '.')

from envs import ARCEnv, arc_agi_projection

# Ensure API key is set
api_key = os.getenv("ARC_API_KEY")
if not api_key:
    print("ERROR: ARC_API_KEY environment variable not set!")
    print("Please set your API key: export ARC_API_KEY=your_key_here")
    sys.exit(1)

print("=== Direct ARCEnv Test ===")
print(f"API Key: {api_key[:10]}..." if len(api_key) > 10 else api_key)

# Create environment
print("\nCreating environment...")
env = ARCEnv(mode='both', game_id='lp85')

print(f"Connected to: {env.root_url}")
print(f"Available games: {len(env.available_games)}")
if env.available_games:
    print("Games:", env.available_games[:3], "...")

# Reset
print("\nResetting game...")
obs, info = env.reset()

print("Reset successful!")
print(f"Game: {info['game_id']}")
print(f"State: {info['state']}")
print(f"Score: {info['score']}")
print(f"Grid shape: {obs['grid'].shape}")

# Test a simple action
print("\nTesting ACTION1...")
obs, reward, done, info = env.step(1)  # ACTION1

print(f"Action result:")
print(f"  State: {info['state']}")
print(f"  Score: {info['score']}")
print(f"  Done: {done}")

# Test click action
print("\nTesting click at (4, 32)...")
env.set_pending_action_data({'x': 4, 'y': 32})
obs, reward, done, info = env.step(6)  # ACTION6

print(f"Click result:")
print(f"  State: {info['state']}")
print(f"  Score: {info['score']}")
print(f"  Done: {done}")

env.close()
print("\n=== Test Complete ===")
