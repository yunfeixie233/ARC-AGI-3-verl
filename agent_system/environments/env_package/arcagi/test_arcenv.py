"""
Test script for ARCEnv - clicks at (4, 32) 5 times on game lp85 and saves images.
"""

import os
import numpy as np
from PIL import Image
from agent_system.environments.env_package.arcagi import ARCEnv, arc_agi_projection


def save_image(image_array, step_num, save_dir="test_outputs"):
    """Save numpy array as image."""
    os.makedirs(save_dir, exist_ok=True)
    
    if isinstance(image_array, dict):
        # If 'both' mode, extract image
        image_array = image_array.get('image', np.zeros((64, 64, 3), dtype=np.uint8))
    
    # Convert to PIL Image
    img = Image.fromarray(image_array.astype(np.uint8))
    
    # Save
    filename = os.path.join(save_dir, f"step_{step_num:03d}.png")
    img.save(filename)
    print(f"Saved image to {filename}")


def main():
    print("=== Testing ARCEnv ===")
    
    # Print connection info
    print(f"Connecting to ARC-AGI server...")
    

    server_url = "https://three.arcprize.org"
    
    print(f"Server URL: {server_url}")
    print(f"API Key: {'Set' if os.getenv('ARC_API_KEY') else 'NOT SET'}")
    
    # Initialize environment
    env = ARCEnv(
        mode='both',  # Get both image and grid data
        game_id='lp85-d265526edbaa',  # Exact game ID
    )
    
    print("Environment initialized successfully")
    print(f"Available games: {len(env.available_games)} games found")
    if env.available_games:
        print(f"First few games: {env.available_games[:5]}")
        print(f"Using game: lp85-d265526edbaa")
    
    # Reset environment
    print("\n1. Resetting environment...")
    obs, info = env.reset()
    print(f"Reset info: {info}")
    print(f"Initial grid shape: {obs['grid'].shape}")
    
    # Save initial state
    save_image(obs['image'], 0)
    
    # Test text action parsing
    test_actions = ["<think>Test</think><answer>(4, 32)</answer>"]
    actions, valids, action_data, error_msgs = arc_agi_projection(test_actions)
    print(f"\nParsed action: {test_actions[0]}")
    print(f"  Action ID: {actions[0]}")
    print(f"  Valid: {valids[0]}")
    print(f"  Action data: {action_data[0]}")
    
    # Perform 5 clicks at (4, 32)
    print("\n2. Performing 5 clicks at (4, 32)...")
    for i in range(5):
        print(f"\n--- Click {i+1} ---")
        
        # Set the action data for ACTION6
        if action_data[0]:
            env.set_pending_action_data(action_data[0])
        
        # Execute the action
        obs, reward, done, info = env.step(actions[0])
        
        print(f"Step info:")
        print(f"  Reward: {reward}")
        print(f"  Done: {done}")
        print(f"  Score: {info.get('score', 0)}")
        print(f"  State: {info.get('state', 'UNKNOWN')}")
        print(f"  Action valid: {info.get('is_action_valid', False)}")
        print(f"  Action effective: {info.get('action_is_effective', False)}")
        
        # Save image after each click
        save_image(obs['image'], i+1)
        
        # Check if game ended
        if done:
            print(f"\nGame ended! Final state: {info.get('state')}")
            break
    
    # Test other render modes
    print("\n3. Testing different render modes...")
    
    # Test 'list' mode
    list_obs = env.render('list')
    print("\nList mode (first 5 rows):")
    for row in list_obs[:5]:
        print(f"  {row}")
    
    # Test 'grid' mode
    grid_obs = env.render('grid')
    print(f"\nGrid mode shape: {grid_obs.shape}")
    
    # Test 'state' mode
    state_obs = env.render('state')
    print(f"State mode shape: {state_obs.shape}")
    
    # Close environment
    env.close()
    print("\n=== Test completed ===")


if __name__ == "__main__":
    main()
