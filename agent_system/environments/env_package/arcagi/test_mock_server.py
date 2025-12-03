#!/usr/bin/env python3
"""
Mock test that doesn't require a real ARC-AGI server.
This tests the ARCEnv functionality without needing API connectivity.
"""

import os
import sys
import numpy as np
from PIL import Image

# Add project root to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
env_package_dir = os.path.dirname(current_dir)
environments_dir = os.path.dirname(env_package_dir)
agent_system_dir = os.path.dirname(environments_dir)
project_root = os.path.dirname(agent_system_dir)
sys.path.insert(0, project_root)

# Import the projection function directly 
sys.path.insert(0, current_dir)
from envs import arc_agi_projection


def test_projection_function():
    """Test the text action projection function without needing server."""
    print("=== Testing ARC-AGI Text Action Projection ===")
    
    test_cases = [
        "click at (4, 32)",
        "click (10, 20)",
        "up",
        "down", 
        "left",
        "right",
        "space",
        "reset",
        "invalid action",
        "action1",
        "ACTION6",
    ]
    
    for test_action in test_cases:
        actions, valids, action_data, error_msgs = arc_agi_projection([test_action])
        print(f"Text: '{test_action}'")
        print(f"  -> Action: {actions[0]}, Valid: {valids[0]}, Data: {action_data[0]}")
        print()


def test_image_generation():
    """Test the image generation functionality with mock grid data."""
    print("=== Testing Grid to Image Generation ===")
    
    # Create a simple test grid
    test_grid = [
        [0, 1, 2, 3],
        [4, 5, 6, 7], 
        [8, 9, 10, 11],
        [12, 13, 14, 15]
    ]
    
    print(f"Test grid shape: {len(test_grid)} x {len(test_grid[0])}")
    print("Test grid values:")
    for row in test_grid:
        print(f"  {row}")
    
    # Test the color mapping (same as in _get_image_array)
    key_colors = {
        0: "#FFFFFF", 1: "#CCCCCC", 2: "#999999", 3: "#666666",
        4: "#333333", 5: "#000000", 6: "#E53AA3", 7: "#FF7BCC",
        8: "#F93C31", 9: "#1E93FF", 10: "#88D8F1", 11: "#FFDC00",
        12: "#FF851B", 13: "#921231", 14: "#4FCC30", 15: "#A356D6",
    }
    
    # Generate image
    from PIL import ImageDraw
    cell_size = 30
    height = len(test_grid)
    width = len(test_grid[0])
    
    img = Image.new("RGB", (width * cell_size, height * cell_size), color="white")
    draw = ImageDraw.Draw(img)
    
    for y in range(height):
        for x in range(width):
            color = key_colors.get(test_grid[y][x], "#888888")
            
            draw.rectangle(
                [
                    x * cell_size,
                    y * cell_size,
                    (x + 1) * cell_size,
                    (y + 1) * cell_size,
                ],
                fill=color,
                outline="#000000",
                width=1,
            )
    
    # Save test image
    os.makedirs("test_outputs", exist_ok=True)
    test_img_path = "test_outputs/mock_grid_test.png"
    img.save(test_img_path)
    print(f"Generated test image: {test_img_path}")
    
    # Convert to numpy array (like the real environment would)
    img_array = np.array(img)
    print(f"Image array shape: {img_array.shape}")
    print(f"Image array dtype: {img_array.dtype}")


def test_grid_lookup():
    """Test the grid text representation."""
    print("=== Testing Grid Text Representation ===")
    
    # Grid value to visual representation mapping (no emojis)
    GRID_LOOKUP = {
        0: "  0 ",   1: "  1 ",   2: "  2 ",   3: "  3 ",
        4: "  4 ",   5: "  5 ",   6: "  6 ",   7: "  7 ",
        8: "  8 ",   9: "  9 ",   10: " 10 ",  11: " 11 ",
        12: " 12 ",  13: " 13 ",  14: " 14 ",  15: " 15 ",
    }
    
    test_grid = [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8, 9, 10, 11]
    ]
    
    print("Grid as text representation:")
    for row in test_grid:
        text_row = " ".join(GRID_LOOKUP.get(cell, "?") for cell in row)
        print(f"  {text_row}")


def main():
    """Run all mock tests."""
    print("=== ARC-AGI Environment Mock Tests ===")
    print("This tests ARCEnv functionality without requiring a server connection.\n")
    
    test_projection_function()
    print("-" * 50)
    
    test_image_generation()
    print("-" * 50)
    
    test_grid_lookup()
    print("-" * 50)
    
    print("=== All Mock Tests Completed ===")
    print("\nTo test with a real server:")
    print("1. Start the ARC-AGI server (typically on http://localhost:8001)")
    print("2. Set your ARC_API_KEY environment variable")
    print("3. Run: python run_test.py")


if __name__ == "__main__":
    main()
