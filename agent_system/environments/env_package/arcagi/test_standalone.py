#!/usr/bin/env python3
"""
Standalone test of ARCEnv with minimal dependencies.
"""

import os
import re
import json
import requests
import numpy as np
from PIL import Image, ImageDraw

# Simple test without full environment setup
def test_arc_api():
    print("=== Testing ARC-AGI-3 API Connection ===")
    
    # Get API key
    api_key = os.getenv("ARC_API_KEY")
    if not api_key:
        print("ERROR: ARC_API_KEY not set!")
        return
    
    print(f"API Key: {api_key[:10]}...")
    
    # Setup
    root_url = "https://three.arcprize.org"
    headers = {
        "X-API-Key": api_key,
        "Accept": "application/json",
        "Content-Type": "application/json"
    }
    
    session = requests.Session()
    session.headers.update(headers)
    
    # 1. Get games
    print("\n1. Getting available games...")
    r = session.get(f"{root_url}/api/games", timeout=10)
    print(f"   Status: {r.status_code}")
    
    if r.status_code == 200:
        games = r.json()
        print(f"   Found {len(games)} games")
        print(f"   First few: {[g['game_id'] for g in games[:5]]}")
        
        # Find lp85
        lp85_games = [g['game_id'] for g in games if g['game_id'].startswith('lp85')]
        if lp85_games:
            selected_game = lp85_games[0]
            print(f"   Selected: {selected_game}")
        else:
            print("   ERROR: No lp85 game found!")
            return
    else:
        print(f"   ERROR: {r.text}")
        return
    
    # 2. Open scorecard
    print("\n2. Opening scorecard...")
    r = session.post(
        f"{root_url}/api/scorecard/open",
        json={"tags": ["test", "standalone"]},
        timeout=10
    )
    print(f"   Status: {r.status_code}")
    
    if r.status_code == 200:
        card_id = r.json()["card_id"]
        print(f"   Card ID: {card_id}")
    else:
        print(f"   ERROR: {r.text}")
        return
    
    # 3. Reset game
    print("\n3. Resetting game...")
    reset_data = {
        "game_id": selected_game,
        "card_id": card_id
    }
    print(f"   Request data: {reset_data}")
    
    r = session.post(
        f"{root_url}/api/cmd/RESET",
        json=reset_data,
        timeout=10
    )
    print(f"   Status: {r.status_code}")
    
    if r.status_code == 200:
        frame = r.json()
        print(f"   Response keys: {list(frame.keys())}")
        print(f"   State: {frame.get('state', 'N/A')}")
        print(f"   Score: {frame.get('score', 'N/A')}")
        print(f"   GUID: {frame.get('guid', 'N/A')}")
        
        if 'frame' in frame:
            grid = frame['frame']
            if isinstance(grid, list) and len(grid) > 0:
                print(f"   Grid shape: {len(grid)}x{len(grid[0]) if grid[0] else 0}")
            else:
                print(f"   Grid type: {type(grid)}")
        
        guid = frame.get('guid')
    else:
        print(f"   ERROR: {r.text}")
        return
    
    # 4. Take an action
    print("\n4. Taking ACTION1...")
    action_data = {
        "game_id": selected_game,
        "card_id": card_id,
        "guid": guid
    }
    
    r = session.post(
        f"{root_url}/api/cmd/ACTION1",
        json=action_data,
        timeout=10
    )
    print(f"   Status: {r.status_code}")
    
    if r.status_code == 200:
        frame = r.json()
        print(f"   State: {frame.get('state', 'N/A')}")
        print(f"   Score: {frame.get('score', 'N/A')}")
    else:
        print(f"   ERROR: {r.text}")
    
    # 5. Click action
    print("\n5. Taking ACTION6 (click)...")
    action_data = {
        "game_id": selected_game,
        "card_id": card_id,
        "guid": guid,
        "x": 4,
        "y": 32
    }
    
    r = session.post(
        f"{root_url}/api/cmd/ACTION6",
        json=action_data,
        timeout=10
    )
    print(f"   Status: {r.status_code}")
    
    if r.status_code == 200:
        frame = r.json()
        print(f"   State: {frame.get('state', 'N/A')}")
        print(f"   Score: {frame.get('score', 'N/A')}")
    else:
        print(f"   ERROR: {r.text}")
    
    # Close scorecard
    print("\n6. Closing scorecard...")
    r = session.post(
        f"{root_url}/api/scorecard/close",
        json={"card_id": card_id},
        timeout=10
    )
    print(f"   Status: {r.status_code}")
    
    print("\n=== Test Complete ===")
    print(f"View scorecard at: {root_url}/scorecards/{card_id}")


if __name__ == "__main__":
    test_arc_api()
