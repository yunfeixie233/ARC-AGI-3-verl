import os
import re
import json
import base64
import requests
import numpy as np
from PIL import Image, ImageDraw
from io import BytesIO
from typing import List, Tuple, Dict, Any, Optional
import gym
import ray
from agent_system.environments.env_package.sokoban.sokoban.base import BaseDiscreteActionEnv
from dataclasses import dataclass, field

import dotenv

dotenv.load_dotenv()


@dataclass
class ARCFrameData:
    """Simplified FrameData for ARC environment following the original pattern."""
    game_id: str = ""
    frame: List[List[int]] = field(default_factory=list)  # 2D grid
    state: str = "NOT_PLAYED"
    score: int = 0
    guid: Optional[str] = None
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ARCFrameData':
        """Create FrameData from API response dict."""
        return cls(
            game_id=data["game_id"],
            frame=data["frame"],
            state=data["state"],
            score=data["score"],
            guid=data["guid"]
        )


class ARCEnv(BaseDiscreteActionEnv):
    """
    ARC-AGI-3 Environment wrapped in a gym-style interface.
    Communicates with the ARC-AGI-3 API server.
    
    Note: This environment is configured to only support ACTION6 (click) actions
    during normal gameplay. RESET is handled internally during environment reset.
    """
    
    # Grid value to visual representation mapping (no emojis)
    GRID_LOOKUP = {
        0: "  0 ",   # White
        1: "  1 ",   # Light Gray
        2: "  2 ",   # Gray
        3: "  3 ",   # Dark Gray
        4: "  4 ",   # Very Dark Gray
        5: "  5 ",   # Black
        6: "  6 ",   # Pink/Magenta
        7: "  7 ",   # Light Pink
        8: "  8 ",   # Red
        9: "  9 ",   # Blue
        10: " 10 ",  # Light Blue
        11: " 11 ",  # Yellow
        12: " 12 ",  # Orange
        13: " 13 ",  # Dark Red/Brown
        14: " 14 ",  # Green
        15: " 15 ",  # Purple
    }
    
    ACTION_LOOKUP = {
        0: "RESET",    # Internal use only - handled during reset
        1: "ACTION1",  # Not used in current implementation
        2: "ACTION2",  # Not used in current implementation
        3: "ACTION3",  # Not used in current implementation
        4: "ACTION4",  # Not used in current implementation
        5: "ACTION5",  # Not used in current implementation
        6: "ACTION6",  # Click (requires x, y) - PRIMARY ACTION
    }
    
    INVALID_ACTION = -1
    PENALTY_FOR_INVALID = 0  # No penalty for now as requested
    
    def __init__(self, mode='both', game_id=None, api_key=None, root_url=None, **kwargs):
        """
        Initialize ARC-AGI environment.
        
        Args:
            mode: 'rgb_array', 'grid', 'both', 'list', 'state'
            game_id: Specific game to play (e.g., 'lp85')
            api_key: API key for authentication
            root_url: API endpoint URL
        """
        BaseDiscreteActionEnv.__init__(self)
        
        self.mode = mode
        self.game_id = game_id if game_id is not None else "lp85-d265526edbaa"
        self.api_key = api_key or os.getenv("ARC_API_KEY")
        # Use production server as default, like in the official docs

        root_url = "https://three.arcprize.org"
        self.root_url = root_url
        
        
        # Initialize API session
        self.session = requests.Session()
        self.session.headers.update({
            "X-API-Key": self.api_key,
            "Accept": "application/json",
            "Content-Type": "application/json"
        })
        
        # Game state
        self.current_guid = None
        self.current_frame = None
        self.card_id = None
        self.available_games = []
        
        # Action space (0-6 for RESET and ACTION1-6)
        self.ACTION_SPACE = gym.spaces.Discrete(7, start=0)
        
        # Check server connectivity and get available games
        self._check_server_connection()
        self._fetch_available_games()
    
    def _check_server_connection(self):
        """Check if the ARC-AGI server is accessible."""
        r = self.session.get(f"{self.root_url}/api/games", timeout=5)
        if r.status_code != 200:
            raise RuntimeError(f"Failed to connect to ARC-AGI server: {r.status_code} - {r.text}")
        return r.status_code == 200
    
    def _fetch_available_games(self):
        """Fetch list of available games from API."""
        r = self.session.get(f"{self.root_url}/api/games", timeout=10)
        if r.status_code != 200:
            raise RuntimeError(f"Failed to fetch available games: {r.status_code} - {r.text}")
        games_data = r.json()
        self.available_games = [g["game_id"] for g in games_data]
    
    def reset(self, seed=None):
        """Reset the environment by starting a new game session."""

        
        # Open scorecard
        self.card_id = self._open_scorecard()
        
        # Reset game
        reset_data = {
            "game_id": self.game_id,
            "card_id": self.card_id
        }
        
        response = self.session.post(
            f"{self.root_url}/api/cmd/RESET",
            json=reset_data,
            timeout=10
        )
        
        if response.status_code != 200:
            raise RuntimeError(f"RESET failed: {response.status_code} - {response.text}")
        
        response_data = response.json()
        # print(f"DEBUG: RESET response: {response_data}")
        # print(f"DEBUG: RESET response data keys: {response_data.keys()}")
        # Use FrameData pattern like the original agent code
        frame = ARCFrameData.from_dict(response_data)
        
        # Only update guid if it exists (following original append_frame pattern)
        if frame.guid:
            self.current_guid = frame.guid
        
        # Store the raw response data for compatibility
        self.current_frame = response_data
        
        obs = self.render(self.mode)
        info = {
            "game_id": self.game_id,
            "guid": self.current_guid,
            "score": frame.score,
            "state": frame.state,
            "won": frame.state == "WIN"
        }
        
        return obs, info
    
    def _open_scorecard(self):
        """Open a new scorecard session."""
        json_data = {"tags": ["arcenv", "test"]}
        
        r = self.session.post(
            f"{self.root_url}/api/scorecard/open",
            json=json_data,
            timeout=10
        )
        
        if r.status_code != 200:
            raise RuntimeError(f"Failed to open scorecard: {r.status_code} - {r.text}")
        
        response_data = r.json()
        return response_data["card_id"]
    
    def step(self, action: int, action_data: Optional[Dict[str, Any]] = None):
        """Execute an action in the environment.
        
        Args:
            action: Action ID (0-6)
            action_data: Optional dict with additional data (e.g., {'x': 10, 'y': 20} for ACTION6)
        """
        # Check for invalid action
        if action not in self.ACTION_LOOKUP:
            raise ValueError(f"Invalid action: {action}")
        
        action_name = self.ACTION_LOOKUP[action]
        
        # Build request data
        request_data = {
            "game_id": self.current_frame["game_id"],
            "card_id": self.card_id,
            "guid": self.current_guid
        }
        
        # Add any additional action data (e.g., x,y for ACTION6)
        if action_data:
            request_data.update(action_data)
        
        # Execute action
        response = self.session.post(
            f"{self.root_url}/api/cmd/{action_name}",
            json=request_data,
            timeout=10
        )
        
        # Check for errors
        if response.status_code != 200:
            raise RuntimeError(f"Action {action_name} failed: {response.status_code} - {response.text}")
        
        response_data = response.json()
        
        # Get previous score before updating
        prev_frame = ARCFrameData.from_dict(self.current_frame)
        prev_score = prev_frame.score
        
        # Update state using FrameData pattern
        # Use FrameData pattern like the original agent code
        frame = ARCFrameData.from_dict(response_data)
        
        # Only update guid if it exists (following original append_frame pattern)
        if frame.guid:
            self.current_guid = frame.guid
        
        # Store the raw response data for compatibility
        self.current_frame = response_data
        
        # Calculate reward based on score increase
        reward = frame.score - prev_score
        
        # Check if done
        done = frame.state in ["WIN", "GAME_OVER"]
        
        # Get observation
        obs = self.render(self.mode)
        
        # Build info
        info = {
            "action_is_effective": True,
            "won": frame.state == "WIN",
            "is_action_valid": True,
            "score": frame.score,
            "state": frame.state,
            "score_change": frame.score - prev_score
        }
        
        return obs, reward, done, info
    
    def render(self, mode=None):
        """Render the current state in the specified mode."""
        if mode is None:
            mode = self.mode
        
        
        if mode == 'rgb_array':
            # Return image as numpy array
            return self._get_image_array()
        
        elif mode == 'grid':
            # Return raw grid data
            return np.array(self.current_frame["frame"])
        
        elif mode == 'both':
            # Return both image and grid
            return {
                'image': self._get_image_array(),
                'grid': np.array(self.current_frame["frame"])
            }
        
        elif mode == 'list':
            # Return grid as list of strings
            grid = self.current_frame["frame"]
            # Take first frame if 3D
            if len(grid) > 0 and isinstance(grid[0][0], list):
                grid = grid[0]
            return [" ".join(self.GRID_LOOKUP[cell] for cell in row) for row in grid]
        
        elif mode == 'state':
            # Return processed grid
            grid = self.current_frame["frame"]
            # Take first frame if 3D
            if len(grid) > 0 and isinstance(grid[0][0], list):
                grid = grid[0]
            return np.array(grid)
        
    
    def _get_image_array(self, cell_size=16):
        """Generate PIL image following generate_grid_image_with_zone pattern."""
        grid = self.current_frame["frame"]
        
        # Take first frame if 3D
        if len(grid) > 0 and isinstance(grid[0][0], list):
            grid = grid[0]
        
        height = len(grid)
        width = len(grid[0])
        
        # Create image - following generate_grid_image_with_zone exactly
        img = Image.new("RGB", (width * cell_size, height * cell_size), color="white")
        draw = ImageDraw.Draw(img)
        
        # Color mapping for grid cells - exact same as generate_grid_image_with_zone
        key_colors = {
            0: "#FFFFFF",
            1: "#CCCCCC",
            2: "#999999",
            3: "#666666",
            4: "#333333",
            5: "#000000",
            6: "#E53AA3",
            7: "#FF7BCC",
            8: "#F93C31",
            9: "#1E93FF",
            10: "#88D8F1",
            11: "#FFDC00",
            12: "#FF851B",
            13: "#921231",
            14: "#4FCC30",
            15: "#A356D6",
        }
        
        # Draw grid cells - exact same logic as generate_grid_image_with_zone
        for y in range(height):
            for x in range(width):
                color = key_colors[grid[y][x]]
                
                # Draw cell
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
        
        return np.array(img)
    
    def success(self):
        """Check if the game is won."""
        frame = ARCFrameData.from_dict(self.current_frame)
        return frame.state == "WIN"
    
    def finished(self):
        """Check if the game is finished."""
        frame = ARCFrameData.from_dict(self.current_frame)
        return frame.state in ["WIN", "GAME_OVER"]
    
    def copy(self):
        """Create a copy of the environment (not fully supported for API-based env)."""
        raise NotImplementedError("Copying API-based environment is not supported")
    
    def close(self):
        """Close the environment and clean up resources."""
        self.session.close()


class ARCWorker:
    """
    Ray remote actor for individual ARC environment instance.
    """
    
    def __init__(self, mode, env_kwargs):
        """Initialize the ARC environment in this worker"""
        self.env = ARCEnv(mode, **env_kwargs)
        self.initial_reset_done = False
    
    def step(self, action, action_data=None):
        """Execute a step in the environment"""
        obs, reward, done, info = self.env.step(action, action_data)
        return obs, reward, done, info
    
    def reset(self, seed_for_reset):
        """Reset the environment with given seed"""
        # ARC environment doesn't use seed in reset, but we keep the interface
        obs, info = self.env.reset(seed=seed_for_reset)
        self.initial_reset_done = True
        return obs, info
    
    def render(self, mode_for_render):
        """Render the environment"""
        return self.env.render(mode=mode_for_render)


class ARCMultiProcessEnv(gym.Env):
    """
    Ray-based parallel environment wrapper for ARC-AGI.
    """
    
    def __init__(self,
                 seed=0,
                 env_num=1,
                 group_n=1,
                 mode='both',
                 resources_per_worker={"num_cpus": 0.1},
                 is_train=True,
                 env_kwargs=None):
        """
        - env_num: Number of different environments
        - group_n: Number of same environments in each group (for GRPO and GiGPO)
        - env_kwargs: Dictionary of parameters for initializing ARCEnv
        - seed: Random seed for reproducibility
        """
        super().__init__()
        
        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init()
        
        self.is_train = is_train
        self.group_n = group_n
        self.env_num = env_num
        self.num_processes = env_num * group_n
        self.mode = mode
        np.random.seed(seed)
        
        if env_kwargs is None:
            env_kwargs = {}
        

        
        # Create Ray remote actors
        env_worker = ray.remote(**resources_per_worker)(ARCWorker)
        self.workers = []
        for i in range(self.num_processes):
            worker = env_worker.remote(self.mode, env_kwargs)
            self.workers.append(worker)
    
    def step(self, actions, action_data_list):
        """
        Perform step in parallel.
        :param actions: list[int], length must match self.num_processes
        :param action_data_list: list[dict], optional data for ACTION6
        :return:
            obs_list, reward_list, done_list, info_list
        """
        assert len(actions) == self.num_processes
        
        # Send step commands to all workers
        futures = []
        for i, (worker, action) in enumerate(zip(self.workers, actions)):
            # Get action data for this worker (if any)
            action_data = action_data_list[i] 
            
            future = worker.step.remote(action, action_data)
            futures.append(future)
        
        # Collect results
        results = ray.get(futures)
        obs_list, reward_list, done_list, info_list = [], [], [], []
        for obs, reward, done, info in results:
            obs_list.append(obs)
            reward_list.append(reward)
            done_list.append(done)
            info_list.append(info)
        
        return obs_list, reward_list, done_list, info_list
    
    def reset(self):
        """
        Perform reset in parallel.
        :return: obs_list and info_list
        """
        # Generate seeds (not used by ARC but kept for interface compatibility)
        if self.is_train:
            seeds = np.random.randint(0, 2**16 - 1, size=self.env_num)
        else:
            seeds = np.random.randint(2**16, 2**32 - 1, size=self.env_num)
        
        # Repeat seeds for each group
        seeds = np.repeat(seeds, self.group_n)
        seeds = seeds.tolist()
        
        # Send reset commands to all workers
        futures = []
        for i, worker in enumerate(self.workers):
            future = worker.reset.remote(seeds[i])
            futures.append(future)
        
        # Collect results
        results = ray.get(futures)
        obs_list = []
        info_list = []
        for obs, info in results:
            obs_list.append(obs)
            info_list.append(info)
        return obs_list, info_list
    
    def render(self, mode='both', env_idx=None):
        """
        Request rendering from Ray actor environments.
        """
        if env_idx is not None:
            future = self.workers[env_idx].render.remote(mode)
            return ray.get(future)
        else:
            futures = []
            for worker in self.workers:
                future = worker.render.remote(mode)
                futures.append(future)
            results = ray.get(futures)
            return results
    
    def close(self):
        """Close all Ray actors"""
        for worker in self.workers:
            ray.kill(worker)
    
    def __del__(self):
        self.close()


def arc_agi_projection(text_actions: List[str]) -> Tuple[List[int], List[bool], List[Optional[Dict[str, Any]]]]:
    """
    Convert text actions to ARC-AGI action format.
    Only supports coordinate format for ACTION6 (click).
    
    Supports multiple coordinate formats:
    - <answer>(x, y)</answer>
    - (x, y)
    - [x, y]
    
    Returns:
        actions: List of action integers (6 for valid coordinates)
        valids: List of validity flags
        action_data: List of action data (dict with x,y for ACTION6)
    """
    actions = []
    valids = []
    action_data = []
    
    for text in text_actions:
        # Extract content from <answer> tags first
        answer_match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
        if answer_match:
            action_text = answer_match.group(1).strip()
        else:
            # If no answer tags found, try to parse the whole text
            action_text = text.strip()
        
        # Try multiple coordinate formats:
        # 1. Parentheses: (x, y)
        # 2. Brackets: [x, y]
        coord_match = re.search(r'[\(\[]\s*(\d+)\s*,\s*(\d+)\s*[\)\]]', action_text)
        
        if coord_match:
            x, y = int(coord_match.group(1)), int(coord_match.group(2))
            x = min(x, 63)
            y = min(y, 63)
            actions.append(6)  # ACTION6
            valids.append(True)
            action_data.append({'x': x, 'y': y})
        else:
            # Invalid format - raise error immediately
            raise ValueError(f"Invalid action format: '{action_text}'. Expected coordinate format like '(x, y)' or '[x, y]'.")
    
    return actions, valids, action_data


def build_arc_envs(seed=0, env_num=1, group_n=1, mode='both', 
                   resources_per_worker={"num_cpus": 0.1},
                   is_train=True, env_kwargs=None):
    """
    Build ARC-AGI environments with multi-process support.
    """
    return ARCMultiProcessEnv(seed, env_num, group_n, mode, 
                             resources_per_worker, is_train, env_kwargs)
