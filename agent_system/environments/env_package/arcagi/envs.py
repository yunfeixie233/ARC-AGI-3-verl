import os
import re
import json
import base64
import logging
import requests
import numpy as np
from PIL import Image, ImageDraw
from io import BytesIO
from typing import List, Tuple, Dict, Any, Optional
import gym
import ray
import time
from agent_system.environments.base_env import BaseDiscreteActionEnv
from dataclasses import dataclass, field

import dotenv

logger = logging.getLogger(__name__)

dotenv.load_dotenv()

# Lazy imports for local mode
_arc_agi_imported = False
_Arcade = None
_OperationMode = None
_GameAction = None

def _ensure_arc_agi():
    global _arc_agi_imported, _Arcade, _OperationMode, _GameAction
    if not _arc_agi_imported:
        from arc_agi import Arcade, OperationMode
        from arcengine import GameAction
        _Arcade = Arcade
        _OperationMode = OperationMode
        _GameAction = GameAction
        _arc_agi_imported = True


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
            score=data.get("score", 0),
            guid=data.get("guid")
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
    
    def __init__(self, mode='both', game_id=None, api_key=None, root_url=None,
                 imitation_jsonl=None, imitation_reward=0.5, **kwargs):
        """
        Initialize ARC-AGI environment.

        Args:
            mode: 'rgb_array', 'grid', 'both', 'list', 'state'
            game_id: Specific game to play (e.g., 'lp85')
            api_key: API key for authentication
            root_url: API endpoint URL
            imitation_jsonl: Path to JSONL file with expert demonstrations (optional)
            imitation_reward: Reward value for matching expert actions (default: 0.5)
            persistence_enabled: If True, environments persist across training steps (default: False)
            enable_no_passing_penalty: If True, apply penalty when score doesn't increase (default: False)
            no_passing_penalty_value: Penalty value when score doesn't increase (default: -0.1)
            enable_no_change_penalty: If True, apply penalty when frame doesn't change (default: False)
            no_change_penalty_value: Penalty value when frame doesn't change (default: -0.1)
            use_local: If True, use local arc_agi engine instead of API (much faster)
        """
        BaseDiscreteActionEnv.__init__(self)

        self.mode = mode
        self.game_id = game_id if game_id is not None else "lp85-d265526edbaa"
        self.api_key = api_key or os.getenv("ARC_API_KEY")

        # Local mode support
        self.use_local = kwargs.get('use_local', False)
        self.local_arcade = None
        self.local_env = None

        # Persistence support
        self.persistence_enabled = kwargs.get('persistence_enabled', False)
        self.first_reset_done = False

        # No passing penalty support (when score doesn't increase)
        self.enable_no_passing_penalty = kwargs.get('enable_no_passing_penalty', False)
        self.no_passing_penalty_value = kwargs.get('no_passing_penalty_value', -0.1)

        # No change penalty support (when frame doesn't change)
        self.enable_no_change_penalty = kwargs.get('enable_no_change_penalty', False)
        self.no_change_penalty_value = kwargs.get('no_change_penalty_value', -0.1)
        # Use production server as default, like in the official docs

        root_url = "https://three.arcprize.org"
        self.root_url = root_url

        # Imitation learning parameters
        self.imitation_jsonl = imitation_jsonl
        self.imitation_reward = imitation_reward
        self.imitation_data = []

        # Load imitation data if provided
        if self.imitation_jsonl:
            self._load_imitation_data()

        # Game state
        self.current_guid = None
        self.current_frame = None
        self.card_id = None
        self.available_games = []

        # Action space (0-6 for RESET and ACTION1-6)
        self.ACTION_SPACE = gym.spaces.Discrete(7, start=0)

        if self.use_local:
            self._initialize_local_env()
        else:
            # Initialize API session
            self._initialize_session()
            # Check server connectivity and get available games
            self._check_server_connection()
            self._fetch_available_games()
    
    def _initialize_local_env(self):
        """Initialize local arc_agi engine for offline mode."""
        _ensure_arc_agi()
        # Extract game name without version suffix for arc.make()
        game_name = self.game_id.split('-')[0] if '-' in self.game_id else self.game_id
        # Try offline first (fastest, no API calls)
        self.local_arcade = _Arcade(
            operation_mode=_OperationMode.OFFLINE,
            arc_api_key=self.api_key
        )
        self.local_env = self.local_arcade.make(game_name)
        if self.local_env is None:
            # Game not cached locally yet. Use online to download, then recreate offline.
            logger.info(f"Game {game_name} not found locally, downloading via API...")
            online_arcade = _Arcade(
                operation_mode=_OperationMode.ONLINE,
                arc_api_key=self.api_key
            )
            # make() downloads the game files
            online_arcade.make(game_name)
            # Now retry offline
            self.local_arcade = _Arcade(
                operation_mode=_OperationMode.OFFLINE,
                arc_api_key=self.api_key
            )
            self.local_env = self.local_arcade.make(game_name)
            if self.local_env is None:
                raise RuntimeError(f"Failed to create local env for game: {game_name}")

    def _local_response_to_dict(self, obs):
        """Convert local FrameDataRaw to dict matching API response format."""
        # Extract frame as list of lists (API format)
        frame = obs.frame
        if frame and hasattr(frame[0], 'tolist'):
            frame = [f.tolist() for f in frame]
        elif frame and hasattr(frame[0], 'shape'):
            frame = [np.array(f).tolist() for f in frame]

        # Convert GameState enum to string
        state = str(obs.state)
        if hasattr(obs.state, 'value'):
            state = obs.state.value
        # Normalize state names
        if state == 'GameState.NOT_FINISHED':
            state = 'NOT_FINISHED'
        elif state == 'GameState.WIN':
            state = 'WIN'
        elif state == 'GameState.GAME_OVER':
            state = 'GAME_OVER'

        return {
            "game_id": obs.game_id,
            "frame": frame,
            "state": state,
            "score": getattr(obs, 'levels_completed', 0),
            "guid": obs.guid
        }

    def _load_imitation_data(self):
        """Load expert demonstrations from JSONL file."""
        import json
        
        if not os.path.exists(self.imitation_jsonl):
            raise FileNotFoundError(f"Imitation JSONL file not found: {self.imitation_jsonl}")
        
        with open(self.imitation_jsonl, 'r') as f:
            for line in f:
                entry = json.loads(line)
                data = entry['data']
                if 'frame' in data:
                    self.imitation_data.append({
                        'frame': data['frame'][0],
                        'action_input': data['action_input'],
                        'game_id': data['game_id'],
                        'score': data['score'],
                        'state': data['state']
                    })
                    

        
        print(f"Loaded {len(self.imitation_data)} expert demonstration steps from {self.imitation_jsonl}")
    
    def _check_imitation_match(self, current_frame, action, action_data):
        """
        Check if current state and action match any expert demonstration.
        
        Args:
            current_frame: Current game frame (2D grid)
            action: Action ID
            action_data: Action data dict (e.g., {'x': 10, 'y': 20} for ACTION6)
        
        Returns:
            True if there's a match, False otherwise
        """
        if not self.imitation_data or action != 6:
            return False
        
        # Extract x, y from action_data
        if not action_data or 'x' not in action_data or 'y' not in action_data:
            return False
        
        agent_x = action_data['x']
        agent_y = action_data['y']
        
        # Compare with each expert demonstration
        for expert_step in self.imitation_data:
            # Check if frames match
            expert_frame = expert_step['frame']
            
        
            # Compare frames
            if self._frames_equal(current_frame, expert_frame):
                # Frames match, now check action
                action_input = expert_step['action_input']
                
                # Check if action ID is 6
                if action_input['id'] == 6:
                    # Extract expert x, y coordinates
                    expert_data = action_input['data']
                    expert_x = expert_data['x']
                    expert_y = expert_data['y']
                    
                    # Check if coordinates are within tolerance (hardcoded as 5)
                    tolerance = 5
                    x_diff = abs(expert_x - agent_x)
                    y_diff = abs(expert_y - agent_y)
                    
                    if x_diff <= tolerance and y_diff <= tolerance:
                        return True
            
        return False
    
    def _frames_equal(self, frame1, frame2):
        """Check if two frames are equal. Raises error for malformed frames."""
        assert frame1 is not None, "frame1 is None"
        assert frame2 is not None, "frame2 is None"
        
        # Convert to numpy arrays
        arr1 = np.array(frame1) 
        arr2 = np.array(frame2) 


        
        # Frames must have same shape
        assert arr1.shape == arr2.shape, f"Frame shape mismatch: {arr1.shape} vs {arr2.shape}"
        assert arr1.size > 0, "Empty frame"
        
        # Numpy comparison is fast and handles all cases
        return np.array_equal(arr1, arr2)
    
    def _retry_api_call(self, func, max_retries=10, initial_delay=1.0, max_delay=20.0):
        """
        Retry API call with exponential backoff (capped).
        
        Args:
            func: Function to call (should return requests.Response)
            max_retries: Maximum number of retry attempts
            initial_delay: Initial delay in seconds between retries
            max_delay: Maximum delay cap to prevent excessive wait times
            
        Returns:
            Response object from successful call
            
        Raises:
            RuntimeError or requests.exceptions.RequestException: If all retries are exhausted
        """
        delay = initial_delay
        last_exception = None
        
        for attempt in range(max_retries):
            response = None
            
            try:
                response = func()
            except requests.exceptions.RequestException as e:
                last_exception = e
                if attempt < max_retries - 1:
                    time.sleep(min(delay, max_delay))
                    delay *= 2
                continue
            
            if response.status_code == 200:
                return response
            
            last_exception = RuntimeError(
                f"API call failed (attempt {attempt + 1}/{max_retries}): "
                f"{response.status_code} - {response.text}"
            )
            
            if attempt < max_retries - 1:
                time.sleep(min(delay, max_delay))
                delay *= 2
        
        raise last_exception
    
    def _check_server_connection(self):
        """Check if the ARC-AGI server is accessible."""
        r = self._retry_api_call(
            lambda: self.session.get(f"{self.root_url}/api/games", timeout=5)
        )
        return r.status_code == 200
    
    def _fetch_available_games(self):
        """Fetch list of available games from API."""
        r = self._retry_api_call(
            lambda: self.session.get(f"{self.root_url}/api/games", timeout=10)
        )
        games_data = r.json()
        self.available_games = [g["game_id"] for g in games_data]
    
    def reset(self, seed=None, skip_reset=False):
        """Reset the environment by opening a scorecard.
        
        NOTE: This method only opens a new scorecard to get card_id.
        It does NOT send RESET action to the API. The actual RESET action
        should be sent as the first action via step(action=0).
        
        This design ensures uniform handling: all RESETs go through the
        action system and are recorded to the synchronizer.
        
        Args:
            seed: Random seed (not used by ARC but kept for interface compatibility)
            skip_reset: If True and persistence is enabled, skip API calls and return current state
        """
        
        # Persistence path: skip reset if enabled and already initialized
        if skip_reset and self.first_reset_done and self.persistence_enabled:
            # Safety check: ensure current_frame exists (should always be true if first_reset_done=True)
            if self.current_frame is None:
                raise RuntimeError(
                    "Persistence error: current_frame is None but first_reset_done=True. "
                    "This indicates the environment was not properly initialized."
                )
            
            obs = self.render(self.mode)
            frame = ARCFrameData.from_dict(self.current_frame)
            info = {
                "game_id": self.game_id,
                "guid": self.current_guid,
                "score": frame.score,
                "state": frame.state,
                "won": frame.state == "WIN"
            }
            return obs, info
        
        if self.use_local:
            # Local mode: reset the local engine directly
            local_obs = self.local_env.reset()
            response_data = self._local_response_to_dict(local_obs)
            self.current_guid = response_data["guid"]
            self.current_frame = response_data
            self.card_id = "local"
            self.first_reset_done = True

            obs = self.render(self.mode)
            info = {
                "game_id": self.game_id,
                "guid": self.current_guid,
                "score": response_data["score"],
                "state": response_data["state"],
                "won": response_data["state"] == "WIN"
            }
            return obs, info

        # Normal reset path: ONLY open scorecard (do NOT send RESET action)
        # The RESET action will be sent as the first action via step(action=0)
        self.card_id = self._open_scorecard()

        # Create initial frame with NOT_PLAYED state (before RESET is sent)
        # The guid will be set when the first RESET action is executed
        initial_frame_data = {
            "game_id": self.game_id,
            "frame": [[0]],  # Dummy 1x1 grid
            "state": "NOT_PLAYED",
            "score": 0,
            "guid": ""
        }

        self.current_guid = ""
        self.current_frame = initial_frame_data

        # Mark that first reset is complete
        self.first_reset_done = True

        obs = self.render(self.mode)
        info = {
            "game_id": self.game_id,
            "guid": self.current_guid,
            "score": 0,
            "state": "NOT_PLAYED",
            "won": False
        }

        return obs, info
    
    def _initialize_session(self):
        if hasattr(self, "session"):
            self.session.close()
        self.session = requests.Session()
        self.session.headers.update({
            "X-API-Key": self.api_key,
            "Accept": "application/json",
            "Content-Type": "application/json"
        })

    def _open_scorecard(self):
        """Open a new scorecard session."""
        # Recreate session to avoid any leaked state (cookies, connection pooling)
        self._initialize_session()
        # Clear session cookies to avoid pollution from previous scorecards
        # This is critical when ARCEnv instances are reused (e.g., in Ray workers)
        # Without this, stale cookies from old scorecards can cause API errors
        self.session.cookies.clear()
        
        json_data = {"tags": ["arcenv", "test"]}
        
        r = self._retry_api_call(
            lambda: self.session.post(
                f"{self.root_url}/api/scorecard/open",
                json=json_data,
                timeout=10
            )
        )
        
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

        if self.use_local:
            return self._step_local(action, action_data)

        # Validate environment state before making API request
        if self.card_id is None:
            raise RuntimeError(
                f"card_id is None! Environment not properly initialized. "
                f"Call reset() before step(). "
                f"State: game_id={self.game_id}, guid='{self.current_guid}'"
            )

        # For non-RESET actions, verify game was started (has guid)
        if action != 0 and not self.current_guid:
            raise RuntimeError(
                f"current_guid is empty for action {action}! "
                f"RESET action (action=0) must be sent first to start the game. "
                f"State: card_id={self.card_id}, game_id={self.game_id}"
            )

        action_name = self.ACTION_LOOKUP[action]

        # Build request data
        # Use self.game_id directly (not from current_frame) to avoid corruption
        request_data = {
            "game_id": self.game_id,
            "card_id": self.card_id
        }

        # Only add guid if it exists (not empty string)
        # Initial RESET should not include guid - it's obtained from the response
        if self.current_guid:
            request_data["guid"] = self.current_guid

        # Add any additional action data (e.g., x,y for ACTION6)
        if action_data:
            request_data.update(action_data)

        # Execute action with retry
        response = self._retry_api_call(
            lambda: self.session.post(
                f"{self.root_url}/api/cmd/{action_name}",
                json=request_data,
                timeout=10
            )
        )

        response_data = response.json()
        
        # Get previous score and frame before updating
        prev_frame = ARCFrameData.from_dict(self.current_frame)
        prev_score = prev_frame.score
        prev_grid = self.current_frame["frame"]
        # Handle 3D frame format
        if len(prev_grid) > 0 and isinstance(prev_grid[0][0], list):
            prev_grid = prev_grid[0]
        
        # Check for imitation match: does (previous_state, action_taken) match expert demonstration?
        # Note: Action has already been executed via API, but we check the state BEFORE it was applied
        imitation_match = False
        if self.imitation_jsonl:
            imitation_match = self._check_imitation_match(prev_grid, action, action_data)
        
        # Update state using FrameData pattern
        # Use FrameData pattern like the original agent code
        frame = ARCFrameData.from_dict(response_data)
        
        # Only update guid if it exists (following original append_frame pattern)
        if frame.guid:
            self.current_guid = frame.guid
        
        # Store the raw response data for compatibility
        self.current_frame = response_data
        
        # Get current frame for comparison
        current_grid = response_data["frame"]
        # Handle 3D frame format
        if len(current_grid) > 0 and isinstance(current_grid[0][0], list):
            current_grid = current_grid[0]
        
        # Calculate reward based on score increase
        reward = frame.score - prev_score
        
        # Apply no passing penalty if enabled and score didn't increase
        no_passing_penalty_applied = False
        if self.enable_no_passing_penalty and reward == 0:
            reward += self.no_passing_penalty_value
            no_passing_penalty_applied = True
        
        # Check if frame changed (always check for metrics, apply penalty only if enabled)
        no_change_penalty_applied = False
        no_change_detected = False
        prev_array = np.array(prev_grid)
        current_array = np.array(current_grid)
        if prev_array.shape == current_array.shape and prev_array.size > 0:
            frames_identical = np.array_equal(prev_array, current_array)
            no_change_detected = frames_identical
            if self.enable_no_change_penalty and frames_identical:
                reward += self.no_change_penalty_value
                no_change_penalty_applied = True
        
        # Add imitation reward if there's a match
        if imitation_match:
            reward += self.imitation_reward
        
        # Check if done
        done = frame.state in ["WIN", "GAME_OVER"]
        
        # Get observation
        obs = self.render(self.mode)
        
        # Build info
        score_change = frame.score - prev_score
        
        info = {
            "action_is_effective": True,
            "won": frame.state == "WIN",
            "is_action_valid": True,
            "score": frame.score,
            "state": frame.state,
            "score_change": score_change,
            "imitation_match": imitation_match,
            "no_passing_penalty_applied": no_passing_penalty_applied,
            "no_change_penalty_applied": no_change_penalty_applied,
            "no_change_detected": no_change_detected,
            "guid": self.current_guid
        }
        
        return obs, reward, done, info
    
    def _step_local(self, action: int, action_data: Optional[Dict[str, Any]] = None):
        """Execute a step using the local arc_agi engine."""
        _ensure_arc_agi()

        # Get previous score and frame before updating
        prev_frame = ARCFrameData.from_dict(self.current_frame)
        prev_score = prev_frame.score
        prev_grid = self.current_frame["frame"]
        if len(prev_grid) > 0 and isinstance(prev_grid[0], list) and len(prev_grid[0]) > 0 and isinstance(prev_grid[0][0], list):
            prev_grid = prev_grid[0]

        # Map action to GameAction
        action_map = {
            0: _GameAction.RESET,
            1: _GameAction.ACTION1,
            2: _GameAction.ACTION2,
            3: _GameAction.ACTION3,
            4: _GameAction.ACTION4,
            5: _GameAction.ACTION5,
            6: _GameAction.ACTION6,
        }
        game_action = action_map.get(action, _GameAction.ACTION6)

        # Handle RESET via local env
        if action == 0:
            local_obs = self.local_env.reset()
        else:
            # Build data dict for local step
            data = {}
            if action_data:
                data = action_data
            local_obs = self.local_env.step(game_action, data=data)

        response_data = self._local_response_to_dict(local_obs)

        # Check for imitation match
        imitation_match = False
        if self.imitation_jsonl:
            imitation_match = self._check_imitation_match(prev_grid, action, action_data)

        # Update state
        frame = ARCFrameData.from_dict(response_data)
        if frame.guid:
            self.current_guid = frame.guid
        self.current_frame = response_data

        # Get current grid for comparison
        current_grid = response_data["frame"]
        if len(current_grid) > 0 and isinstance(current_grid[0], list) and len(current_grid[0]) > 0 and isinstance(current_grid[0][0], list):
            current_grid = current_grid[0]

        # Calculate reward
        reward = frame.score - prev_score

        no_passing_penalty_applied = False
        if self.enable_no_passing_penalty and reward == 0:
            reward += self.no_passing_penalty_value
            no_passing_penalty_applied = True

        no_change_penalty_applied = False
        no_change_detected = False
        prev_array = np.array(prev_grid)
        current_array = np.array(current_grid)
        if prev_array.shape == current_array.shape and prev_array.size > 0:
            frames_identical = np.array_equal(prev_array, current_array)
            no_change_detected = frames_identical
            if self.enable_no_change_penalty and frames_identical:
                reward += self.no_change_penalty_value
                no_change_penalty_applied = True

        if imitation_match:
            reward += self.imitation_reward

        done = frame.state in ["WIN", "GAME_OVER"]
        obs = self.render(self.mode)
        score_change = frame.score - prev_score

        info = {
            "action_is_effective": True,
            "won": frame.state == "WIN",
            "is_action_valid": True,
            "score": frame.score,
            "state": frame.state,
            "score_change": score_change,
            "imitation_match": imitation_match,
            "no_passing_penalty_applied": no_passing_penalty_applied,
            "no_change_penalty_applied": no_change_penalty_applied,
            "no_change_detected": no_change_detected,
            "guid": self.current_guid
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
    
    def get_current_score(self) -> int:
        """Get current score without modifying state."""
        if self.current_frame is None:
            return 0
        frame = ARCFrameData.from_dict(self.current_frame)
        return frame.score
    
    def get_current_state(self) -> str:
        """Get current game state without modifying state."""
        if self.current_frame is None:
            return "NOT_PLAYED"
        frame = ARCFrameData.from_dict(self.current_frame)
        return frame.state
    
    def copy(self):
        """Create a copy of the environment (not fully supported for API-based env)."""
        raise NotImplementedError("Copying API-based environment is not supported")
    
    def close(self):
        """Close the environment and clean up resources."""
        if self.use_local:
            self.local_env = None
            self.local_arcade = None
        else:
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
    
    def reset(self, seed_for_reset, skip_reset=False):
        """Reset the environment with given seed.
        
        Args:
            seed_for_reset: Random seed (not used by ARC but kept for interface compatibility)
            skip_reset: If True, skip reset and return current state (for persistence)
        """
        obs, info = self.env.reset(seed=seed_for_reset, skip_reset=skip_reset)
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
    
    def reset(self, skip_reset=False):
        """
        Perform reset in parallel.
        
        Args:
            skip_reset: If True, skip reset and return current state (for persistence)
        
        Returns:
            obs_list and info_list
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
            future = worker.reset.remote(seeds[i], skip_reset=skip_reset)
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
    
    def reset_single_env(self, env_id: int) -> Tuple[Any, Dict]:
        """
        Reset a specific environment.
        
        Args:
            env_id: Environment index to reset
            
        Returns:
            (obs, info) for the reset environment
        """
        if env_id >= self.num_processes:
            raise ValueError(f"env_id {env_id} out of range (max: {self.num_processes - 1})")
        
        seed = 0
        future = self.workers[env_id].reset.remote(seed, skip_reset=False)
        obs, info = ray.get(future)
        return obs, info
    
    def step_single_env(
        self,
        env_id: int,
        action: int,
        action_data: Optional[Dict[str, Any]]
    ) -> Tuple[Any, float, bool, Dict]:
        """
        Execute action on a specific environment.
        
        Args:
            env_id: Environment index
            action: Action ID
            action_data: Action data dict
            
        Returns:
            (obs, reward, done, info) for the stepped environment
        """
        if env_id >= self.num_processes:
            raise ValueError(f"env_id {env_id} out of range (max: {self.num_processes - 1})")
        
        future = self.workers[env_id].step.remote(action, action_data)
        obs, reward, done, info = ray.get(future)
        return obs, reward, done, info
    
    def close(self):
        """Close all Ray actors"""
        for worker in self.workers:
            ray.kill(worker)
    
    def __del__(self):
        self.close()


def arc_agi_projection(text_actions: List[str]) -> Tuple[List[int], List[bool], List[Optional[Dict[str, Any]]], List[str]]:
    """
    Convert text actions to ARC-AGI action format.
    Responses must follow the structured reasoning format:
        <think>...</think><answer>(x, y)</answer>
    Only the coordinates inside the <answer> tags are used to build ACTION6 clicks.
    
    This function does NOT raise errors for invalid actions. Instead, it returns:
    - A fallback action (random valid coordinates) for invalid inputs
    - valid=False to indicate the action was invalid
    - An error message describing what was wrong
    
    Returns:
        actions: List of action integers (6 for all, using fallback for invalid)
        valids: List of validity flags (False if action format was invalid)
        action_data: List of action data (dict with x,y for ACTION6)
        error_messages: List of error messages (empty string if valid)
    """
    import random
    
    actions = []
    valids = []
    action_data = []
    error_messages = []
    
    for text in text_actions:
        # Extract content from <answer> tags first
        think_start_idx = text.find("<think>")
        think_end_idx = text.find("</think>")
        
        # Check for <think> block
        if think_start_idx == -1 or think_end_idx == -1 or think_end_idx < think_start_idx:
            # Invalid: missing <think> block - use fallback
            fallback_x, fallback_y = random.randint(0, 63), random.randint(0, 63)
            actions.append(6)
            valids.append(False)
            action_data.append({'x': fallback_x, 'y': fallback_y})
            error_messages.append("Missing <think>...</think> block before the final answer.")
            continue
        
        # Check for <answer> block
        answer_match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
        if answer_match is None:
            # Invalid: missing <answer> block - use fallback
            fallback_x, fallback_y = random.randint(0, 63), random.randint(0, 63)
            actions.append(6)
            valids.append(False)
            action_data.append({'x': fallback_x, 'y': fallback_y})
            error_messages.append("Missing <answer>...</answer> block containing the final coordinates.")
            continue
        
        # Check that <answer> comes after </think>
        answer_start_idx = text.find("<answer>")
        if answer_start_idx < think_end_idx:
            # Invalid: <answer> before </think> - use fallback
            fallback_x, fallback_y = random.randint(0, 63), random.randint(0, 63)
            actions.append(6)
            valids.append(False)
            action_data.append({'x': fallback_x, 'y': fallback_y})
            error_messages.append("The <answer> block must come after the closing </think> tag.")
            continue
        
        action_text = answer_match.group(1).strip()
        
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
            error_messages.append("")
        else:
            # Invalid format - use fallback
            fallback_x, fallback_y = random.randint(0, 63), random.randint(0, 63)
            actions.append(6)
            valids.append(False)
            action_data.append({'x': fallback_x, 'y': fallback_y})
            error_messages.append(f"Invalid coordinate format inside <answer>: '{action_text}'. Expected '(x, y)' or '[x, y]'.")
    
    return actions, valids, action_data, error_messages


def build_arc_envs(seed=0, env_num=1, group_n=1, mode='both', 
                   resources_per_worker={"num_cpus": 0.1},
                   is_train=True, env_kwargs=None):
    """
    Build ARC-AGI environments with multi-process support.
    """
    return ARCMultiProcessEnv(seed, env_num, group_n, mode, 
                             resources_per_worker, is_train, env_kwargs)
