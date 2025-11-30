# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import List, Dict, Any, Tuple
from .base import BaseMemory

class SimpleMemory(BaseMemory):
    """
    Memory manager: responsible for storing & fetching per‑environment history records.
    """
    def __init__(self):
        self._data = None
        self.keys = None
        self.batch_size = 0
        self._checkpoint = None

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        return self._data[idx]

    def reset(self, batch_size: int):
        if self._data is not None:
            self._data.clear()
        self._data = [[] for _ in range(batch_size)]
        self.batch_size = batch_size
        self.keys = None

    def store(self, record: Dict[str, List[Any]]):
        """
        Store a new record (one step of history) for each environment instance.

        Args:
            record (Dict[str, List[Any]]):
                A dictionary where each key corresponds to a type of data 
                (e.g., 'text_obs', 'action'), and each value is a list of 
                length `batch_size`, containing the data for each environment.
        """
        if self.keys is None:
            self.keys = list(record.keys())
        assert self.keys == list(record.keys())

        for env_idx in range(self.batch_size):
            self._data[env_idx].append({k: record[k][env_idx] for k in self.keys})
    
    def store_single(self, env_id: int, record: Dict[str, Any]):
        """
        Store a single record for a specific environment.
        
        Used during synchronization when replaying actions on a single environment.
        
        Args:
            env_id: Environment index to store data for
            record: Dictionary where each key maps to a single value (not a list)
        """
        if self._data is None:
            raise ValueError("Memory not initialized. Call reset() first.")
        if env_id >= len(self._data):
            raise ValueError(f"env_id {env_id} out of range (batch_size: {len(self._data)})")
        
        if self.keys is None:
            self.keys = list(record.keys())
        
        self._data[env_id].append(record)

    def fetch(
        self,
        history_length: int,
        obs_key: str = "text_obs",
        action_key: str = "action",
        history_format: str = "v0",
        response_key: str = "response",
    ) -> Tuple[List[str], List[int]]:
        """
        Fetch and format recent interaction history for each environment instance.
        Args:
            history_length (int):
                Maximum number of past steps to retrieve per environment.
            obs_key (str, default="text_obs"):
                The key name used to access the observation in stored records.
                For example: "text_obs" or "Observation", depending on the environment.
            action_key (str, default="action"):
                The key name used to access the action in stored records.
                For example: "action" or "Action".
            history_format (str, default="v0"):
                Format mode for history output:
                - "v0": Full format with observation, action, and validity result.
                        Example: [Step 1 - Observation: '...', Action: '(x,y)', Result: '...']
                - "v1": Compact format with step number, full model response, and validity result.
                        Example: [Step 1] <think>...</think><answer>(x,y)</answer> Result: '...'
                - "v2": Minimal format with step number, action (parsed), and validity result.
                        Example: [Step 1] Action: (x,y), Result: '...'
            response_key (str, default="response"):
                The key name used to access the full model response in stored records.
                Used when history_format="v1".
        Returns:
            memory_contexts : List[str]
                A list of formatted action history strings for each environment.
            valid_lengths : List[int]
                A list of the actual number of valid history steps per environment.
        """
        memory_contexts, valid_lengths = [], []

        for env_idx in range(self.batch_size):
            recent = self._data[env_idx][-history_length:]
            valid_len = len(recent)
            start_idx = len(self._data[env_idx]) - valid_len

            lines = []
            for j, rec in enumerate(recent):
                step_num = start_idx + j + 1
                
                if history_format == "v0":
                    # v0: Full format with observation, action, and validity
                    act = rec[action_key]
                    obs = rec[obs_key]
                    
                    if 'validity' in rec:
                        validity = rec['validity']
                        lines.append(
                            f"[Step {step_num} - Observation: '{obs}', Action: '{act}', Result: '{validity}']"
                        )
                    else:
                        lines.append(
                            f"[Observation {step_num}: '{obs}', Action {step_num}: '{act}']"
                        )
                
                elif history_format == "v1":
                    # v1: Compact format with step number, full model response, and validity
                    response = rec[response_key]
                    if 'validity' in rec:
                        validity = rec['validity']
                        lines.append(f"[Step {step_num}] {response}\nResult: '{validity}'")
                    else:
                        lines.append(f"[Step {step_num}] {response}")
                
                elif history_format == "v2":
                    # v2: Minimal format with step number, action (parsed), and validity
                    act = rec[action_key]
                    if 'validity' in rec:
                        validity = rec['validity']
                        lines.append(f"[Step {step_num}] Action: {act}, Result: '{validity}'")
                    else:
                        lines.append(f"[Step {step_num}] Action: {act}")
                
                else:
                    raise ValueError(
                        f"Unknown history_format: '{history_format}'. "
                        f"Supported formats: ['v0', 'v1', 'v2']"
                    )

            memory_contexts.append("\n".join(lines))
            valid_lengths.append(valid_len)

        return memory_contexts, valid_lengths
    
    def clear_single_env(self, env_id: int):
        """
        Clear memory for a specific environment.
        
        Used during synchronization to clear target environment's memory
        before replaying source environment's actions.
        
        Args:
            env_id: Environment index to clear
        """
        if self._data is None:
            raise ValueError("Memory not initialized. Call reset() first.")
        if env_id >= len(self._data):
            raise ValueError(f"env_id {env_id} out of range (batch_size: {len(self._data)})")
        self._data[env_id] = []
    
    def copy_memory(self, source_env_id: int, target_env_id: int):
        """
        Copy memory from source environment to target environment.
        
        Used during synchronization to ensure target environment has
        identical memory to source environment.
        
        Args:
            source_env_id: Environment index to copy from
            target_env_id: Environment index to copy to
        """
        if self._data is None:
            raise ValueError("Memory not initialized. Call reset() first.")
        if source_env_id >= len(self._data):
            raise ValueError(f"source_env_id {source_env_id} out of range (batch_size: {len(self._data)})")
        if target_env_id >= len(self._data):
            raise ValueError(f"target_env_id {target_env_id} out of range (batch_size: {len(self._data)})")
        
        import copy
        self._data[target_env_id] = copy.deepcopy(self._data[source_env_id])
    
    def verify_memory_identical(self, env_id_a: int, env_id_b: int) -> bool:
        """
        Verify that two environments have identical memory.
        
        Args:
            env_id_a: First environment index
            env_id_b: Second environment index
            
        Returns:
            True if memories are identical, False otherwise
        """
        if self._data is None:
            raise ValueError("Memory not initialized. Call reset() first.")
        if env_id_a >= len(self._data) or env_id_b >= len(self._data):
            raise ValueError(f"Environment IDs out of range")
        
        memory_a = self._data[env_id_a]
        memory_b = self._data[env_id_b]
        
        if len(memory_a) != len(memory_b):
            return False
        
        for step_a, step_b in zip(memory_a, memory_b):
            if step_a != step_b:
                return False
        
        return True
    
    def get_memory_length(self, env_id: int) -> int:
        """
        Get the number of memory entries for a specific environment.
        
        Args:
            env_id: Environment index
            
        Returns:
            Number of memory entries
        """
        if self._data is None:
            raise ValueError("Memory not initialized. Call reset() first.")
        if env_id >= len(self._data):
            raise ValueError(f"env_id {env_id} out of range (batch_size: {len(self._data)})")
        
        return len(self._data[env_id])
    

class SearchMemory(BaseMemory):
    """
    Memory manager for search tasks: responsible for storing & fetching
    """
    def __init__(self):
        self._data = None
        self.keys = None
        self.batch_size = 0

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        return self._data[idx]

    def reset(self, batch_size: int):
        if self._data is not None:
            self._data.clear()
        self._data = [[] for _ in range(batch_size)]
        self.batch_size = batch_size
        self.keys = None

    def store(self, record: Dict[str, List[Any]]):
        """
        Store a new record (one step of history) for each environment instance.

        Args:
            record (Dict[str, List[Any]]):
                A dictionary where each key corresponds to a type of data 
                (e.g., 'text_obs', 'action'), and each value is a list of 
                length `batch_size`, containing the data for each environment.
        """
        if self.keys is None:
            self.keys = list(record.keys())
        assert self.keys == list(record.keys())

        for env_idx in range(self.batch_size):
            self._data[env_idx].append({k: record[k][env_idx] for k in self.keys})

    def fetch(
        self,
        history_length: int,
        obs_key: str,
        action_key: str,
    ) -> Tuple[List[str], List[int]]:
        """
        Fetch and format recent interaction history for each environment instance.
        Args:
            history_length (int):
                Maximum number of past steps to retrieve per environment.
            obs_key (str):
                The key name used to access the observation in stored records.
                For example: "text_obs" or "Observation", depending on the environment.
            action_key (str):
                The key name used to access the action in stored records.
                For example: "action" or "Action".
        Returns:
            memory_contexts : List[str]
                A list of formatted action history strings for each environment.
            valid_lengths : List[int]
                A list of the actual number of valid history steps per environment.
        """
        memory_contexts, valid_lengths = [], []

        for env_idx in range(self.batch_size):
            recent = self._data[env_idx][-history_length:]
            valid_len = len(recent)
            start_idx = len(self._data[env_idx]) - valid_len

            lines = []
            for j, rec in enumerate(recent):
                step_num = start_idx + j + 1
                act = rec[action_key]
                obs = rec[obs_key]
                lines.append(
                    f"Step {step_num}:{act} {obs}\n"
                )

            memory_contexts.append("\n".join(lines))
            valid_lengths.append(valid_len)

        return memory_contexts, valid_lengths