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

from typing import List, Tuple, Dict, Union, Any
from collections import defaultdict
import torch
import numpy as np
from functools import partial
import os
from agent_system.environments.prompts.arc_agi import ARC_AGI_BASIC_TEMPLATE, get_arc_template
from agent_system.environments.base import EnvironmentManagerBase, to_numpy
from agent_system.memory import SimpleMemory
from agent_system.environments.arc_env_manager import ARCEnvironmentManager
from omegaconf import OmegaConf


def make_envs(config):
    """
    Create enviroments
    """
    # check if config.env.rollout.n is an integer
    if not isinstance(config.env.rollout.n, int):
        raise ValueError("config.env.rollout.n should be an integer")
    group_n = config.env.rollout.n if config.env.rollout.n > 0 else 1
    resources_per_worker = OmegaConf.to_container(config.env.resources_per_worker, resolve=True)

    if "arc" in config.env.env_name.lower() or "arcagi" in config.env.env_name.lower():
        from agent_system.environments.env_package.arcagi import build_arc_envs, arc_agi_projection
        # Get mode separately since it's passed as positional argument
        arc_mode = config.env.arc_mode if 'arc_mode' in config.env else 'both'
        arc_text_only = bool(getattr(config.env, 'arc_text_only', False))
        game_id = config.env.game_id if 'game_id' in config.env else 'lp85-d265526edbaa'

        # Build env_kwargs with required fields
        env_kwargs = {'game_id': game_id}

        # Add optional imitation learning parameters if present
        if 'imitation_jsonl' in config.env:
            env_kwargs['imitation_jsonl'] = config.env.imitation_jsonl
            env_kwargs['imitation_reward'] = config.env.imitation_reward if 'imitation_reward' in config.env else 0.5

        # Add persistence support if enabled (training only)
        if 'enable_persistence' in config.env:
            env_kwargs['persistence_enabled'] = config.env.enable_persistence

        # Add no passing penalty support if enabled (renamed from no_progress_penalty)
        if 'enable_no_passing_penalty' in config.env:
            env_kwargs['enable_no_passing_penalty'] = config.env.enable_no_passing_penalty
            if 'no_passing_penalty_value' in config.env:
                env_kwargs['no_passing_penalty_value'] = config.env.no_passing_penalty_value

        # Add no change penalty support if enabled
        if 'enable_no_change_penalty' in config.env:
            env_kwargs['enable_no_change_penalty'] = config.env.enable_no_change_penalty
            if 'no_change_penalty_value' in config.env:
                env_kwargs['no_change_penalty_value'] = config.env.no_change_penalty_value

        # Add local mode support (uses arc_agi engine instead of API)
        if 'use_local' in config.env:
            env_kwargs['use_local'] = config.env.use_local

        if arc_text_only:
            arc_mode = 'grid'

        # Build training environments with persistence support
        _envs = build_arc_envs(
            seed=config.env.seed,
            env_num=config.data.train_batch_size,
            group_n=group_n,
            mode=arc_mode,
            is_train=True,
            env_kwargs=env_kwargs,
            resources_per_worker=resources_per_worker
        )

        # Build validation environments WITHOUT persistence (always reset for consistency)
        val_env_kwargs = env_kwargs.copy()
        val_env_kwargs['persistence_enabled'] = False  # Validation always resets
        _val_envs = build_arc_envs(
            seed=config.env.seed + 1000,
            env_num=config.data.val_batch_size,
            group_n=1,
            mode=arc_mode,
            is_train=False,
            env_kwargs=val_env_kwargs,
            resources_per_worker=resources_per_worker
        )

        projection_f = partial(arc_agi_projection)
        envs = ARCEnvironmentManager(_envs, projection_f, config)
        val_envs = ARCEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    else:
        print(f"Environment '{config.env.env_name}' not supported")
        exit(1)
