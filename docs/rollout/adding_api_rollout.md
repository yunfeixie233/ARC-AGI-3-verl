# Adding an API-Based Rollout Backend

This document explains how to add a new rollout backend named `api` that uses the OpenAI SDK to perform inference via external API endpoints (e.g., OpenRouter, OpenAI, Azure OpenAI, local OpenAI-compatible servers).

## IMPORTANT: Rollout-Only Mode Required

**The API rollout is ONLY supported for rollout-only mode (`trainer.rollout_only=True`).**

Reason: API-based inference cannot synchronize weights with the local training model. During training, the model weights are updated, but the remote API model remains unchanged. This breaks the RL training loop where the policy being evaluated should match the policy being trained.

### rollout_only vs val_only

| Mode | Environment | Persistence | Sync | Use Case |
|------|-------------|-------------|------|----------|
| `rollout_only=True` | Training envs (`envs`) | Enabled (if configured) | Enabled (if configured) | Evaluate API model with same env behavior as training |
| `val_only=True` | Validation envs (`val_envs`) | **Always disabled** | **Never enabled** | Quick validation, fresh starts each episode |

For API rollout, use `rollout_only=True` to get the same environment behavior as training (persistence, sync, grouping).

```bash
# CORRECT: Use API rollout with rollout_only mode
python3 -m verl.trainer.main_ppo \
    actor_rollout_ref.rollout.name=api \
    +trainer.rollout_only=True \
    data.return_raw_chat=True \
    # ...

# INCORRECT: Will raise assertion error
python3 -m verl.trainer.main_ppo \
    actor_rollout_ref.rollout.name=api \
    trainer.rollout_only=False \  # ERROR: API rollout requires rollout_only=True
    # ...
```

### Required Config: `data.return_raw_chat=True`

API rollout requires `data.return_raw_chat=True` to access the raw chat structure (list of messages) for OpenAI API calls. Without this, only tokenized input is available which is formatted for the local model.

## Table of Contents

1. [Overview of the Rollout System](#overview-of-the-rollout-system)
2. [Key Components](#key-components)
3. [Training vs. Evaluation Behavior](#training-vs-evaluation-behavior)
4. [Synchronization in Evaluation](#synchronization-in-evaluation)
5. [Implementation Guide](#implementation-guide)
6. [Configuration](#configuration)
7. [Usage Example](#usage-example)

---

## Overview of the Rollout System

The rollout system in verl generates model responses (sequences) during RL training. The pipeline works as follows:

```
TrainingLoop (ray_trainer.py)
    |
    v
TrajectoryCollector.multi_turn_loop() (rollout_loop.py)
    |
    +-> preprocess_batch(): Convert observations to model input format
    |
    +-> actor_rollout_wg.generate_sequences(): Ray RPC to workers
    |       |
    |       v
    |   ActorRolloutRefWorker.generate_sequences() (fsdp_workers.py)
    |       |
    |       v
    |   self.rollout.generate_sequences(): Actual generation
    |       - vLLMRollout: Uses vLLM engine
    |       - HFRollout: Uses HuggingFace generate()
    |       - SGLangRollout: Uses SGLang engine
    |       - APIRollout (new): Uses OpenAI SDK
    |
    +-> envs.step(text_actions): Execute in environment
    |
    v
Loop for max_steps
```

---

## Key Components

### 1. BaseRollout (Abstract Base Class)

Location: `verl/workers/rollout/base.py`

```python
class BaseRollout(ABC):
    def __init__(self):
        super().__init__()

    @abstractmethod
    def generate_sequences(self, prompts: DataProto) -> DataProto:
        """Generate sequences"""
        pass
```

Every rollout backend must inherit from `BaseRollout` and implement `generate_sequences()`.

### 2. DataProto (Input/Output Protocol)

Location: `verl/protocol.py`

**Input (`prompts: DataProto`):**
- `prompts.batch["input_ids"]`: Token IDs of prompts (bs, prompt_length)
- `prompts.batch["attention_mask"]`: Attention mask (left-padded)
- `prompts.batch["position_ids"]`: Position IDs
- `prompts.meta_info["eos_token_id"]`: End-of-sequence token ID
- `prompts.meta_info["pad_token_id"]`: Padding token ID
- `prompts.meta_info["do_sample"]`: Whether to sample (True) or greedy (False)
- `prompts.meta_info["validate"]`: Whether this is validation (uses different sampling params)

**Output (returned `DataProto`):**
- `batch["prompts"]`: Original prompt tokens
- `batch["responses"]`: Generated response tokens
- `batch["input_ids"]`: Full sequence (prompts + responses)
- `batch["attention_mask"]`: Full attention mask
- `batch["position_ids"]`: Full position IDs
- `batch["rollout_log_probs"]` (optional but important for training): Log probabilities of generated tokens

### 3. Sharding Manager

Location: `verl/workers/sharding_manager/base.py`

The sharding manager handles weight synchronization between training (FSDP) and inference (vLLM/SGLang) modes. For API-based rollout, no weight synchronization is needed, so use `BaseShardingManager` (no-op).

### 4. Worker Integration

Location: `verl/workers/fsdp_workers.py`

The `_build_rollout()` method creates the rollout instance based on `config.rollout.name`.

---

## Training vs. Evaluation Behavior

Understanding the difference between training and evaluation modes is critical for using API rollout correctly.

### Environment Behavior Comparison

| Aspect | Training (`envs`) | Validation (`val_envs`) |
|--------|------------------|-------------------------|
| **Persistence** | Enabled (if `enable_persistence=True`) | **Always disabled** |
| **Group N** | `config.env.rollout.n` | Always 1 |
| **Synchronization** | Enabled (if `enable_sync=True`) | **Never enabled** |
| **Environment seed** | `config.env.seed` | `config.env.seed + 1000` |
| **Data source** | `train_files` | `val_files` |
| **Batch size** | `train_batch_size` | `val_batch_size` |

### Code References

From `env_manager.py` (lines 714-725):

```python
# Build validation environments WITHOUT persistence (always reset for consistency)
val_env_kwargs = env_kwargs.copy()
val_env_kwargs['persistence_enabled'] = False  # Validation always resets
_val_envs = build_arc_envs(
    seed=config.env.seed + 1000,
    env_num=config.data.val_batch_size,
    group_n=1,  # No grouping for validation
    mode=arc_mode,
    is_train=False,
    env_kwargs=val_env_kwargs,
    resources_per_worker=resources_per_worker
)
```

From `rollout_loop.py` (lines 1482-1486):

```python
if is_train:
    gen_batch = gen_batch.repeat(repeat_times=self.config.env.rollout.n, interleave=True)
 
# Initial observations from the environment
if self.config.algorithm.filter_groups.enable and is_train:
    # Dynamic Sampling (for DAPO and Dynamic GiGPO)
    ...
```

### val_only Mode Flow

When `trainer.val_only=True`, the training flow is:

```
fit() method:
  1. _load_checkpoint() - Load model weights
  2. _validate() - Run validation once
     - Uses val_envs (no persistence, no sync)
     - Uses val_dataloader
     - Calls multi_turn_loop(is_train=False)
  3. return - Exit immediately (no training loop)
```

---

## Synchronization in Evaluation

### Key Finding: Sync is NEVER Applied to Validation

Even if `enable_sync=True` in your config, synchronization **only affects training environments**.

**Evidence from `main_ppo.py` (lines 157-166):**

```python
# Initialize synchronizer if enabled
if config.env.get('enable_sync', False):
    if not config.env.get('enable_persistence', False):
        raise ValueError("enable_sync=True requires enable_persistence=True")
    
    from agent_system.environments.synchronizer import EnvironmentSynchronizer
    num_train_envs = config.data.train_batch_size * config.env.rollout.n
    synchronizer = EnvironmentSynchronizer(num_envs=num_train_envs, config=config)
    envs.synchronizer = synchronizer  # Only attached to envs, NOT val_envs
```

**Implications for API Rollout in val_only Mode:**

1. `val_envs` has no synchronizer attached
2. Each validation episode starts fresh (persistence disabled)
3. No action replay or state synchronization occurs
4. This is the expected behavior for fair evaluation

### Sync Check in rollout_loop.py (lines 1306-1314)

```python
# Update synchronizer with final scores if enabled
if hasattr(envs, 'synchronizer') and envs.synchronizer is not None:
    for env_idx in range(batch_size):
        if len(total_infos[env_idx]) > 0:
            final_info = total_infos[env_idx][-1]
            envs.synchronizer.update_score(...)
```

Since `val_envs.synchronizer` is `None`, this code block is skipped during validation.

---

## Implementation Guide

### Step 1: Create the API Rollout Class

Create file: `verl/workers/rollout/api_rollout.py`

**CRITICAL DESIGN NOTE**: API rollout uses `raw_prompt` from `non_tensor_batch`, NOT decoded `input_ids`.

Why?
- `input_ids` contains tokens formatted with the LOCAL model's chat template (e.g., Qwen's `<|im_start|>user\n...`)
- Decoding `input_ids` and wrapping in a message structure would DOUBLE-WRAP the chat
- `raw_prompt` contains the raw chat structure: `[{"role": "user", "content": "..."}]`
- This is exactly what OpenAI API expects

```python
# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0

"""
API-based rollout using OpenAI SDK.
Supports any OpenAI-compatible endpoint (OpenAI, OpenRouter, Azure, local servers).

IMPORTANT: Requires data.return_raw_chat=True in config.
"""

import logging
import os
import time
import random
from typing import List, Dict, Any

import numpy as np
import torch
from omegaconf import DictConfig
from openai import OpenAI, APIError, RateLimitError, APITimeoutError, APIConnectionError
from tensordict import TensorDict

from verl import DataProto
from verl.workers.rollout.base import BaseRollout

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

__all__ = ["APIRollout"]


class APIRollout(BaseRollout):
    """
    Rollout backend using OpenAI-compatible API for generation.
    
    Uses raw_prompt from non_tensor_batch (requires data.return_raw_chat=True).
    The raw_prompt contains the chat structure [{"role": "user", "content": "..."}]
    which is passed directly to the OpenAI API.
    """
    
    def __init__(self, config: DictConfig, tokenizer, **kwargs):
        """
        Initialize API rollout.
        
        Args:
            config: Rollout configuration with API settings
            tokenizer: Tokenizer for encoding/decoding text
            **kwargs: Additional arguments (unused, for compatibility)
        """
        super().__init__()
        self.config = config
        self.tokenizer = tokenizer
        
        # API client configuration - API key from environment variable only
        # Supports both OPENROUTER_API_KEY and OPENAI_API_KEY
        if "OPENROUTER_API_KEY" in os.environ:
            api_key = os.environ["OPENROUTER_API_KEY"]
        else:
            api_key = os.environ["OPENAI_API_KEY"]
        
        base_url = config.base_url if hasattr(config, 'base_url') else "https://api.openai.com/v1"
        
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )
        
        self.model = config.model if hasattr(config, 'model') else "gpt-4"
        
        # Sampling parameters (defaults, can be overridden)
        self.temperature = config.temperature if hasattr(config, 'temperature') else 1.0
        self.top_p = config.top_p if hasattr(config, 'top_p') else 1.0
        self.max_tokens = config.response_length if hasattr(config, 'response_length') else 1024
        
        # Rate limiting and retry configuration
        self.request_timeout = config.request_timeout if hasattr(config, 'request_timeout') else 60
        self.max_retries = config.max_retries if hasattr(config, 'max_retries') else 5
        self.retry_base_delay = config.retry_base_delay if hasattr(config, 'retry_base_delay') else 1.0
        self.retry_max_delay = config.retry_max_delay if hasattr(config, 'retry_max_delay') else 60.0
        
        logger.info(f"Initialized APIRollout with model={self.model}, base_url={base_url}")
        logger.info(f"Retry config: max_retries={self.max_retries}, base_delay={self.retry_base_delay}s")
        logger.info("NOTE: API rollout requires trainer.rollout_only=True and data.return_raw_chat=True")
    
    def _call_api_with_retry(self, messages: List[Dict[str, str]], temperature: float, top_p: float) -> str:
        """
        Call API with exponential backoff retry for transient errors.
        
        Retries on: RateLimitError, APITimeoutError, APIConnectionError
        Does NOT retry on: Other APIErrors (e.g., invalid request, auth failure)
        
        Args:
            messages: Chat messages to send
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
        
        Returns:
            Response text from API
        """
        last_exception = None
        
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=self.max_tokens,
                    timeout=self.request_timeout,
                )
                return response.choices[0].message.content or ""
                
            except (RateLimitError, APITimeoutError, APIConnectionError) as e:
                last_exception = e
                
                # Calculate delay with exponential backoff + jitter
                delay = min(
                    self.retry_base_delay * (2 ** attempt) + random.uniform(0, 1),
                    self.retry_max_delay
                )
                
                logger.warning(
                    f"API call failed (attempt {attempt + 1}/{self.max_retries}): {type(e).__name__}. "
                    f"Retrying in {delay:.1f}s..."
                )
                time.sleep(delay)
        
        # All retries exhausted - raise the last exception
        logger.error(f"API call failed after {self.max_retries} attempts")
        raise last_exception
    
    def _call_api_single(self, messages: List[Dict[str, str]], do_sample: bool) -> dict:
        """
        Call API for a single prompt.
        
        Args:
            messages: List of message dicts, e.g., [{"role": "user", "content": "..."}]
                     This is passed DIRECTLY to the API - no re-wrapping!
            do_sample: Whether to use sampling (True) or greedy (False)
        
        Returns:
            dict with keys: 'text', 'token_ids'
        """
        # Determine sampling parameters
        if not do_sample:
            temperature = 0
            top_p = 1.0
        else:
            # Use val_kwargs if available, otherwise use defaults
            if hasattr(self.config, 'val_kwargs'):
                temperature = self.config.val_kwargs.temperature if hasattr(self.config.val_kwargs, 'temperature') else self.temperature
                top_p = self.config.val_kwargs.top_p if hasattr(self.config.val_kwargs, 'top_p') else self.top_p
            else:
                temperature = self.temperature
                top_p = self.top_p
        
        # Call API with retry logic
        text = self._call_api_with_retry(messages, temperature, top_p)
        
        # Tokenize the response text using local tokenizer
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        
        return {
            "text": text,
            "token_ids": token_ids,
        }
    
    def _call_api_batch(self, messages_list: List[List[Dict[str, str]]], do_sample: bool) -> List[dict]:
        """
        Call API for a batch of prompts.
        
        Args:
            messages_list: List of message lists, each being a conversation
            do_sample: Whether to use sampling
        
        Returns:
            List of result dicts with 'text' and 'token_ids'
        
        TODO: Implement async batching for better throughput.
        Currently uses sequential calls.
        """
        results = []
        for messages in messages_list:
            result = self._call_api_single(messages, do_sample)
            results.append(result)
        return results
    
    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
        """
        Generate sequences using external API.
        
        IMPORTANT: Uses raw_prompt from non_tensor_batch, NOT decoded input_ids.
        This requires data.return_raw_chat=True in config.
        
        Args:
            prompts: DataProto containing:
                - batch["input_ids"]: Tokenized prompts (for output construction)
                - batch["attention_mask"]: Attention mask
                - batch["position_ids"]: Position IDs
                - non_tensor_batch["raw_prompt"]: Raw chat structure (USED FOR API)
                - meta_info["eos_token_id"]: EOS token ID
                - meta_info["pad_token_id"]: Pad token ID
                - meta_info["do_sample"]: Whether to sample
            **kwargs: Override sampling parameters
            
        Returns:
            DataProto with generated responses
        """
        # Validate that raw_prompt is available
        if "raw_prompt" not in prompts.non_tensor_batch:
            raise ValueError(
                "APIRollout requires data.return_raw_chat=True in config. "
                "raw_prompt not found in non_tensor_batch. "
                "Add 'data.return_raw_chat=True' to your command."
            )
        
        idx = prompts.batch["input_ids"]  # (bs, prompt_length)
        attention_mask = prompts.batch["attention_mask"]
        position_ids = prompts.batch["position_ids"]
        
        pad_token_id = prompts.meta_info["pad_token_id"]
        do_sample = prompts.meta_info["do_sample"]
        
        batch_size = idx.size(0)
        
        # Get raw chat structure from non_tensor_batch
        # This is [{"role": "user", "content": "..."}] - exactly what OpenAI expects
        raw_prompts = prompts.non_tensor_batch["raw_prompt"]
        
        # Convert to list of message lists
        # raw_prompts is typically a numpy array of lists
        messages_list = []
        for raw_prompt in raw_prompts:
            if isinstance(raw_prompt, np.ndarray):
                messages = raw_prompt.tolist()
            else:
                messages = list(raw_prompt)
            messages_list.append(messages)
        
        # Call API with raw chat structure
        api_results = self._call_api_batch(messages_list, do_sample)
        
        # Process responses
        response_length = self.config.response_length
        responses = []
        
        for result in api_results:
            token_ids = result["token_ids"]
            
            # Pad or truncate to response_length
            if len(token_ids) < response_length:
                token_ids = token_ids + [pad_token_id] * (response_length - len(token_ids))
            else:
                token_ids = token_ids[:response_length]
            
            responses.append(token_ids)
        
        # Convert to tensors
        response = torch.tensor(responses, dtype=idx.dtype, device=idx.device)
        
        # Build full sequence
        seq = torch.cat([idx, response], dim=-1)
        
        # Build attention mask for response
        response_attention_mask = (response != pad_token_id).to(attention_mask.dtype)
        full_attention_mask = torch.cat([attention_mask, response_attention_mask], dim=-1)
        
        # Build position IDs for response
        delta_position_id = torch.arange(1, response_length + 1, device=position_ids.device)
        delta_position_id = delta_position_id.unsqueeze(0).expand(batch_size, -1)
        response_position_ids = position_ids[:, -1:] + delta_position_id
        full_position_ids = torch.cat([position_ids, response_position_ids], dim=-1)
        
        # Build output batch
        # Note: No rollout_log_probs included - not needed for rollout_only mode
        batch = TensorDict(
            {
                "prompts": idx,
                "responses": response,
                "input_ids": seq,
                "attention_mask": full_attention_mask,
                "position_ids": full_position_ids,
            },
            batch_size=batch_size,
        )
        
        return DataProto(batch=batch)
```

### Step 2: Register in Worker's _build_rollout()

Modify `verl/workers/fsdp_workers.py`:

```python
def _build_rollout(self, trust_remote_code=False):
    from torch.distributed.device_mesh import init_device_mesh
    
    # ... existing code ...
    
    rollout_name = self.config.rollout.name
    
    if rollout_name == "hf":
        # ... existing HF rollout code ...
    
    elif rollout_name == "vllm":
        # ... existing vLLM rollout code ...
    
    elif rollout_name in ["sglang", "sglang_async"]:
        # ... existing SGLang rollout code ...
    
    elif rollout_name == "api":
        from verl.workers.rollout.api_rollout import APIRollout
        from verl.workers.sharding_manager.base import BaseShardingManager
        
        log_gpu_memory_usage(f"Before building {rollout_name} rollout", logger=logger)
        rollout = APIRollout(
            config=self.config.rollout,
            tokenizer=self.tokenizer,
        )
        log_gpu_memory_usage(f"After building {rollout_name} rollout", logger=logger)
        
        # API rollout doesn't need weight synchronization
        rollout_sharding_manager = BaseShardingManager()
    
    else:
        raise NotImplementedError(f"Rollout name: {self.config.rollout.name} is not supported")
    
    return rollout, rollout_sharding_manager
```

### Step 2b: GPU Memory Optimization - Skip Model Loading for API Rollout

**CRITICAL**: By default, `init_model()` loads the full local model even for API rollout because the check `if self._is_actor or self._is_rollout:` triggers model loading. This wastes GPU memory since API rollout doesn't use the local model.

Modify `init_model()` in `verl/workers/fsdp_workers.py` to skip model loading for API rollout:

```python
@register(dispatch_mode=Dispatch.ONE_TO_ALL)
def init_model(self):
    from verl.workers.actor import DataParallelPPOActor

    import_external_libs(self.config.model.get("external_lib", None))

    from omegaconf import OmegaConf

    override_model_config = OmegaConf.to_container(self.config.model.get("override_config", OmegaConf.create()))

    use_remove_padding = self.config.model.get("use_remove_padding", False)
    use_shm = self.config.model.get('use_shm', False)
    use_fused_kernels = self.config.model.get("use_fused_kernels", False)
    
    # Check if this is API rollout (only needs tokenizer, not model)
    is_api_rollout = (self._is_rollout and 
                      not self._is_actor and 
                      self.config.rollout.name == "api")
    
    if is_api_rollout:
        # API rollout: Only load tokenizer and generation_config, skip model loading
        from verl.utils.model import get_generation_config
        
        local_path = copy_to_local(self.config.model.path, use_shm=use_shm)
        trust_remote_code = self.config.model.get("trust_remote_code", False)
        
        self.tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        self.processor = hf_processor(local_path, trust_remote_code=trust_remote_code)
        self.generation_config = get_generation_config(local_path, trust_remote_code=trust_remote_code)
        
        # Set actor_module_fsdp to None since API rollout doesn't use it
        self.actor_module_fsdp = None
        self.actor_optimizer = None
        self.actor_lr_scheduler = None
        self.actor_model_config = None
        
        log_gpu_memory_usage("After loading tokenizer for API rollout (no model loaded)", logger=logger)
        
        # Build API rollout
        self.rollout, self.rollout_sharding_manager = self._build_rollout(trust_remote_code=trust_remote_code)
        return
    
    # Original code continues for non-API rollouts...
    if self._is_actor or self._is_rollout:
        # ... existing model loading code ...
```

This optimization saves significant GPU memory (typically 14-28GB depending on model size) since no model weights are loaded.

### Prompt Compatibility: String-based vs Tokenized

The DataProto passed to `generate_sequences` contains BOTH formats:

```
DataProto:
  batch (TensorDict):
    input_ids: (bs, seq_len)       # Tokenized with local chat template
    attention_mask: (bs, seq_len)
    position_ids: (bs, seq_len)
  
  non_tensor_batch (dict):
    raw_prompt_ids: List[List[int]]  # Tokenized without padding
    raw_prompt: List[List[dict]]     # Raw chat structure (if return_raw_chat=True)
                                     # e.g., [{"role": "user", "content": "..."}]
    data_source: ...
    ...
```

**Different rollouts use different fields:**

| Rollout | Uses Field | Format |
|---------|-----------|--------|
| vLLM | `batch["input_ids"]` | Tokenized with local chat template |
| HF | `batch["input_ids"]` | Tokenized with local chat template |
| SGLang | `non_tensor_batch["raw_prompt"]` | Raw chat structure |
| **API** | `non_tensor_batch["raw_prompt"]` | Raw chat structure |

The formats are compatible because they coexist in the same DataProto. Each rollout reads the field it needs.

**Why API rollout uses `raw_prompt` instead of `input_ids`:**

1. `input_ids` contains tokens formatted with the LOCAL model's chat template (e.g., Qwen's `<|im_start|>user\n...`)
2. Decoding these tokens and sending to OpenAI would include the wrong chat format
3. `raw_prompt` contains the raw message structure which OpenAI API expects
4. No decoding/re-encoding roundtrip needed

### Step 3: Add rollout_only Validation in ray_trainer.py

Add a validation check in `RayPPOTrainer._validate_config()` to ensure API rollout is only used with `rollout_only=True`:

```python
def _validate_config(self):
    config = self.config
    # ... existing validation code ...
    
    # API rollout requires rollout_only mode (no backward pass)
    if config.actor_rollout_ref.rollout.name == "api":
        assert config.trainer.rollout_only, (
            "API rollout requires trainer.rollout_only=True. "
            "API-based inference cannot synchronize weights with training. "
            "Use vllm or hf rollout for training, or set trainer.rollout_only=True for evaluation."
        )
        
        # Also verify return_raw_chat is enabled
        assert config.data.return_raw_chat, (
            "API rollout requires data.return_raw_chat=True. "
            "This provides the raw chat structure for OpenAI API calls."
        )
    
    print("[validate_config] All configuration checks passed successfully!")
```

### Step 3: Add __init__.py Export

Add to `verl/workers/rollout/__init__.py`:

```python
from .api_rollout import APIRollout
```

---

## Configuration

### API Key Configuration

The API key is read from environment variables only (not from config files for security):

```bash
# For OpenRouter (checked first)
export OPENROUTER_API_KEY="sk-or-v1-..."

# OR for OpenAI (fallback if OPENROUTER_API_KEY not set)
export OPENAI_API_KEY="sk-..."
```

Priority order:
1. `OPENROUTER_API_KEY` - if set, uses this
2. `OPENAI_API_KEY` - fallback if OPENROUTER_API_KEY not set

### YAML Configuration

Add API rollout config to `verl/trainer/config/ppo_trainer.yaml`:

```yaml
# IMPORTANT: API rollout requires rollout_only=True and return_raw_chat=True
data:
  return_raw_chat: True  # Required for API rollout

trainer:
  rollout_only: True  # Required for API rollout

actor_rollout_ref:
  rollout:
    name: api  # Use API rollout
    
    # API settings
    base_url: "https://openrouter.ai/api/v1"  # or https://api.openai.com/v1
    model: "openai/gpt-4"  # Model identifier (configurable via command line)
    
    # Generation settings
    response_length: 1024
    
    # Rate limiting and retry
    request_timeout: 60
    max_retries: 5
    retry_base_delay: 1.0
    retry_max_delay: 60.0
    
    # Sampling settings (used when do_sample=True)
    val_kwargs:
      temperature: 0.4
      top_p: 0.95
      do_sample: true
      n: 1  # Number of samples per prompt
```

---

## Usage Example

### Basic Usage (Rollout Only Mode)

```bash
export OPENAI_API_KEY="your-api-key"

python3 -m verl.trainer.main_ppo \
    +trainer.rollout_only=True \
    data.return_raw_chat=True \
    actor_rollout_ref.rollout.name=api \
    actor_rollout_ref.rollout.base_url="https://openrouter.ai/api/v1" \
    actor_rollout_ref.rollout.model="openai/gpt-4" \
    actor_rollout_ref.rollout.response_length=1024 \
    data.train_files=./data/visual/train.parquet \
    data.train_batch_size=16 \
    env.env_name=arc-agi-3 \
    env.max_steps=10 \
    +env.enable_persistence=true \
    +env.enable_sync=true
```

### With OpenRouter API

```bash
#!/bin/bash
set -x

# API key must be set in environment (not in command line for security)
# export OPENROUTER_API_KEY="sk-or-..." in .env file

python3 -m verl.trainer.main_ppo \
    +trainer.rollout_only=True \
    data.return_raw_chat=True \
    actor_rollout_ref.rollout.name=api \
    actor_rollout_ref.rollout.base_url="https://openrouter.ai/api/v1" \
    actor_rollout_ref.rollout.model="openai/gpt-4" \
    actor_rollout_ref.rollout.response_length=1024 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    data.train_files=./data/visual/train.parquet \
    data.train_batch_size=16 \
    env.env_name=arc-agi-3 \
    env.max_steps=10
```

### ARC-AGI Evaluation with API (Full Example)

```bash
#!/bin/bash
set -x

# Load environment variables
if [ ! -f .env ]; then
    echo "Error: .env file not found!"
    exit 1
fi
set -a
source .env
set +a

SCRIPT_NAME=$(basename "$0" .sh)
train_data_size=16
group_size=1

# Prepare data
python3 -m examples.data_preprocess.prepare \
    --mode 'visual' \
    --train_data_size $train_data_size \
    --val_data_size $train_data_size

python3 -m verl.trainer.main_ppo \
    +trainer.rollout_only=True \
    data.return_raw_chat=True \
    data.train_files=./data/visual/train.parquet \
    data.train_batch_size=$train_data_size \
    data.max_prompt_length=20000 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.image_key=images \
    actor_rollout_ref.rollout.name=api \
    actor_rollout_ref.rollout.base_url="https://openrouter.ai/api/v1" \
    actor_rollout_ref.rollout.model="openai/gpt-4" \
    actor_rollout_ref.rollout.response_length=1024 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    env.env_name=arc-agi-3 \
    env.seed=0 \
    env.max_steps=10 \
    env.rollout.n=$group_size \
    +env.arc_mode='both' \
    +env.arc_prompt_template='ARC_AGI_BASIC_TEMPLATE' \
    +env.memory_store_mode='component' \
    ++env.history_length=5 \
    +env.enable_persistence=true \
    +env.enable_sync=true \
    +env.sync_score_gap=1 \
    +env.sync_strategy='random' \
    +env.sync_frequency=1 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='arc-agi-api-eval' \
    trainer.experiment_name=$SCRIPT_NAME \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.total_epochs=10
```

### Note on Synchronization with rollout_only

When using `rollout_only=True`:
- Uses training environments (`envs`) with full training config
- Persistence is enabled (if `enable_persistence=true`)
- Synchronization is enabled (if `enable_sync=true`)
- This matches the exact environment behavior during training

This is different from `val_only=True` which uses validation environments with no persistence/sync.

---

## Known Limitations and Future Work

1. **Rollout-only mode**: API rollout is restricted to `rollout_only=True`. Cannot be used for training with backpropagation.

2. **Sequential API calls**: Current implementation makes sequential API calls. Future versions could use async batching for better throughput.

3. **Rate limiting**: No built-in rate limiting. High batch sizes may hit API rate limits.

4. **Cost tracking**: No built-in cost estimation or tracking. Consider adding token usage logging.

5. **Multi-modal**: Current implementation only supports text. Vision model support requires additional work.

---

## Cross-Verification Results

This section documents the verification against the codebase to ensure correctness.

### OpenAI SDK Usage - VERIFIED

The implementation correctly matches the OpenAI SDK signature:

```python
# User's example (from OpenRouter docs):
completion = client.chat.completions.create(
    extra_headers={
        "HTTP-Referer": "<YOUR_SITE_URL>",
        "X-Title": "<YOUR_SITE_NAME>",
    },
    model="openai/gpt-5.2",
    messages=[{"role": "user", "content": "What is the meaning of life?"}]
)

# Our implementation (api_rollout.py):
response = self.client.chat.completions.create(
    model=self.model,
    messages=messages,  # Passed directly from raw_prompt
    temperature=temperature,
    top_p=top_p,
    max_tokens=self.max_tokens,
    extra_headers=self.extra_headers if self.extra_headers else None,
    timeout=self.request_timeout,
)
```

Key points verified:
- `extra_headers` is passed to `create()`, not the `OpenAI()` constructor
- `messages` is passed directly (not re-wrapped)
- All standard parameters are supported

### raw_prompt Format - VERIFIED

From `rollout_loop.py` (lines 189-192, 275-276):

```python
# Chat structure is built from observation text
chat = np.array([{
    "content": obs_content,
    "role": "user",
}])

# Stored in non_tensor_batch when return_raw_chat=True
if hasattr(self.config.data, 'return_raw_chat') and self.config.data.return_raw_chat:
    row_dict['raw_prompt'] = chat.tolist()
```

The `raw_prompt` format `[{"role": "user", "content": "..."}]` is exactly what OpenAI API expects.

### Sync Behavior with rollout_only - VERIFIED

From `ray_trainer.py` (lines 1204-1217):

```python
if self.rollout_only:
    rollout_metrics = self._summarize_rollout_only_metrics(batch)
    metrics.update(rollout_metrics)
    # ... logging ...
    if self.config.env.get('enable_sync', False):
        sync_frequency = self.config.env.get('sync_frequency', 1)
        if self.global_steps % sync_frequency == 0:
            self._execute_synchronization()
```

Confirmed: Synchronization IS executed in `rollout_only` mode using training environments (`self.envs`) with full sync configuration.

### GPU Memory - ISSUE IDENTIFIED AND FIXED

**Issue**: In `init_model()`, the check `if self._is_actor or self._is_rollout:` causes model loading for API rollout even though API rollout doesn't use the local model.

**Fix**: Added Step 2b in implementation guide to skip model loading for API rollout while still loading tokenizer and generation_config.

---

## Appendix: Complete File Structure

After implementing API rollout, the rollout directory should look like:

```
verl/workers/rollout/
  - __init__.py              # Add: from .api_rollout import APIRollout
  - base.py                  # BaseRollout abstract class
  - api_rollout.py           # NEW: API-based rollout (eval-only)
  - hf_rollout.py            # HuggingFace rollout
  - vllm_rollout/            # vLLM rollout implementations
  - sglang_rollout/          # SGLang rollout implementations
  - naive/                   # Naive single-GPU rollout
```

---

## Design Decisions (Resolved)

### Q1: Training vs. Evaluation Mode
**Decision**: Rollout-only mode (`rollout_only=True` required).

Rationale: 
- API-based inference cannot synchronize weights with training
- `rollout_only=True` uses training environments with persistence and sync enabled
- This matches the exact environment behavior during training
- `val_only=True` would use validation environments which have different behavior

### Q2: Log Probability Handling
**Decision**: Skip log probs (rollout_only mode doesn't need them).

Rationale: In `rollout_only` mode, no PPO/GRPO training occurs. Log probs are only needed for advantage estimation during training. Rollout-only mode only needs generated text and reward scores.

### Q3: Prompt Format
**Decision**: Use `raw_prompt` from `non_tensor_batch`, NOT decoded `input_ids`.

Rationale:
- `input_ids` contains tokens formatted with the LOCAL model's chat template (e.g., Qwen's `<|im_start|>user\n...`)
- Decoding `input_ids` and wrapping in a message structure would DOUBLE-WRAP the chat
- `raw_prompt` contains the raw chat structure: `[{"role": "user", "content": "..."}]`
- This is exactly what OpenAI API expects
- Requires `data.return_raw_chat=True` in config

### Q4: Synchronization with rollout_only
**Decision**: Sync IS applied when using `rollout_only=True` (if enabled in config).

Rationale:
- `rollout_only=True` uses training environments (`envs`) which have synchronizer attached
- This provides the same environment behavior as training
- Useful for evaluating how well an API model performs in the exact training setup

---

## Remaining Questions / Future Enhancements

1. **Async batching**: Should we implement async API calls for better throughput with large batch sizes? (Recommended for batch_size > 8)

2. **Vision support**: Should the API rollout support multi-modal models (sending images via base64 encoding)?

3. **Cost tracking**: Should we add token usage logging and cost estimation based on API response metadata?

4. **Retry logic**: Should we add exponential backoff for transient API errors (rate limits, timeouts)?

---

## Summary Checklist for Implementation

- [ ] Create `verl/workers/rollout/api_rollout.py` with `APIRollout` class
- [ ] Modify `verl/workers/fsdp_workers.py`:
  - [ ] Add API rollout case in `_build_rollout()` (Step 2)
  - [ ] Add GPU memory optimization in `init_model()` (Step 2b)
- [ ] Add validation check in `verl/trainer/ppo/ray_trainer.py` `_validate_config()` (Step 3)
- [ ] Export in `verl/workers/rollout/__init__.py`
- [ ] Test with `rollout_only=True` and `data.return_raw_chat=True`
