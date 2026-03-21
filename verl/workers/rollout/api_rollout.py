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
from typing import List, Dict

import numpy as np
import torch
from omegaconf import DictConfig
from openai import OpenAI, RateLimitError, APITimeoutError, APIConnectionError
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
        
        # do_sample may not be set in meta_info, default to True
        if "do_sample" in prompts.meta_info:
            do_sample = prompts.meta_info["do_sample"]
        else:
            do_sample = True
        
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
