# Dynamic Environment Scaling - Implementation Guide

This guide provides the essential code and configuration for implementing dynamic environment scaling in verl-agent.

## Design Overview

- **Strategy**: Pre-allocate all workers (up to `max_envs`) at initialization, activate/deactivate as needed
- **Scaling behavior**: Exponential growth (2 -> 4 -> 8 -> 16 -> ... -> max_envs)
- **Sync mechanism**: Reuse existing `EnvironmentSynchronizer._synchronize_single_env()`

---

## Configuration

### New Config Arguments

```yaml
env:
  enable_dynamic_env: true   # Enable dynamic scaling (default: false)
  initial_env_num: 2         # Active envs at step 1 (default: max_envs)
  # max_envs = train_data_size * group_size (derived, not configured)
```

### Shell Script Example

```bash
python3 -m verl.trainer.main_ppo \
    +env.enable_dynamic_env=true \
    +env.initial_env_num=2 \
    data.train_batch_size=128 \
    env.rollout.n=1
```

### Scaling Schedule

When `enable_dynamic_env=true` and `initial_env_num=2`:

| Step | Active | New Added |
|------|--------|-----------|
| 1    | 2      | -         |
| 2    | 4      | 2         |
| 3    | 8      | 4         |
| 4    | 16     | 8         |
| 5    | 32     | 16        |
| 6    | 64     | 32        |
| 7    | 128    | 64        |
| 8+   | 128    | 0 (max)   |

---

## File 1: `agent_system/environments/env_package/arcagi/envs.py`

### ARCEnv: Add close_scorecard()

```python
class ARCEnv:
    def close_scorecard(self):
        """Close the current scorecard via API call."""
        if self.card_id is not None:
            self.session.post(
                f"{self.root_url}/api/scorecard/close",
                json={"card_id": self.card_id},
                timeout=10
            )
            self.card_id = None
    
    def _open_scorecard(self):
        """Open a new scorecard session."""
        self.close_scorecard()  # Close existing first
        self._initialize_session()
        self.session.cookies.clear()
        # ... rest unchanged
```

### ARCWorker: Add new methods

```python
class ARCWorker:
    def __init__(self, mode, env_kwargs):
        self.mode = mode
        self.env_kwargs = env_kwargs
        self.env = ARCEnv(mode, **env_kwargs)
    
    def is_ready(self) -> bool:
        """Check if worker is properly initialized."""
        return self.env is not None and self.env.session is not None
    
    def close_scorecard(self):
        """Close scorecard (called during scale down)."""
        self.env.close_scorecard()
```

### ARCMultiProcessEnv: Modify for dynamic scaling

```python
class ARCMultiProcessEnv(gym.Env):
    def __init__(self, ..., max_envs=None, initial_envs=None):
        self.num_processes = env_num * group_n
        self.max_envs = max_envs or self.num_processes
        self.active_env_count = initial_envs or self.num_processes
        
        # Pre-allocate ALL workers
        for i in range(self.max_envs):
            worker = env_worker.remote(self.mode, env_kwargs)
            self.workers.append(worker)
        
        # Verify all workers initialized
        self._verify_workers_initialized()
    
    def _verify_workers_initialized(self):
        init_futures = [w.is_ready.remote() for w in self.workers]
        results = ray.get(init_futures)
        failed = [i for i, r in enumerate(results) if not r]
        if failed:
            raise RuntimeError(f"Failed to initialize workers: {failed}")
    
    def activate_worker(self, worker_id: int):
        """Activate a pre-allocated inactive worker."""
        worker = self.workers[worker_id]
        obs, info = ray.get(worker.reset.remote(seed=0, skip_reset=False))
        return obs, info
    
    def add_environments(self, count: int) -> List[int]:
        """Activate additional environments from the pre-allocated pool."""
        new_env_ids = []
        for i in range(count):
            new_id = self.active_env_count + i
            if new_id >= self.max_envs:
                raise ValueError(f"Cannot add env {new_id}: max_envs={self.max_envs}")
            self.activate_worker(new_id)
            new_env_ids.append(new_id)
        self.active_env_count += count
        return new_env_ids
    
    def remove_environments(self, count: int) -> List[int]:
        """Deactivate environments with scorecard cleanup."""
        removed_ids = []
        for i in range(count):
            removed_id = self.active_env_count - 1 - i
            # Close scorecard before deactivating
            ray.get(self.workers[removed_id].close_scorecard.remote())
            removed_ids.append(removed_id)
        self.active_env_count -= count
        return removed_ids
    
    def step(self, actions, action_data_list):
        """Only step active environments."""
        assert len(actions) == self.active_env_count
        futures = []
        for i in range(self.active_env_count):
            future = self.workers[i].step.remote(actions[i], action_data_list[i])
            futures.append(future)
        results = ray.get(futures)
        # ... process results
    
    def reset(self, skip_reset=False):
        """Only reset active environments."""
        futures = []
        for i in range(self.active_env_count):
            future = self.workers[i].reset.remote(seeds[i], skip_reset=skip_reset)
            futures.append(future)
        results = ray.get(futures)
        # ... process results
```

---

## File 2: `agent_system/memory/memory.py`

```python
class SimpleMemory(BaseMemory):
    def __init__(self, batch_size=None, max_batch_size=None):
        self.batch_size = batch_size
        self.max_batch_size = max_batch_size or batch_size
        self._data = [[] for _ in range(self.max_batch_size)] if self.max_batch_size else None
    
    def expand(self, additional_count: int):
        """Expand memory capacity for new environments."""
        for _ in range(additional_count):
            self._data.append([])
        self.batch_size += additional_count
    
    def shrink(self, count: int):
        """Shrink memory capacity (removes from end)."""
        for _ in range(count):
            if len(self._data) > 0:
                self._data.pop()
        self.batch_size = len(self._data)
```

---

## File 3: `agent_system/environments/synchronizer.py`

```python
class EnvironmentSynchronizer:
    def __init__(self, num_envs: int, config, max_envs: int = None):
        self.num_envs = num_envs
        self.max_envs = max_envs or num_envs
        self.config = config
        
        # Pre-allocate for max capacity
        self._action_sequences = {i: [] for i in range(self.max_envs)}
        self._current_scores = {i: 0 for i in range(self.max_envs)}
        self._current_states = {i: "NOT_PLAYED" for i in range(self.max_envs)}
    
    def add_environments(self, new_env_ids: List[int], source_env_ids: List[int], 
                         env_manager, training_step: int):
        """Add new environments and sync them to sources."""
        if len(source_env_ids) == 1:
            source_env_ids = source_env_ids * len(new_env_ids)
        
        self.num_envs = max(self.num_envs, max(new_env_ids) + 1)
        
        for new_id, source_id in zip(new_env_ids, source_env_ids):
            env_manager.reset_single_env(new_id)
            env_manager.memory.clear_single_env(new_id)
            self._synchronize_single_env(new_id, source_id, env_manager, training_step)
    
    def remove_environments(self, env_ids: List[int]):
        """Mark environments as inactive."""
        remaining_ids = set(range(self.num_envs)) - set(env_ids)
        self.num_envs = max(remaining_ids) + 1 if remaining_ids else 0
    
    def evaluate_sync_policy(self, sync_score_gap, sync_strategy='random'):
        """Only consider active environments."""
        scores = {env_id: self._current_scores[env_id] for env_id in range(self.num_envs)}
        # ... rest unchanged
```

---

## File 4: `agent_system/environments/arc_env_manager.py`

```python
class ARCEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config, max_envs=None):
        super().__init__(envs, projection_f, config)
        self.max_envs = max_envs or self.envs.num_processes
        
        # Pre-allocate state lists to max capacity
        self.current_obs = [None] * self.max_envs
        self.current_states = ["NOT_PLAYED"] * self.max_envs
        self.previous_info_list = [{}] * self.max_envs
        self.pre_obs = [None] * self.max_envs
    
    @property
    def active_env_count(self) -> int:
        return self.envs.active_env_count
    
    def scale_up(self, new_env_ids: List[int], source_env_ids: List[int]):
        """Activate new environments and sync them to sources."""
        for new_id, source_id in zip(new_env_ids, source_env_ids):
            self.envs.activate_worker(new_id)
            self.memory.expand(1)
            self.synchronizer.add_environments(
                new_env_ids=[new_id],
                source_env_ids=[source_id],
                env_manager=self,
                training_step=self.current_training_step
            )
    
    def scale_down(self, count: int) -> List[int]:
        """Remove environments from active set."""
        removed_ids = self.envs.remove_environments(count)
        self.memory.shrink(count)
        self.synchronizer.remove_environments(removed_ids)
        return removed_ids
```

---

## File 5: `verl/trainer/ppo/ray_trainer.py`

```python
class RayPPOTrainer:
    def __init__(self, ...):
        # ... existing init ...
        
        # Dynamic scaling state
        self.enable_dynamic_env = self.config.env.get('enable_dynamic_env', False)
        self.initial_env_num = self.config.env.get('initial_env_num', None)
        self.max_envs = self.config.data.train_batch_size * self.config.env.rollout.n
        
        if self.enable_dynamic_env:
            self.initial_env_num = self.initial_env_num or 2
            self.current_active_envs = self.initial_env_num
        else:
            self.current_active_envs = self.max_envs
    
    def _compute_scale_up_count(self) -> int:
        """Compute how many environments to add (exponential doubling)."""
        if not self.enable_dynamic_env or self.current_active_envs >= self.max_envs:
            return 0
        target = min(self.current_active_envs * 2, self.max_envs)
        return target - self.current_active_envs
    
    def _execute_scale_up(self, count: int):
        """Activate new workers and sync them."""
        if count <= 0:
            return
        
        new_env_ids = list(range(self.current_active_envs, self.current_active_envs + count))
        source_env_ids = [random.randint(0, self.current_active_envs - 1) for _ in new_env_ids]
        
        self.envs.scale_up(new_env_ids=new_env_ids, source_env_ids=source_env_ids)
        self.current_active_envs += count
    
    def _adjust_batch_for_active_envs(self, gen_batch):
        """Truncate batch to match active environment count."""
        if not self.enable_dynamic_env:
            return gen_batch
        batch_size = len(gen_batch.batch['input_ids'])
        if batch_size <= self.current_active_envs:
            return gen_batch
        return gen_batch[:self.current_active_envs]
    
    def fit(self):
        # ... existing setup ...
        
        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                
                # === DYNAMIC SCALING HOOK ===
                if self.global_steps > 1:
                    scale_count = self._compute_scale_up_count()
                    if scale_count > 0:
                        self._execute_scale_up(scale_count)
                # ============================
                
                gen_batch = self._adjust_batch_for_active_envs(gen_batch)
                
                gen_batch_output = self.traj_collector.multi_turn_loop(
                    gen_batch=gen_batch,
                    actor_rollout_wg=self.actor_rollout_wg,
                    envs=self.envs,
                    is_train=True,
                    global_step=self.global_steps,
                )
                # ... rest unchanged
```

---

## File 6: `verl/trainer/main_ppo.py`

```python
def validate_dynamic_env_config(config):
    """Validate dynamic environment scaling configuration."""
    enable_dynamic_env = config.env.get('enable_dynamic_env', False)
    if not enable_dynamic_env:
        return
    
    initial_env_num = config.env.get('initial_env_num', None)
    max_envs = config.data.train_batch_size * config.env.rollout.n
    
    if initial_env_num is not None:
        assert initial_env_num >= 1
        assert initial_env_num <= max_envs
        
        if initial_env_num & (initial_env_num - 1) != 0:
            logger.warning(f"initial_env_num ({initial_env_num}) is not power of 2")
```

---

## Sync Flow Summary

When scaling from 4 to 8 environments:

```
scale_up(new_env_ids=[4,5,6,7], source_env_ids=[random from 0-3])
    |
    +-- For each new_id:
          |
          +-- envs.activate_worker(new_id)
          |     +-- worker.reset() -> opens scorecard via POST /api/scorecard/open
          |
          +-- memory.expand(1)
          |
          +-- synchronizer.add_environments()
                +-- _synchronize_single_env(target=new_id, source=source_id)
                      +-- reset_single_env() -> opens new scorecard
                      +-- replay_actions_on_env() -> POST /api/cmd/{ACTION} for each action
                      +-- copy_env_state() -> copy memory (no HTTP)
```

---

## TODO Checklist

### Critical Tasks

| File | Task |
|------|------|
| `envs.py` | Add `ARCEnv.close_scorecard()` |
| `envs.py` | Modify `ARCEnv._open_scorecard()` to close first |
| `envs.py` | Add `ARCWorker.is_ready()` and `close_scorecard()` |
| `envs.py` | Add `ARCMultiProcessEnv.active_env_count`, `max_envs` |
| `envs.py` | Add `activate_worker()`, `add_environments()`, `remove_environments()` |
| `envs.py` | Modify `step()` and `reset()` to use `active_env_count` |
| `memory.py` | Add `max_batch_size` to `__init__` |
| `memory.py` | Add `expand()` and `shrink()` methods |
| `synchronizer.py` | Add `max_envs` to `__init__`, pre-allocate dicts |
| `synchronizer.py` | Add `add_environments()` and `remove_environments()` |
| `arc_env_manager.py` | Add `max_envs`, `scale_up()`, `scale_down()` |
| `ray_trainer.py` | Add dynamic scaling config and hooks |
| `main_ppo.py` | Add `validate_dynamic_env_config()` |

---

## Key Invariants

1. **Always sync after activation** - Never use inactive worker directly
2. **Always reset before first use** - Inactive workers have no scorecard
3. **Close scorecards on scale down** - Prevents orphaned server-side state
4. **Use `active_env_count` not `num_processes`** - For step/reset operations
5. **Pre-allocate all data structures to `max_envs`** - Memory, synchronizer, manager

