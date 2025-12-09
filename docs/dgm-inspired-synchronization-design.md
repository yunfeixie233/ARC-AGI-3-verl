# DGM-Inspired Environment Synchronization Design Document

## Executive Summary

**Goal**: Replace the current greedy environment synchronization mechanism with a DGM-inspired selection algorithm that balances exploitation (favoring high-scoring environments) with exploration (favoring less-visited/less-synced environments).

**Key Insight from DGM**: The Darwin Godel Machine paper introduces a "novelty bonus" term that prevents over-exploitation of high-performing agents. If an agent (or in our case, an environment state) has been used/synced many times, it should receive a lower selection priority even if its score is high.

**Core Change**: Instead of always syncing underperformers to the highest-scoring environment, we use a probabilistic selection mechanism inspired by DGM's parent selection algorithm.

---

## Part 1: Understanding the DGM Paper's Parent Selection

### 1.1 DGM Paper Overview

The Darwin Godel Machine (DGM) is a self-improving system that maintains an **archive of coding agents** and iteratively selects which agents should "self-modify" to produce new children. The key challenge is balancing:

1. **Exploitation**: Agents that score well should be selected more often
2. **Exploration**: Agents that haven't been used as parents should get a chance

### 1.2 Parent Selection Algorithm (Appendix C.2)

At each DGM iteration t, given an archive of agents A^t = {a_1, a_2, ..., a_N}:

**Step 1: Filter Eligible Agents**
```
E^t = { a_i in A^t : alpha_i < 1 }
```
Only agents with non-perfect performance are eligible.

**Step 2: Compute Performance Score**
```
alpha_i = performance(a_i)  # Fraction of tasks solved (0 to 1)
```

**Step 3: Sigmoid-Scaled Performance**
```
s_i = 1 / (1 + exp(-lambda * (alpha_i - alpha_0)))
```
Where:
- lambda = 10 (steepness of sigmoid)
- alpha_0 = 0.5 (midpoint at 50% performance)

This sharply distinguishes agents above vs below 50% performance.

**Step 4: Novelty Bonus (KEY INSIGHT)**
```
n_i = functioning_children_count(a_i)  # How many children this agent has produced
h_i = 1 / (1 + n_i)                    # Novelty bonus
```

Interpretation:
- n_i = 0 (no children) -> h_i = 1 (maximum bonus)
- n_i = 9 (many children) -> h_i = 0.1 (low bonus)

**This is the key mechanism that prevents over-exploitation**: Agents that have been heavily used as parents get a lower selection probability.

**Step 5: Combined Weight**
```
w_i = s_i * h_i
```

**Step 6: Selection Probability**
```
p_i = w_i / sum(w_j for all j)
```

**Step 7: Sample Parents**
Sample k parents with replacement from Categorical(p_i).

### 1.3 Why This Matters for verl-agent

The DGM insight directly applies to environment synchronization:
- **Current approach**: Always sync to the highest-scoring environment (greedy)
- **Problem**: This collapses diversity; all environments end up copying the same high-scorer
- **DGM solution**: Give less-visited states a bonus, maintaining exploration diversity

---

## Part 2: Understanding Current verl-agent Synchronization

### 2.1 Current Greedy Synchronization

The current implementation (documented in `environment-synchronization-design.md`) uses a simple greedy policy:

```python
def evaluate_sync_policy(sync_score_gap, sync_strategy='random'):
    # Get current scores
    scores = {env_id: self._current_scores[env_id] for env_id in self._current_scores}
    
    # Find highest score(s)
    max_score = max(scores.values())
    high_performers = [env_id for env_id, score in scores.items() if score == max_score]
    
    # Identify underperformers
    underperformers = [
        env_id for env_id, score in scores.items() 
        if (max_score - score) >= sync_score_gap
    ]
    
    # Create sync mapping - underperformers sync to high performers
    sync_mapping = {}
    for target_id in underperformers:
        source_id = random.choice(high_performers)  # Random among top scorers
        sync_mapping[target_id] = source_id
    
    return sync_mapping
```

### 2.2 Problems with Greedy Approach

1. **Diversity Collapse**: All low-scoring environments sync to the same high-scorer(s), eliminating exploration
2. **Over-exploitation**: A single "lucky" high-scoring environment dominates all syncs
3. **No Exploration Incentive**: Environments that haven't been synced-to don't get any bonus
4. **Stuck in Local Optima**: The system converges to a narrow trajectory without exploring alternatives

### 2.3 Tree Structure Analogy

In DGM, agents form a tree:
- Each node is an agent
- Edges connect parent -> child (self-modification)
- The archive grows as a forest of trees

In verl-agent with synchronization:
- Each environment can be thought of as a node
- Syncing env_A to env_B is like creating a "child" of env_B
- We want to maintain multiple branches (diverse exploration paths)

---

## Part 3: DGM-Inspired Synchronization Design

### 3.1 Core Concepts Mapping

| DGM Concept | verl-agent Analog |
|-------------|-------------------|
| Agent archive | Pool of n parallel environments |
| Performance alpha_i | Environment score (level achieved) |
| Children count n_i | Sync count (times this env was synced-to) |
| Parent selection | Sync source selection |
| Self-modification | Action replay during sync |

### 3.2 New State Tracking

We need to track additional metadata for each environment:

```python
@dataclass
class EnvironmentSyncState:
    env_id: int
    current_score: int                 # alpha_i in DGM terms
    sync_to_count: int = 0             # n_i: How many times this env was synced-to (as source)
    sync_from_count: int = 0           # How many times this env was synced-from (as target)
    visit_count: int = 0               # Alternative: Total visits/exploration depth
    action_sequence: List[str] = None  # Action history for replay
    state: str = "PLAYING"             # Current game state
    
    # History for analysis
    score_history: List[int] = None    # Score progression across training steps
    sync_history: List[SyncEvent] = None  # Record of all sync events
```

### 3.3 DGM-Inspired Selection Algorithm

```python
class DGMInspiredSynchronizer:
    """
    Synchronization policy inspired by DGM's parent selection algorithm.
    
    Key differences from greedy approach:
    1. Probabilistic selection instead of deterministic
    2. Novelty bonus for less-synced-to environments
    3. Sigmoid scaling to sharpen performance differences
    """
    
    def __init__(
        self,
        num_envs: int,
        config,
        lambda_param: float = 10.0,     # Sigmoid steepness (from DGM)
        alpha_0: float = 0.5,           # Sigmoid midpoint (normalized)
        use_visit_count: bool = True,   # Use visit count as novelty factor
        novelty_weight: float = 1.0,    # Weight for novelty bonus
    ):
        self.num_envs = num_envs
        self.config = config
        self.lambda_param = lambda_param
        self.alpha_0 = alpha_0
        self.use_visit_count = use_visit_count
        self.novelty_weight = novelty_weight
        
        # State tracking per environment
        self._env_states = {
            i: EnvironmentSyncState(env_id=i, current_score=0)
            for i in range(num_envs)
        }
        
        # Sync count tracking
        self._sync_to_counts = {i: 0 for i in range(num_envs)}   # Times synced-to
        self._visit_counts = {i: 0 for i in range(num_envs)}     # Total visits
    
    def _normalize_score(self, score: int, max_possible_score: int = 10) -> float:
        """
        Normalize score to [0, 1] range for sigmoid scaling.
        
        Args:
            score: Raw environment score
            max_possible_score: Maximum achievable score (e.g., 10 for ARC-AGI)
            
        Returns:
            Normalized score in [0, 1]
        """
        return min(1.0, score / max_possible_score)
    
    def _sigmoid_scaled_performance(self, alpha: float) -> float:
        """
        Apply sigmoid scaling to normalized performance (s_i in DGM).
        
        s_i = 1 / (1 + exp(-lambda * (alpha_i - alpha_0)))
        
        This sharply distinguishes above/below midpoint performance.
        """
        import math
        exponent = -self.lambda_param * (alpha - self.alpha_0)
        return 1.0 / (1.0 + math.exp(exponent))
    
    def _novelty_bonus(self, env_id: int) -> float:
        """
        Compute novelty bonus (h_i in DGM) based on sync-to count or visit count.
        
        h_i = 1 / (1 + n_i)
        
        Environments that have been synced-to many times get lower bonus.
        """
        if self.use_visit_count:
            n_i = self._visit_counts[env_id]
        else:
            n_i = self._sync_to_counts[env_id]
        
        return 1.0 / (1.0 + n_i)
    
    def _compute_selection_weights(
        self,
        candidate_env_ids: List[int],
        max_possible_score: int = 10
    ) -> Dict[int, float]:
        """
        Compute selection weights for candidate sync sources.
        
        Combines:
        1. Sigmoid-scaled performance (s_i): Favor high-scoring envs
        2. Novelty bonus (h_i): Favor less-synced-to envs
        
        w_i = s_i * h_i
        p_i = w_i / sum(w_j)
        """
        weights = {}
        
        for env_id in candidate_env_ids:
            score = self._env_states[env_id].current_score
            
            # Step 1: Normalize score
            alpha = self._normalize_score(score, max_possible_score)
            
            # Step 2: Sigmoid-scaled performance
            s_i = self._sigmoid_scaled_performance(alpha)
            
            # Step 3: Novelty bonus
            h_i = self._novelty_bonus(env_id)
            
            # Step 4: Combined weight
            w_i = s_i * (h_i ** self.novelty_weight)  # Allow tuning novelty importance
            
            weights[env_id] = w_i
        
        # Normalize to probabilities
        total_weight = sum(weights.values())
        if total_weight > 0:
            probabilities = {k: v / total_weight for k, v in weights.items()}
        else:
            # Uniform if all weights are zero
            probabilities = {k: 1.0 / len(weights) for k in weights}
        
        return probabilities
    
    def evaluate_sync_policy(
        self,
        sync_score_gap: int,
        max_possible_score: int = 10
    ) -> Dict[int, int]:
        """
        Determine which environments should be synchronized and to which targets.
        
        DGM-inspired approach:
        1. Identify underperformers (score < max_score - gap)
        2. Identify high performers (potential sync sources)
        3. Use probabilistic selection with novelty bonus for source selection
        
        Args:
            sync_score_gap: Score difference threshold for triggering sync
            max_possible_score: Maximum achievable score
        
        Returns:
            Dict mapping {target_env_id: source_env_id}
        """
        scores = {env_id: state.current_score for env_id, state in self._env_states.items()}
        
        if not scores:
            return {}
        
        max_score = max(scores.values())
        
        # Step 1: Identify underperformers (targets for sync)
        underperformers = [
            env_id for env_id, score in scores.items()
            if (max_score - score) >= sync_score_gap
        ]
        
        if not underperformers:
            return {}  # No sync needed
        
        # Step 2: Identify potential sync sources (high performers)
        # Unlike DGM which excludes perfect agents, we include all non-underperformers
        sync_sources = [
            env_id for env_id, score in scores.items()
            if (max_score - score) < sync_score_gap
        ]
        
        if not sync_sources:
            return {}  # No valid sources
        
        # Step 3: Compute selection probabilities for sources (DGM-inspired)
        source_probabilities = self._compute_selection_weights(
            sync_sources, max_possible_score
        )
        
        # Step 4: Probabilistically select source for each underperformer
        sync_mapping = {}
        import random
        
        for target_id in underperformers:
            # Sample source based on DGM-inspired probabilities
            source_ids = list(source_probabilities.keys())
            source_probs = [source_probabilities[sid] for sid in source_ids]
            
            # Random weighted selection
            selected_source = random.choices(source_ids, weights=source_probs, k=1)[0]
            sync_mapping[target_id] = selected_source
        
        return sync_mapping
    
    def execute_sync(
        self,
        sync_mapping: Dict[int, int],
        envs  # ARCMultiProcessEnv
    ) -> Dict[str, Any]:
        """
        Execute synchronization and update tracking counters.
        """
        stats = {
            'success': 0,
            'failed': 0,
            'sync_to_counts': {},
            'novelty_bonuses': {}
        }
        
        for target_id, source_id in sync_mapping.items():
            # Perform actual sync (replay actions)
            success = self._sync_single_env(target_id, source_id, envs)
            
            if success:
                stats['success'] += 1
                # Update sync-to count for source (it was used as sync target)
                self._sync_to_counts[source_id] += 1
                # Update visit count (both target and source)
                self._visit_counts[source_id] += 1
                self._visit_counts[target_id] += 1
            else:
                stats['failed'] += 1
        
        # Record current novelty bonuses for logging
        for env_id in range(self.num_envs):
            stats['novelty_bonuses'][env_id] = self._novelty_bonus(env_id)
            stats['sync_to_counts'][env_id] = self._sync_to_counts[env_id]
        
        return stats
    
    def _sync_single_env(
        self,
        target_id: int,
        source_id: int,
        envs
    ) -> bool:
        """
        Synchronize a single environment by replaying source's action sequence.
        """
        # Get source's action sequence
        source_state = self._env_states[source_id]
        action_sequence = source_state.action_sequence or []
        
        if not action_sequence:
            return False
        
        # Reset target environment
        envs.reset_single_env(target_id)
        
        # Replay action sequence
        for text_action in action_sequence:
            envs.step_single_env(target_id, text_action)
        
        # Verify sync success
        target_score = self._env_states[target_id].current_score
        source_score = source_state.current_score
        
        return target_score == source_score
    
    def record_action(self, env_id: int, text_action: str):
        """Record action for replay capability."""
        state = self._env_states[env_id]
        if state.action_sequence is None:
            state.action_sequence = []
        state.action_sequence.append(text_action)
    
    def update_score(self, env_id: int, score: int, state: str):
        """Update environment's current score and state."""
        self._env_states[env_id].current_score = score
        self._env_states[env_id].state = state
    
    def increment_visit_count(self, env_id: int):
        """Increment visit count when environment takes an action."""
        self._visit_counts[env_id] += 1
    
    def reset_env_state(self, env_id: int):
        """Reset an environment's tracking state (called on full reset)."""
        self._env_states[env_id].current_score = 0
        self._env_states[env_id].action_sequence = []
        self._env_states[env_id].state = "PLAYING"
        # Note: We do NOT reset sync_to_count or visit_count - these persist across resets
```

---

## Part 4: Extended Selection Strategies

### 4.1 Strategy Comparison

| Strategy | Description | Use Case |
|----------|-------------|----------|
| `greedy` | Always sync to highest scorer | Fast convergence, low diversity |
| `dgm_novelty` | DGM-inspired with novelty bonus | Balanced exploration-exploitation |
| `ucb_style` | Upper Confidence Bound approach | Strong exploration guarantee |
| `thompson` | Thompson Sampling | Bayesian exploration |

### 4.2 UCB-Style Selection (Alternative)

For those familiar with multi-armed bandits, we can also use UCB-style exploration:

```python
def _ucb_score(self, env_id: int, score: int, total_steps: int) -> float:
    """
    Upper Confidence Bound style selection.
    
    UCB = exploitation_term + exploration_bonus
    """
    n_i = self._sync_to_counts[env_id]
    
    # Exploitation: normalized score
    exploitation = self._normalize_score(score)
    
    # Exploration: sqrt(log(N) / n_i), where N = total training steps
    import math
    if n_i == 0:
        exploration = float('inf')  # Never synced-to, infinite exploration value
    else:
        exploration = math.sqrt(2 * math.log(total_steps + 1) / n_i)
    
    return exploitation + self.exploration_weight * exploration
```

### 4.3 Thompson Sampling Selection (Alternative)

```python
def _thompson_sample(self, env_id: int) -> float:
    """
    Thompson Sampling: Sample from posterior belief about each env's value.
    
    Model each env's "true value" as Beta(alpha, beta) distribution.
    """
    import random
    
    # Use sync successes and failures to update beliefs
    alpha = 1 + self._sync_successes[env_id]  # Prior + successes
    beta = 1 + self._sync_failures[env_id]     # Prior + failures
    
    # Sample from Beta distribution
    return random.betavariate(alpha, beta)
```

---

## Part 5: Configuration Parameters

### 5.1 New Configuration Options

```yaml
env:
  # Existing parameters
  enable_persistence: true
  enable_sync: true
  sync_score_gap: 2
  
  # NEW: DGM-inspired sync parameters
  sync_selection_strategy: 'dgm_novelty'  # 'greedy', 'dgm_novelty', 'ucb_style', 'thompson'
  
  # DGM-specific parameters
  dgm_lambda: 10.0             # Sigmoid steepness (higher = sharper distinction)
  dgm_alpha_0: 0.5             # Sigmoid midpoint (normalized score)
  dgm_use_visit_count: true    # Use visit count instead of sync-to count
  dgm_novelty_weight: 1.0      # Weight for novelty bonus (h_i^weight)
  
  # UCB-specific parameters (if sync_selection_strategy == 'ucb_style')
  ucb_exploration_weight: 0.5  # Balance exploitation vs exploration
  
  # Common parameters
  sync_max_possible_score: 10  # Maximum achievable score in environment
  sync_keep_history_steps: 10  # Keep action sequences from last N training steps
```

### 5.2 Parameter Tuning Guidelines

**`dgm_lambda` (Sigmoid Steepness)**
- **Higher values (e.g., 20)**: Sharp distinction between above/below midpoint
- **Lower values (e.g., 5)**: Smoother transition, less aggressive selection
- **Default: 10** (from DGM paper)

**`dgm_alpha_0` (Sigmoid Midpoint)**
- **Higher values (e.g., 0.7)**: Only very high scorers get significant weight
- **Lower values (e.g., 0.3)**: Even moderate scorers get good weight
- **Default: 0.5** (neutral midpoint)

**`dgm_novelty_weight` (Novelty Importance)**
- **Higher values (e.g., 2.0)**: Strong exploration incentive
- **Lower values (e.g., 0.5)**: Weak exploration, more exploitation-focused
- **Value 0.0**: Disables novelty bonus entirely (pure performance-based)
- **Default: 1.0** (balanced)

---

## Part 6: Integration Points

### 6.1 Trainer Integration

```python
# In RayPPOTrainer.fit()

def _perform_dgm_sync(self):
    """Perform DGM-inspired synchronization between training steps."""
    
    if not self.config.env.get('enable_sync', False):
        return {}
    
    strategy = self.config.env.get('sync_selection_strategy', 'greedy')
    
    if strategy == 'dgm_novelty':
        sync_mapping = self.synchronizer.evaluate_sync_policy(
            sync_score_gap=self.config.env.sync_score_gap,
            max_possible_score=self.config.env.get('sync_max_possible_score', 10)
        )
    else:
        # Fall back to original greedy implementation
        sync_mapping = self._greedy_sync_policy()
    
    if len(sync_mapping) == 0:
        return {'synced': 0}
    
    # Execute sync
    stats = self.synchronizer.execute_sync(sync_mapping, self.envs)
    
    # Log novelty bonuses to wandb
    if wandb.run is not None:
        for env_id, bonus in stats['novelty_bonuses'].items():
            wandb.log({
                f'sync/env_{env_id}_novelty_bonus': bonus,
                f'sync/env_{env_id}_sync_to_count': stats['sync_to_counts'][env_id]
            }, step=self.global_steps)
    
    return stats
```

### 6.2 Rollout Integration

```python
# In TrajectoryCollector.vanilla_multi_turn_loop()

# After each action, increment visit count
if hasattr(envs, 'synchronizer') and envs.synchronizer is not None:
    for env_idx in range(batch_size):
        envs.synchronizer.increment_visit_count(env_idx)
```

---

## Part 7: Metrics and Logging

### 7.1 New Wandb Metrics

**Per-Environment Metrics**:
- `sync/env_{i}_score`: Current score
- `sync/env_{i}_novelty_bonus`: Current h_i value
- `sync/env_{i}_sync_to_count`: Times synced-to
- `sync/env_{i}_visit_count`: Total visits
- `sync/env_{i}_selection_prob`: Current selection probability

**Aggregate Metrics**:
- `sync/num_synced`: Environments synchronized this step
- `sync/avg_novelty_bonus`: Average novelty bonus across envs
- `sync/novelty_entropy`: Entropy of novelty distribution (diversity measure)
- `sync/selection_prob_entropy`: Entropy of selection probabilities
- `sync/max_sync_to_count`: Most-synced-to environment's count
- `sync/min_sync_to_count`: Least-synced-to environment's count

### 7.2 Visualization

Track selection probability evolution over training:

```python
def _log_selection_distribution(self, global_step):
    """Log selection probability distribution for visualization."""
    probs = self._compute_selection_weights(range(self.num_envs))
    
    # Create bar chart
    data = [[f"env_{i}", probs[i]] for i in range(self.num_envs)]
    table = wandb.Table(data=data, columns=["environment", "selection_prob"])
    wandb.log({
        f"sync/selection_distribution_step_{global_step}": wandb.plot.bar(
            table, "environment", "selection_prob",
            title=f"Sync Source Selection Distribution (Step {global_step})"
        )
    }, step=global_step)
```

---

## Part 8: Example Scenarios

### 8.1 Scenario: Early Training

**Setup**:
- 8 parallel environments
- All start at score 0
- After 10 steps: scores = [1, 0, 3, 0, 2, 0, 1, 0]
- All sync_to_counts = 0

**Greedy Sync** (sync_score_gap=2):
- Underperformers: envs with score < 1 (gap >= 2) = [1, 3, 5, 7]
- Source: env_2 (score 3, the only high performer)
- Result: All 4 underperformers sync to env_2

**DGM-Inspired Sync**:
- Underperformers: same [1, 3, 5, 7]
- Potential sources: [0, 2, 4, 6] (scores >= 1)
- Selection probabilities (assuming max_score=10, lambda=10, alpha_0=0.5):

| Env | Score | alpha | s_i | n_i | h_i | w_i | p_i |
|-----|-------|-------|-----|-----|-----|-----|-----|
| 0   | 1     | 0.1   | 0.02| 0   | 1.0 | 0.02| 0.04|
| 2   | 3     | 0.3   | 0.12| 0   | 1.0 | 0.12| 0.27|
| 4   | 2     | 0.2   | 0.05| 0   | 1.0 | 0.05| 0.11|
| 6   | 1     | 0.1   | 0.02| 0   | 1.0 | 0.02| 0.04|

Result: env_2 has highest probability but not 100%. Some underperformers may sync to env_4 or env_0, maintaining diversity.

### 8.2 Scenario: After Many Syncs

**Setup** (after 50 training steps):
- scores = [5, 3, 7, 4, 6, 2, 5, 3]
- sync_to_counts = [2, 0, 15, 1, 8, 0, 3, 0]  # env_2 heavily synced-to

**Greedy Sync** (sync_score_gap=3):
- Max score = 7 (env_2)
- Underperformers: scores < 4 = [env_1(3), env_5(2), env_7(3)]
- All sync to env_2 again (making it 18 times!)

**DGM-Inspired Sync**:
- Underperformers: same
- Potential sources: [0, 2, 3, 4, 6]

| Env | Score | s_i | n_i | h_i | w_i | p_i |
|-----|-------|-----|-----|-----|-----|-----|
| 0   | 5     | 0.50| 2   | 0.33| 0.17| 0.16|
| 2   | 7     | 0.88| 15  | 0.06| 0.05| 0.05| <-- novelty penalty!
| 3   | 4     | 0.27| 1   | 0.50| 0.14| 0.13|
| 4   | 6     | 0.73| 8   | 0.11| 0.08| 0.07|
| 6   | 5     | 0.50| 3   | 0.25| 0.13| 0.12|

**Key Insight**: Even though env_2 has the highest score (7), its selection probability is now only 5% due to the novelty penalty. env_0 and env_6 (lower scores but less synced-to) become attractive alternatives.

---

## Part 9: Comparison with DGM Ablations

The DGM paper tested ablations that are directly relevant:

### DGM Greedy (Table 3 in paper)
- Always selects best-performing node as parent
- Result: 39.7% on SWE-bench (vs 50.0% for full DGM)
- Conclusion: Greedy is significantly worse than DGM's selection

### DGM w/o Open-ended Exploration
- Only keeps the latest agent (no archive)
- Result: 23.0% on SWE-bench
- Conclusion: Archive and diverse exploration are crucial

### Implication for verl-agent
The current greedy sync is analogous to "DGM Greedy" - we should expect:
- Better diversity with DGM-inspired selection
- Potential for discovering better trajectories through exploration
- Avoiding local optima by maintaining multiple branches

---

## Part 10: Implementation Roadmap

### Phase 1: Core DGM Synchronizer
- [ ] Implement `DGMInspiredSynchronizer` class
- [ ] Add sync_to_count and visit_count tracking
- [ ] Implement `_sigmoid_scaled_performance()` and `_novelty_bonus()`
- [ ] Implement `_compute_selection_weights()`
- [ ] Unit tests for selection probability computation

### Phase 2: Integration
- [ ] Add new config parameters to trainer config
- [ ] Integrate with `RayPPOTrainer.fit()` sync logic
- [ ] Add visit_count incrementing in rollout loop
- [ ] Wire up wandb metrics logging

### Phase 3: Testing and Tuning
- [ ] A/B test greedy vs DGM-inspired on ARC-AGI
- [ ] Tune hyperparameters (lambda, alpha_0, novelty_weight)
- [ ] Monitor diversity metrics (entropy of selection distribution)
- [ ] Compare trajectory trees under both strategies

### Phase 4: Extensions
- [ ] Implement UCB-style selection option
- [ ] Implement Thompson Sampling option
- [ ] Add adaptive novelty_weight based on training progress
- [ ] Visualization tools for selection distribution over time

---

## Part 11: Expected Benefits

### 11.1 Diversity Preservation
- Multiple high-scoring branches maintained instead of single dominant path
- Lower-synced-to environments get exploration opportunities
- Avoids collapse to single "lucky" trajectory

### 11.2 Robustness to Local Optima
- Even if one environment gets stuck, others continue exploring
- Probabilistic selection allows recovery from bad trajectories
- Similar to DGM's ability to escape "deceptive dips" (Fig 4 in paper)

### 11.3 Better Long-term Performance
- DGM paper shows 50% vs 39.7% (greedy) on SWE-bench
- We expect similar improvements in verl-agent ARC-AGI training
- More diverse exploration leads to discovering better solutions

### 11.4 Interpretability
- Novelty bonus provides clear explanation for selection decisions
- Wandb metrics show exploration-exploitation balance
- Selection probability distribution visualizes algorithm behavior

---

## Summary

This design document proposes replacing the current greedy environment synchronization with a DGM-inspired selection algorithm. The key innovation is the **novelty bonus** that penalizes over-synced-to environments, maintaining exploration diversity. By applying the DGM paper's insights about balancing exploitation and exploration, we expect to improve training efficiency and final performance on ARC-AGI tasks.

The implementation is modular and backward-compatible:
- Set `sync_selection_strategy: 'greedy'` for current behavior
- Set `sync_selection_strategy: 'dgm_novelty'` for DGM-inspired selection
- Tunable hyperparameters allow experimentation with exploration intensity
