# SEEA-R1: MCTS + GRPO Analysis for ALFWorld

This document provides a comprehensive analysis of how SEEA-R1 (Self-Evolving Embodied Agents) implements Monte Carlo Tree Search (MCTS) combined with Group Relative Policy Optimization (GRPO) for training embodied agents in ALFWorld.

## Table of Contents

1. [Paper Overview](#paper-overview)
2. [Core Problem and Solution](#core-problem-and-solution)
3. [Code Architecture](#code-architecture)
4. [MCTS Algorithm Details](#mcts-algorithm-details)
5. [UCT Score Computation](#uct-score-computation)
6. [Terminal vs Non-Terminal Nodes](#terminal-vs-non-terminal-nodes)
7. [MCTS Flow in ALFWorld](#mcts-flow-in-alfworld)
8. [Why Multiple Iterations are Necessary](#why-multiple-iterations-are-necessary)
9. [Complete Example: MCTS + GRPO in ALFWorld](#complete-example-mcts--grpo-in-alfworld)
10. [Key Implementation Parameters](#key-implementation-parameters)

---

## Paper Overview

**Paper**: SEEA-R1: Tree-Structured Reinforcement Fine-Tuning for Self-Evolving Embodied Agents

**Key Contributions**:
1. **SEEA-R1**: First RFT (Reinforcement Fine-Tuning) framework for self-evolving embodied agents
2. **Tree-GRPO**: Extends GRPO with MCTS for step-wise credit assignment
3. **MGRM** (Multi-modal Generative Reward Model): Learned reward model that predicts success/continue/failure

**Results on ALFWorld**:
- 85.07% success rate (textual)
- 46.27% success rate (multi-modal)
- Outperforms GPT-4o and other baselines

---

## Core Problem and Solution

### The Problem

Embodied agents in ALFWorld face **sparse, delayed rewards**:
- You only know if you succeeded at the end of a long task sequence
- Hard to assign credit to intermediate decisions
- Traditional RFT struggles with long-horizon tasks

### The Solution: Tree-GRPO

Use **MCTS to convert sparse outcome rewards into dense process rewards (Q-values)**:

1. **Selection**: Traverse tree using UCT (Upper Confidence Bound for Trees)
2. **Expansion**: LLM generates candidate actions at leaf nodes
3. **Simulation**: Rollout until terminal state
4. **Backup**: Propagate rewards back, updating Q-values
5. **Training**: Use Q-values as advantages in GRPO loss

---

## Code Architecture

The implementation is located in `seea-r1/seea/agents/mcts/`:

```
agents/mcts/
  core/
    base.py      # Abstract interfaces (WorldModel, SearchConfig, SearchAlgorithm)
    mcts.py      # Core MCTS algorithm (MCTSNode, MCTS class)
  robot_mcts.py  # ALFWorld-specific implementation
                 # (RobotWorldModel, RobotMCTSSearchConfig, RobotMCTSWrapper)
```

### Key Classes

| Class | File | Purpose |
|-------|------|---------|
| `MCTSNode` | mcts.py | Tree node with Q-value, visit count, rewards |
| `MCTS` | mcts.py | Core MCTS algorithm |
| `RobotWorldModel` | robot_mcts.py | ALFWorld environment interface |
| `RobotMCTSSearchConfig` | robot_mcts.py | Action generation and ranking |
| `RobotMCTSWrapper` | robot_mcts.py | Main entry point for MCTS search |

---

## MCTS Algorithm Details

### MCTSNode Structure

```python
class MCTSNode:
    def __init__(self, ...):
        self.id = next(self._get_id_iter())  # Unique ID
        self.N = 0                            # Visit count
        self._Q = 0                           # Q-value (average return)
        self.reward = 0.0                     # Immediate reward
        self.fast_reward = fast_reward        # LLM's action probability
        self.is_terminal = is_terminal        # Terminal state flag
        self.gamma = 0.99                     # Discount factor
        self.children: list[MCTSNode] = []    # Child nodes
        self.parent = parent                  # Parent node
        self.depth = parent.depth + 1 if parent else 0
```

### Q-Value Property

```python
@property
def Q(self) -> float:
    if self.N == 0:
        return 0  # Unvisited nodes have Q=0
    return self._Q
```

---

## UCT Score Computation

### UCT Formula

```python
def _uct(self, node: MCTSNode) -> float:
    return node.Q + self.w_exp * math.sqrt(math.log(node.parent.N) / (1 + node.N))
```

Where:
- `node.Q` = average cumulative reward (exploitation term)
- `node.N` = visit count of this node
- `node.parent.N` = visit count of parent node
- `self.w_exp` = exploration weight (default 1.0)

### Initialization Before First Traversal

When a node is first created during expansion:

```python
self.N = 0          # Visit count starts at 0
self._Q = 0         # Q-value starts at 0
self.fast_reward = fast_reward  # Set from LLM's softmax probability
```

For an **unvisited child** (N=0), the UCT becomes:

```
UCT = 0 + w_exp * sqrt(log(parent.N) / 1)
    = w_exp * sqrt(log(parent.N))
```

**All unvisited children have the same UCT score** (pure exploration). The selection among unvisited nodes is essentially random.

### Fast Reward for Simulation

During simulation (not selection), the `fast_reward` (LLM's action probability) is used:

```python
def fast_reward(self, robot_state, robot_action, ...) -> tuple[float, dict]:
    return robot_action.rank, {}  # rank = 1/(index+1) based on softmax probability
```

---

## Terminal vs Non-Terminal Nodes

### UCT Selection Filters Non-Terminal Children

```python
def _uct_select(self, node: MCTSNode) -> MCTSNode:
    # First, filter out terminal nodes
    non_terminal_children = [child for child in node.children if not child.is_terminal]
    
    if not non_terminal_children:
        return node.children[0] if node.children else node
    
    return max(non_terminal_children, key=self._uct)
```

### When is a Node Terminal?

A child is **terminal** (`is_terminal=True`) when:

| Condition | Description |
|-----------|-------------|
| Task completed | ALFWorld returns `done=True` with reward >= 1.0 |
| Task failed | ALFWorld returns `done=True` with reward < 1.0 |
| Depth limit reached | `node.depth >= self.depth_limit` (default 30) |
| Error state | `RobotStatus.Error` (invalid action format, etc.) |
| No valid actions | `get_actions()` returns empty list |

### Terminal Detection Code

```python
def is_terminal(self, node: MCTSNode) -> tuple[bool, float]:
    # Depth limit check
    if node.depth >= self.depth_limit:
        terminal = True
        reward = -1.0
    
    # ALFWorld environment check
    elif self.alfworld_env:
        terminal = self.state_manager.get("alfworld_env_dones", False)
        reward = self.state_manager.get("reward", 0.0)
    
    # Error state check
    if state.status is RobotStatus.Error:
        terminal = True
        reward = -1.0
    
    return terminal, reward
```

**Why filter terminal nodes?** Terminal nodes are "dead ends" - there's no point selecting them again since no further exploration is possible.

---

## MCTS Flow in ALFWorld

### 1. Initialization (`RobotWorldModel.init_state`)

```python
def init_state(self, instruction=None, image_path=None, **kwargs) -> RobotState:
    memory = get_default_memory()
    self.state = RobotState(
        memory=memory,
        task=instruction,
        id=0,  # Root node ID
        action_history=[],
        ...
    )
    self._save_env_state(0)  # Save ALFWorld environment snapshot
    return self.state
```

### 2. Selection (`MCTS._select`)

```python
def _select(self, node: MCTSNode) -> list[MCTSNode]:
    path = []
    while True:
        path.append(node)
        if (node.children is None or 
            len(node.children) == 0 or 
            self._is_terminal_with_depth_limit(node)):
            return path
        node = self._uct_select(node)  # UCT selection
```

### 3. Expansion (`MCTS._expand`)

```python
def _expand(self, node: MCTSNode):
    # Execute action in ALFWorld to get observation
    node.state, _ = self.world_model.step(node.parent.state, node.action, node.id)
    
    # Check if terminal
    is_terminal, goal_reward = self.world_model.is_terminal(node)
    
    # Generate candidate actions using LLM
    actions = self.search_config.get_actions(node.state, logprobs=True)
    
    # Create child nodes
    for action in actions:
        fast_reward, _ = self.search_config.fast_reward(node.state, action)
        child = MCTSNode(state=None, action=action, parent=node, 
                         fast_reward=fast_reward)
        children.append(child)
    node.children = children
```

### 4. Action Generation (`RobotMCTSSearchConfig.get_actions`)

```python
def get_actions(self, robot_state: RobotState, logprobs: bool = False, ...) -> List[RobotAction]:
    # Pruning: 50% probability to reduce expansion width
    if np.random.random() < 0.5:
        n_actions = 1
    elif robot_state.expand_times > 5:
        n_actions = 2
    
    # Call LLM to generate n actions
    response = self.actor.batch_run(processed_history, n=n_actions, logprobs=logprobs)
    
    # Parse and rank actions by softmax probability
    for res in response:
        result = self.parser(response_content)
        actor_output = ActorOutput.model_validate(result)
        proposed_actions.append(actor_output.action)
```

### 5. Simulation (`MCTS._simulate`)

```python
def _simulate(self, path: list[MCTSNode]):
    node = path[-1]
    while True:
        if node.state is None:
            self._expand(node)
        if self._is_terminal_with_depth_limit(node):
            return
        # Choose action by fast_reward
        fast_rewards = [child.fast_reward for child in node.children]
        node = node.children[self.simulate_choice(fast_rewards)]
        path.append(node)
```

### 6. Backup (`MCTS._back_propagate`)

```python
def _back_propagate(self, path: list[MCTSNode]):
    state_return = 0
    for node in reversed(path):
        # G_i = reward + gamma * G_{i+1}
        state_return = node.reward + node.gamma * state_return
        # Q = (Q * N + G_i) / (N + 1)
        node.Q = round((node.Q * node.N + state_return) / (node.N + 1), 3)
        node.N += 1
    return path[0].Q
```

### 7. Environment State Management

Critical for MCTS backtracking - saves and restores ALFWorld state snapshots:

```python
def _save_env_state(self, node_id_to_save: int, ...):
    current_alfworld_snapshot = self.alfworld_env.__getstate__()
    self.env_states[node_id_to_save] = {
        "env_state": alfworld_snapshot_for_node,
        "state_manager": state_manager_values_to_save
    }

def _load_env_state(self, node_id_to_load: int, restore_full_alfworld_env: bool = False):
    # Restore ALFWorld to saved state by replaying action history
    self.alfworld_env.__setstate__(combined_state["env_state"])
```

---

## Why Multiple Iterations are Necessary

### Verification: Multiple Iterations Do Happen

```python
# Execute n_iters times of MCTS iterations
for iter in trange(self.n_iters, ...):  # Default: 30 iterations
    # Early stop during EVALUATION only
    if state.get("evaluate", False) and state.get("max_gc_success", 0.0) == 1.0:
        break
    
    # Continues iterating during TRAINING
    path = self.iterate(self.root)
```

### Reason 1: GRPO Needs Contrastive Signal (Most Important!)

GRPO training requires **relative advantages** between sibling actions.

**After only 1 iteration (only A1 explored):**
```
A1: "go to counter" -> Q=0.97, N=1
A2: "go to table"   -> Q=0,    N=0  (never visited!)
A3: "open fridge"   -> Q=0,    N=0  (never visited!)
```

**Problem**: Cannot compute meaningful advantages!

```python
q_mean, q_std = self._calculate_q_statistics(node_list)
advantage = (q_value - q_mean) / (q_std + 1e-4)
```

If only A1 is visited:
- `q_mean = 0.97` (just A1's Q)
- `q_std = 0` (no variance!)
- All advantages = 0 (no learning signal)

**After multiple iterations:**
```
A1: "go to counter" -> Q=0.85, N=7
A2: "go to table"   -> Q=0.20, N=2
A3: "open fridge"   -> Q=-0.80, N=1
```

Now we have meaningful contrast:
- A1 advantage = +1.13 (good, reinforce)
- A3 advantage = -1.30 (bad, discourage)

### Reason 2: Q-Value Accuracy

One rollout gives a noisy estimate. Multiple rollouts average out:

```python
# Q is the AVERAGE of all rollouts through this node
node.Q = (node.Q * node.N + state_return) / (node.N + 1)
```

Example:
- Rollout 1: succeeds in 4 steps -> G=0.97
- Rollout 2: succeeds in 6 steps -> G=0.94
- Rollout 3: fails (wrong object) -> G=-0.5

After 3 rollouts: `Q = (0.97 + 0.94 - 0.5) / 3 = 0.47`

### Reason 3: Discover Better Paths

The first successful path might not be optimal!

```
Iteration 1: A1 -> take -> go to table -> put (4 steps)
Iteration 5: A2 -> put directly (2 steps - better!)
```

### Reason 4: Training Data Diversity

| Iteration | Path | Outcome | Training Signal |
|-----------|------|---------|-----------------|
| 1 | A1 -> success | reward=1.0 | "go to counter" is good |
| 2 | A1 -> different end | reward=0.5 | "go to counter" sometimes fails |
| 3 | A3 -> failure | reward=-1.0 | "open fridge" is bad |
| 4 | A2 -> partial | reward=0.3 | "go to table first" is okay |

### Summary: Single vs Multiple Iterations

| Single Iteration | Multiple Iterations |
|-----------------|---------------------|
| Only 1 path explored | Multiple paths explored |
| Q-values from 1 sample (noisy) | Q-values from N samples (accurate) |
| No contrastive signal | Strong contrastive signal |
| advantage ~ 0 (no learning) | advantage >> 0 or << 0 (learning!) |
| Might miss better paths | Discovers optimal paths |

---

## Complete Example: MCTS + GRPO in ALFWorld

### Task: "Put the apple on the table"

**Initial state (root node):**
- Observation: "You are in the kitchen. You see a counter with an apple, a fridge, and a table."

### MCTS Iteration 1

**Step 1: Selection**
- Start at root (N=1 after init)
- Root has no children yet, so we expand

**Step 2: Expansion at Root**
- LLM generates 3 candidate actions with softmax probabilities:
  - A1: "go to counter 1" (prob=0.5, rank=1.0)
  - A2: "go to table 1" (prob=0.3, rank=0.5)
  - A3: "open fridge 1" (prob=0.2, rank=0.33)
- Create 3 child nodes, all with N=0, Q=0

**Step 3: Simulation**
- All children have N=0, UCT is equal
- Simulation uses `fast_reward` (rank) to choose: picks A1 (highest rank)
- Execute sequence in ALFWorld:
  1. "go to counter 1" -> "You are at counter 1. You see an apple."
  2. "take apple from counter 1" -> "You pick up the apple."
  3. "go to table 1" -> "You are at table 1."
  4. "put apple on table 1" -> **SUCCESS!** reward=1.0

**Step 4: Backup**

Path: Root -> A1 -> "take apple" -> "go to table" -> "put apple"

```
Node "put apple": reward=1.0, G=1.0, Q=1.0, N=1
Node "go to table": reward=0, G=0.99, Q=0.99, N=1
Node "take apple": reward=0, G=0.98, Q=0.98, N=1
Node A1: reward=0, G=0.97, Q=0.97, N=1
Root: N=2
```

### MCTS Iteration 2

**Step 1: Selection at Root**
```
A1: UCT = 0.97 + 1.0 * sqrt(log(2)/(1+1)) = 0.97 + 0.59 = 1.56
A2: UCT = 0 + 1.0 * sqrt(log(2)/(1+0)) = 0 + 0.83 = 0.83
A3: UCT = 0 + 1.0 * sqrt(log(2)/(1+0)) = 0 + 0.83 = 0.83
```
- Select A1 (highest UCT)
- Continue down A1's subtree...

### After 30 Iterations

The tree might look like:

```
Root (N=30)
  |
  +-- A1: "go to counter" (Q=0.85, N=20)   <-- Most visited, highest Q
  |     |
  |     +-- "take apple" (Q=0.90, N=18)
  |     |     |
  |     |     +-- "go to table" (Q=0.95, N=15) --> SUCCESS paths
  |     |     +-- "go to fridge" (Q=-0.5, N=3) --> FAILURE paths
  |     |
  |     +-- "examine apple" (Q=0.1, N=2)
  |
  +-- A2: "go to table" (Q=0.2, N=7)        <-- Explored less
  |     |
  |     +-- "look around" (Q=0.1, N=5)
  |
  +-- A3: "open fridge" (Q=-0.8, N=3)       <-- Bad path, explored least
        |
        +-- ... (terminal failures)
```

### GRPO Training Data Extraction

For each node, compute advantage relative to siblings:

**At Root's children (A1, A2, A3):**

```python
# Q values of siblings
q_values = [0.85, 0.2, -0.8]  # A1, A2, A3
q_mean = (0.85 + 0.2 - 0.8) / 3 = 0.083
q_std = 0.68

# Advantages (normalized)
A1_advantage = (0.85 - 0.083) / 0.68 = 1.13   # Positive - reinforce!
A2_advantage = (0.2 - 0.083) / 0.68 = 0.17    # Slightly positive
A3_advantage = (-0.8 - 0.083) / 0.68 = -1.30  # Negative - discourage!
```

### Training Data (JSONL format)

```json
{
  "messages": [
    {"role": "system", "content": "You are an embodied agent..."},
    {"role": "user", "content": "Put the apple on the table. Observation: You are in the kitchen..."},
    {"role": "assistant", "content": "Thought: I need to find the apple first.\nAction: go to counter 1", "advantage": 1.13}
  ]
}
```

```json
{
  "messages": [
    {"role": "system", "content": "You are an embodied agent..."},
    {"role": "user", "content": "Put the apple on the table. Observation: You are in the kitchen..."},
    {"role": "assistant", "content": "Thought: Let me go to the table.\nAction: go to table 1", "advantage": 0.17}
  ]
}
```

```json
{
  "messages": [
    {"role": "system", "content": "You are an embodied agent..."},
    {"role": "user", "content": "Put the apple on the table. Observation: You are in the kitchen..."},
    {"role": "assistant", "content": "Thought: Maybe the apple is in the fridge.\nAction: open fridge 1", "advantage": -1.30}
  ]
}
```

### GRPO Training Loss

```
Loss = -sum(advantage_i * log(pi(action_i | state)))
```

- **A1 (advantage=+1.13)**: Increase probability of "go to counter 1"
- **A2 (advantage=+0.17)**: Slightly increase "go to table 1"
- **A3 (advantage=-1.30)**: Decrease probability of "open fridge 1"

### Visual Summary

```
MCTS Search Phase:
==================
Task: "Put apple on table"

     [Root: Kitchen]
         /    |    \
        /     |     \
    [counter] [table] [fridge]
    Q=0.85    Q=0.2   Q=-0.8
    N=20      N=7     N=3
       |
    [take]
    Q=0.90
       |
    [to table]
    Q=0.95
       |
    [put] --> SUCCESS!


GRPO Training Phase:
====================
                        Advantage
Action "go to counter"   +1.13  --> REINFORCE (increase prob)
Action "go to table"     +0.17  --> slightly reinforce
Action "open fridge"     -1.30  --> DISCOURAGE (decrease prob)
```

---

## Key Implementation Parameters

| Parameter | Default Value | Description |
|-----------|---------------|-------------|
| `n_iters` | 30 | MCTS iterations per task |
| `depth_limit` | 30 | Max simulation depth |
| `num_proposed_action` | 5 | Candidate actions per expansion |
| `exploration_weight` (w_exp) | 1.0 | UCT exploration constant |
| `gamma` | 0.99 | Discount factor for returns |
| `simulate_strategy` | "max" | Use highest fast_reward during simulation |
| `output_strategy` | "max_reward" | Return path with highest cumulative reward |

### Pruning Strategy (from paper Section 5.2.1)

- 50% probability to expand all K actions (avoids over-expansion)
- After 5 expansions on a path, reduce to 2 actions
- Early termination if only one path exists for 2 consecutive iterations

---

## Data Flow Summary

```
Task Instruction --> init_state() --> Root Node
                                        |
                    +-------------------+
                    |  MCTS Iteration   |
                    +-------------------+
                            |
        Selection (UCT) --> Expand (LLM generates actions)
                            |
        Step (Execute in ALFWorld) --> is_terminal?
                            |               |
                         Yes|               |No
                            |               v
                            |          Simulate
                            |               |
                            +-------<-------+
                                        |
                                   Backup (Update Q)
                                        |
                    +-------------------+
                    | Extract Training  |
                    | Data with Q-values|
                    +-------------------+
                            |
                    Tree-GRPO Training
```

---

## Key Takeaways

1. **MCTS converts sparse rewards to dense rewards**: Q-values at each node provide step-by-step credit assignment

2. **UCT balances exploration vs exploitation**: Unvisited nodes get exploration bonus, visited nodes use Q-values

3. **Multiple iterations are essential**: GRPO needs contrastive signal from sibling comparisons

4. **Environment state management is critical**: ALFWorld states are saved/restored for MCTS backtracking

5. **Advantages are computed per-sibling-group**: Normalized (Q - mean) / std gives training signal

6. **MCTS only during training**: Inference uses single-path ReAct-style reasoning (no search overhead)

