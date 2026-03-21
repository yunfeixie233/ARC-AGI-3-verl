> ## Documentation Index
> Fetch the complete documentation index at: https://docs.arcprize.org/llms.txt
> Use this file to discover all available pages before exploring further.

# ARC-AGI-3 Quickstart

> ARC-AGI-3 is an Interactive Reasoning Benchmark designed to measure an AI Agent's ability to generalize in novel, unseen environments.

<div style={{ display: 'flex', alignItems: 'flex-start', gap: '1rem' }}>
  <div style={{ flex: 1 }}>
    <p>
      Traditionally, to measure AI, static benchmarks have been the yardstick.
      These work well for evaluating LLMs and AI reasoning systems. However, to evaluate frontier AI agent systems, we
      need new tools that measure:
    </p>

    <ul>
      <li>Exploration</li>
      <li>Percept → Plan → Action</li>
      <li>Memory</li>
      <li>Goal Acquisition</li>
      <li>Alignment</li>
    </ul>

    <p>
      By building agents that can play ARC-AGI-3, you're directly contributing
      to the frontier of AI research. <br /><br /> Learn more about{' '}
      <a href="https://three.arcprize.org/">ARC-AGI-3</a>.
    </p>
  </div>

  <div style={{ flex: 1, textAlign: 'center' }}>
    <img src="https://mintcdn.com/arcprizefoundation/sx3SsV7kmM_q56IF/images/Ls20Human.gif?s=61025c7aeb245af080aba9e735a6f1cf" alt="Human playing LS20" width="512" height="512" data-path="images/Ls20Human.gif" />

    <p>
      Can you build an agent to beat{' '}
      <a href="https://three.arcprize.org/games/ls20">this game</a>?
    </p>
  </div>
</div>

## Play your first ARC-AGI-3 environment

### 1. Install the [ARC-AGI Toolkit](https://github.com/arcprize/arc-agi)

```bash  theme={null}
uv init
uv add arc-agi
# or
pip install arc-agi
```

### 2. Set your `ARC_API_KEY`

Optionally set your `ARC_API_KEY`. If no key is provided, an anonymous key will be used. However, registering for an API key will give you access to public games at release. [Get an ARC\_API\_KEY](/api-keys)

```bash  theme={null}
export ARC_API_KEY="your-api-key-here"
# or
echo 'ARC_API_KEY=your-api-key-here' > .env
```

### 3. Play your first game

Create a file called `my-play.py`:

```python  theme={null}
import arc_agi
from arcengine import GameAction

arc = arc_agi.Arcade()
env = arc.make("ls20", render_mode="terminal")

# Take a few actions
for _ in range(10):
    env.step(GameAction.ACTION1)

print(arc.get_scorecard())
```

Run it:

```bash  theme={null}
python play.py
```

You should see the game render in your terminal and a scorecard with your results.

🎉 Congratulations! You just played your first ARC-AGI-3 environment programatically.

Do you feel the AGI yet?

## Next Steps

After running your first environment:

1. **Make it fast** - Use `env = arc.make("ls20")` without `render_mode` to hit +2K FPS
2. **Try a different game** - Run `env = arc.make("ft09", render_mode="terminal")` to play a another game. See a list of games available at [three.arcprize.org](https://three.arcprize.org/) or via the [ARC-AGI Toolkit](/toolkit/list-games)
3. **Use an agent** - Explore [agent templates](/llm_agents) or [create your own agent](/agents-quickstart).
4. **Explore the ARC-AGI Toolkit** - [The ARC-AGI Toolkit](./toolkit/overview) allows quick and easy integration with ARC-AGI Environments.


Built with [Mintlify](https://mintlify.com).
> ## Documentation Index
> Fetch the complete documentation index at: https://docs.arcprize.org/llms.txt
> Use this file to discover all available pages before exploring further.

# API Keys

> How to get and use your ARC-AGI-3 API key

## Why Get an API Key?

Registering for an API key allows you to:

* **Track your progress** across games and sessions
* **Access the full list of games** when launch goes out

## How to Get Your API Key

1. Go to [three.arcprize.org](https://three.arcprize.org)

2. Register by logging in with either **Google** or **GitHub**

3. Click on your **user profile** in the top right corner

4. In your user profile, find the **API Keys** section

5. Create a new key. This is your `ARC_AGI_API` key

Once you have your key, set it in your enviornment or `.env` and you'll have access to the entire set of public games once available on the platform.

## Using Your API Key

Set your API key as an environment variable:

```bash  theme={null}
export ARC_API_KEY="your-api-key-here"
```

Or add it to a `.env` file in your project:

```bash  theme={null}
echo 'ARC_API_KEY=your-api-key-here' > .env
```

The toolkit will automatically load your key from the environment when you create an `Arcade` instance:

```python  theme={null}
import arc_agi

# Automatically uses ARC_API_KEY from environment
arc = arc_agi.Arcade()

# Or pass the API key explicitly
arc = arc_agi.Arcade(arc_api_key="your-api-key-here")
```


Built with [Mintlify](https://mintlify.com).
> ## Documentation Index
> Fetch the complete documentation index at: https://docs.arcprize.org/llms.txt
> Use this file to discover all available pages before exploring further.

# Game Schema

> Structure and format of ARC-AGI-3 game environments

ARC-AGI-3 games are turn-based environments where agents interact with 2D grids through a standardized action interface. Each game maintains state through discrete action-response cycles.

* Agents receive 1-N frames of JSON objects with the game state and metadata.
* Agents respond with an [action](/actions) to interact with the game.

## Grid Structure

* **Dimensions:** Maximum 64x64 grid size
* **Cell Values:** Integer values 0-15 representing different states/colors
* **Coordinate System:** (0,0) at top-left, (x,y) format

## Game ID Format

Game IDs are formatted as `<game_name>`-`<version>`.

`game_names` are stable, but `version` may change as games update.

## Game Available Actions

Each game provides an explicit set of available actions. The actions available vary per game and are stated explicitly so your agent knows what it can do.

To learn about the standardized action interface, see the [Actions](/actions) page.

To see how to retrieve a game's available actions programmatically, see [List Available Actions](/toolkit/list-actions).


Built with [Mintlify](https://mintlify.com).
> ## Documentation Index
> Fetch the complete documentation index at: https://docs.arcprize.org/llms.txt
> Use this file to discover all available pages before exploring further.

# Available Games

> List of ARC-AGI-3 games and how to discover them

ARC-AGI-3 consists of a series of public games that are playable by both humans and AI agents.

## Discovering Games

To see a list of available games:

* Browse games at [three.arcprize.org](https://three.arcprize.org)
* Use the ARC-AGI Toolkit to [list games programmatically](/toolkit/list-games)

By default, three games are available to anonymous users after launch. An API key is <u>required</u> to access the remaining public games.

[Get a free API key](/api-keys) to unlock them.

## Example Games

* [ls20](https://three.arcprize.org/games/ls20) - Agent reasoning
* [ft09](https://three.arcprize.org/games/ft09) - Elementary Logic
* [vc33](https://three.arcprize.org/games/vc33) - Orchestration


Built with [Mintlify](https://mintlify.com).
> ## Documentation Index
> Fetch the complete documentation index at: https://docs.arcprize.org/llms.txt
> Use this file to discover all available pages before exploring further.

# ARC-AGI-3 Scoring Methodology

> How ARC-AGI-3 scoring works

ARC-AGI-3 uses **Relative Human Action Efficiency** (RHAE, pronounced "ray") to score AI systems.

RHAE measures per-level action efficiency compared to a human baseline, normalized per game, across all games.

## What Gets Measured

AI is scored on two criteria:

1. **Completion** — How many levels did the AI complete in each game?
2. **Efficiency** — How many actions did the AI take compared to humans?

## What Counts as an Action

An *action* is a discrete interaction with the environment. Each turn where the agent submits a command, move, or input that affects the game state counts as an action.

Internal operations that do not alter the environment (tool calls, reasoning steps, retries) are **not counted** as actions.

## Human Baseline

Human baselines are established through controlled testing where participants play each ARC-AGI-3 game for the first time (having never seen the game before). For each game, multiple first-time players are observed, and the **2nd best human** (fewest actions) per game is recorded as the baseline.

Using the 2nd best human:

* Removes outlier winners while still representing proficient human performance
* Avoids penalizing for early misclicks
* Keeps the baseline grounded in real play, not theoretical speed-runs

## How Scoring Works

### Per-Level Scoring

For each level the AI completes, calculate:

```
level_score = (human_baseline_actions / ai_actions) ^ 2
```

* If human baseline is 10 actions and AI takes 10 → level score is 1.0 (100%)
* If human baseline is 10 actions and AI takes 20 → level score is 0.25 (50%)
* If human baseline is 10 actions and AI takes 1,00 → level score is 0.01 (1%)

### Per-Level Score Cap

The maximum score per level is capped at **1.0x** human baseline. If an AI discovers a shortcut and completes a level faster than humans, it still only receives 1.0.

This encourages building AI that **generalizes across games** rather than exploiting individual levels.

### Per-Game Aggregation

The game score is the **weighted average** of all per-level scores, using a 1 index of the level as the weight, for that game.

**Example:** A game has 7 levels. The AI scores:

* Levels 1-3: 0.25 each (took twice as many actions as human)
* Levels 4-7: 0 each (did not complete the level)

Game score = (0.25x1 + 0.25x2 + 0.5x3 + 0x4 + 0x5 + 0x6 + 0x7) / (1+2+3+4+5+6+7) = **0.01289 (1.29%)**

Per-level weighted average underweights the starting levels which are tutorial/easy levels and overweights the more difficult levels where mastery must be demonstrated.

### Total Score

Total score is the **average of all game scores**, resulting in a final score between 0% and 100%.

## Score Interpretation

| Score | Interpretation                                                                |
| ----- | ----------------------------------------------------------------------------- |
| 100%  | AI completes all games/levels while matching or surpassing human efficiency   |
| 1-99% | A mixture of level completion rates and efficiency relative to human baseline |
| 0%    | AI never completes a level across any game                                    |


Built with [Mintlify](https://mintlify.com).
> ## Documentation Index
> Fetch the complete documentation index at: https://docs.arcprize.org/llms.txt
> Use this file to discover all available pages before exploring further.

# Scorecards

> Keeping track of agent performance

Scorecards aggregate the results from your agent's [game](/games) performance.

## Ways to Get a Scorecard

* **Manually** — See [Full Play Test](/full-play-test) for details
* **Python Toolkit** — See [Get Scorecard](/toolkit/get-scorecard) guide
* **Swarm** — Running a [swarm](/swarms) will automatically open/close a scorecard for each agent

For game runs done via the API, scorecards can be viewed online at [https://three.arcprize.org/scorecards](https://three.arcprize.org/scorecards) and [https://three.arcprize.org/scorecards/\`scorecard\_id\`](https://three.arcprize.org/scorecards/`scorecard_id`).

## Scorecard Fields

| Field       | Description                                                                                        |
| ----------- | -------------------------------------------------------------------------------------------------- |
| tags        | Array of strings used to categorize and filter scorecards (e.g., \["experiment1", "v2.0", "test"]) |
| source\_url | Optional URL field returned in the scorecard response                                              |
| opaque      | Optional field for arbitrary data                                                                  |

```python  theme={null}
import arc_agi

arc = arc_agi.Arcade()

scorecard_id = arc.create_scorecard(
    tags=["experiment", "my-awesome-agent-v5-final-final"],
    source_url="https://github.com/my/repo",
    opaque={"custom_field": "any data"}
)
```

For more information, see [Create Scorecard](/toolkit/create-scorecard).

## Sharing

Scorecards are not public, however you can share [replays](/recordings) from scorecards created via the API with others. Local scorecards cannot be shared.

### Notes

* Scorecards auto close after 15 minutes
* Agent scorecards are automatically added to the leaderboard in batch every \~15 minutes
* Stopping the program prematurely with Ctrl‑C mid‑run will not allow you to see the scorecard results


Built with [Mintlify](https://mintlify.com).
> ## Documentation Index
> Fetch the complete documentation index at: https://docs.arcprize.org/llms.txt
> Use this file to discover all available pages before exploring further.

# Local vs Online

> Playing games locally with the engine vs online via the API

Choose how you want to run ARC-AGI-3 games.

<CardGroup cols={2}>
  <Card title="Local (Recommended)" icon="computer" href="#local">
    Fast, no rate limits, run many instances
  </Card>

  <Card title="Online" icon="cloud" href="#online">
    Scorecards, replays, requires API key
  </Card>
</CardGroup>

## Local

Run games locally using the ARC-AGI engine. This is the recommended approach for development and testing.

```python  theme={null}
from arc_agi import Arcade, OperationMode

arc = Arcade(operation_mode=OperationMode.OFFLINE)
env = arc.make("ls20", render_mode="terminal")
```

| Advantages                              | Limitations          |
| --------------------------------------- | -------------------- |
| \~2,000 FPS (120,000 frames per minute) | No online scorecards |
| No rate limits                          | No shareable replays |
| Run as many instances as you want       |                      |
| No API key required                     |                      |

## Online

Run games via the API to get scorecards and replays.

```python  theme={null}
from arc_agi import Arcade, OperationMode

arc = Arcade(operation_mode=OperationMode.ONLINE)
env = arc.make("ls20", render_mode="terminal")
```

| Advantages                            | Limitations                                       |
| ------------------------------------- | ------------------------------------------------- |
| View [scorecards](/scorecards) online | Requires [API key](/api-keys)                     |
| Shareable [replays](/recordings)      | Capped at [600 requests per minute](/rate_limits) |
| Results appear on leaderboard         |                                                   |

## Learn More

For all operation mode options and configuration details, see [operation\_mode](/toolkit/arc_agi#operation_mode) in the Toolkit reference.


Built with [Mintlify](https://mintlify.com).
> ## Documentation Index
> Fetch the complete documentation index at: https://docs.arcprize.org/llms.txt
> Use this file to discover all available pages before exploring further.

# Full Play Test

> What happens under the hood when running an ARC-AGI-3 game

This page demonstrates how to interact with the ARC-AGI-3 API directly using HTTP requests. This is useful for understanding what happens "under the hood" when running a game.

<Note>
  **Recommended approach:** For most use cases, we recommend using the [ARC-AGI Toolkit](/toolkit/minimal) instead of calling the API directly. The Toolkit handles authentication, error handling, and provides a simpler interface.
</Note>

## Direct API Workflow

Below is the full workflow for running a game programmatically via the API.

## Game State Enumeration

| State          | Description                                                        |
| -------------- | ------------------------------------------------------------------ |
| `NOT_FINISHED` | Game is active and awaiting next action                            |
| `WIN`          | Objective completed successfully                                   |
| `GAME_OVER`    | Game terminated due to the max actions reached or other conditions |

## Full Playtest Example

This is a bare-bones example (for educational purposes) also available as a [notebook](https://colab.research.google.com/drive/1Bt4PU6Xl_avLPV70hNAyReXaRqFDhifJ?usp=sharing).

```python  theme={null}
#!/usr/bin/env python3
"""
Simple demo showing what a swarm agent does under the hood.
This is a bare-bones example for educational purposes.
"""

import json
import os
import random
import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv(dotenv_path=".env")

# Setup
ROOT_URL = "https://three.arcprize.org"
API_KEY = os.getenv("ARC_API_KEY")

# Create a session with headers
session = requests.Session()
session.headers.update({
    "X-API-Key": API_KEY,
    "Accept": "application/json"
})

print("=== MANUAL SWARM DEMO ===")
print("This shows what happens when an agent plays an ARC game.\n")

# Step 1: Get available games
print("STEP 1: Getting list of games...")
response = session.get(f"{ROOT_URL}/api/games")
games = [g["game_id"] for g in response.json()]
print(f"Found {len(games)} games")

# Pick a random game
game_id = random.choice(games)
print(f"Selected game: {game_id}\n")

# Step 2: Open a scorecard (tracks performance)
print("STEP 2: Opening scorecard...")
response = session.post(
    f"{ROOT_URL}/api/scorecard/open",
    json={"tags": ["manual_demo"]}
)
card_id = response.json()["card_id"]
print(f"Scorecard ID: {card_id}\n")

# Step 3: Start the game
print("STEP 3: Starting game with RESET action...")
url = f"{ROOT_URL}/api/cmd/RESET"
print(f"URL: {url}")
response = session.post(
    url,
    json={
        "game_id": game_id,
        "card_id": card_id
    }
)

# Check if response is valid
if response.status_code != 200:
    print(f"Error: {response.status_code} - {response.text}")
    exit()

game_data = response.json()
guid = game_data["guid"]
state = game_data["state"]
score = game_data.get("score", 0)
print(f"Game started! State: {state}, Score: {score}\n")

# Step 4: Play with random actions (max 5 actions)
print("STEP 4: Taking random actions...")
actions = ["ACTION1", "ACTION2", "ACTION3", "ACTION4", "ACTION5", "ACTION6", "ACTION7"]

for i in range(5):
    # Check if game is over
    if state in ["WIN", "GAME_OVER"]:
        print(f"\nGame ended! Final state: {state}, Score: {score}")
        break

    # Pick a random action
    action = random.choice(actions)

    # Build request data
    request_data = {
        "game_id": game_id,
        "card_id": card_id,
        "guid": guid
    }

    # ACTION6 needs x,y coordinates
    if action == "ACTION6":
        request_data["x"] = random.randint(0, 29)
        request_data["y"] = random.randint(0, 29)
        print(f"Action {i+1}: {action} at ({request_data['x']}, {request_data['y']})", end="")
    else:
        print(f"Action {i+1}: {action}", end="")

    # Take the action
    response = session.post(
        f"{ROOT_URL}/api/cmd/{action}",
        json=request_data
    )

    game_data = response.json()
    state = game_data["state"]
    score = game_data.get("score", 0)
    print(f" -> State: {state}, Score: {score}")

# Step 5: Close scorecard
print("\nSTEP 5: Closing scorecard...")
response = session.post(
    f"{ROOT_URL}/api/scorecard/close",
    json={"card_id": card_id}
)
scorecard = response.json()
print("Scorecard closed!")
print(f"\nView results at: {ROOT_URL}/scorecards/{card_id}")

print("\n=== DEMO COMPLETE ===")
print("\nThis is what every agent does:")
print("1. Get games list")
print("2. Open a scorecard")
print("3. Reset to start the game")
print("4. Take actions based on its strategy (we used random)")
print("5. Close the scorecard when done")
print("\nThe real agents use smarter strategies instead of random!")
```

This workflow ensures your plays are tracked officially. For parallel playtests across games, use a [swarm](/swarms) to handle the orchestration automatically.


Built with [Mintlify](https://mintlify.com).
> ## Documentation Index
> Fetch the complete documentation index at: https://docs.arcprize.org/llms.txt
> Use this file to discover all available pages before exploring further.

# Swarms

> Orchestrate agents across multiple games.

Swarms are used to orchestrate your agent across multiple games simultaneously.

```bash  theme={null}
git clone https://github.com/arcprize/ARC-AGI-3-Agents.git
cd ARC-AGI-3-Agents
```

Each `swarm`:

* Creates one agent instance per [game](/games)
* Runs all agents concurrently using threads
* Automatically manages [scorecard](/scorecards) opening and closing
* Handles cleanup when all agents complete
* Provides a link to view [replay](/recordings) online

### Running the Agent Swarm

The agent swarm is executed through `main.py`, which manages agent execution across multiple games with automatic scorecard tracking.

### Swarm Command

```bash  theme={null}
uv run main.py --agent <agent_name> [--game <game_filter>] [--tags <tag_list>]
```

### CLI Arguments

| Argument  | Short | Required | Description                                                                                                                                                                                                                                |
| --------- | ----- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `--agent` | `-a`  | Yes      | Choose which agent to run. Available agents can be found in the `agents/` directory.                                                                                                                                                       |
| `--game`  | `-g`  | No       | Filter [games](/games) by ID prefix. Can be comma-separated for multiple filters (e.g., `ls20,ft09`). If not specified, the agent plays all available games.                                                                               |
| `--tags`  | `-t`  | No       | Comma-separated list of tags for the scorecard (e.g., `experiment,v1.0`). Tags help categorize and track different agent runs. Helpful when you want to compare different agents. Tags will be recorded on your [scorecards](/scorecards). |

### Examples

```bash  theme={null}
# Run the random agent on all games
uv run main.py --agent=random

# Run an LLM agent on only the ls20 game
uv run main.py --agent=llm --game=ls20

# Run with custom tags for tracking
uv run main.py --agent=llm --tags="experiment,gpt-4,baseline"

# Run against an explicit list of games
uv run main.py --agent=random --game="ls20,ft09"
```


Built with [Mintlify](https://mintlify.com).