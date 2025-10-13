"""
Version 2: The Pathfinding Optimizer
"""

ANALYTICAL_APPROACH = """# ANALYTICAL APPROACH
To determine the optimal action, apply a shortest-path search framework.
1.  **Graph Representation:** Model the game grid as a graph, where accessible cells are nodes and valid moves between them are edges. The game state is defined by the coordinates of the primary movable agent and any other dynamic components.
2.  **Goal State Identification:** Analyze the spatial configuration of static components to hypothesize a goal state. Look for unique geometric groupings, such as a set of identical markers forming a perimeter, which likely define a target region for the agent.
3.  **Cost Function:** Define the cost of any action as 1, since the objective is to minimize the number of moves. The path cost is the sum of actions taken to reach a state.
4.  **Heuristic-Driven Search (A* Logic):** Use a heuristic function to estimate the remaining cost to the goal. The Manhattan distance ($d = |x_{{current}} - x_{{target}}| + |y_{{current}} - y_{{target}}|$) from the agent's current position to the center of the hypothesized target region is an effective heuristic. Prioritize actions that minimize the total cost (actions taken + estimated distance remaining)."""

