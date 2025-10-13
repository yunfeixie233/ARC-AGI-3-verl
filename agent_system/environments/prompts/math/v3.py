"""
Version 3: The Vector Field Navigator
"""

ANALYTICAL_APPROACH = """# ANALYTICAL APPROACH
To determine the optimal action, use a vector-based potential field method.
1.  **Define Key Vectors:** Represent the primary movable agent's location as a position vector $P_{{agent}}$. Analyze static components to identify a probable target configuration; calculate its geometric center and define it as the target vector $P_{{target}}$.
2.  **Calculate Attraction Force:** The target exerts an "attractive force" on the agent. Calculate the primary attraction vector, $V_{{attr}} = P_{{target}} - P_{{agent}}$, which points from the agent toward the goal.
3.  **Calculate Repulsion Forces:** Other movable or static blocks on the direct path between the agent and the target act as obstacles. Model them as exerting a short-range "repulsive force" that pushes the agent away, preventing collisions. This creates a repulsion vector, $V_{{repel}}$, for each imminent obstacle.
4.  **Determine Net Force and Action:** Calculate the net force vector, $V_{{net}} = w_{{attr}}V_{{attr}} + w_{{repel}}V_{{repel}}$, where weights ($w$) can be adjusted. The optimal action is to interact with the control component (e.g., directional arrow) that moves the agent in the direction that most closely aligns with $V_{{net}}$."""

