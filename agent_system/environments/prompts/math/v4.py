"""
Version 4: The Constraint Satisfaction Planner
"""

ANALYTICAL_APPROACH = """# ANALYTICAL APPROACH
To determine the optimal action, employ a logical, constraint-based reasoning process.
1.  **Identify Final Constraint:** Analyze the arrangement of static components to deduce the game's primary winning constraint. A common pattern is a set of "marker" pieces defining a bounded region where another "agent" piece must reside. The final goal is to satisfy this spatial constraint.
2.  **Work Backward (Goal Regression):**
    * **Goal:** The agent must be in the target region.
    * **Precondition 1:** To achieve this, the target region itself must be clear of any obstructions.
    * **Precondition 2:** A valid, unobstructed path must exist from the agent's current position to the target region.
3.  **Generate Subgoals:** If any preconditions are not met, they become immediate subgoals. For example, if an obstacle is on the target path, the new subgoal is "move the obstacle to a non-interfering position."
4.  **Execute the First Logical Step:** Analyze the current state to identify the highest-priority subgoal. Select the action that directly accomplishes the first step in the logical chain required to satisfy that subgoal. This transforms the problem from finding a long path to executing the single most necessary immediate move."""

