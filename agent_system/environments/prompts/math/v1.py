"""
Version 1: Original Mathematical Framework
"""

ANALYTICAL_APPROACH = """# ANALYTICAL APPROACH
To determine the optimal action, adopt a mathematical and logical framework.
1.  **State-Space Representation:** Model the game as a state-space graph where interactive components are nodes. Your goal is to find the shortest path to a winning state.
2.  **Coordinate Geometry Analysis:** Treat the grid as a Cartesian plane. Analyze the coordinates of all components to identify geometric patterns, symmetries, alignments, or special groupings (e.g., components forming vertices of a polygon).
3.  **Identify Dynamic vs. Static Elements:** Differentiate between components that appear movable (agents) and those that appear fixed (obstacles or targets). Pay close attention to unique components that might be the primary agent you control.
4.  **Heuristic Evaluation:** Formulate a hypothesis about the goal state based on the geometric arrangements. Use a heuristic, such as the Manhattan distance ($d(p_1, p_2) = |x_1 - x_2| + |y_1 - y_2|$), to measure the distance between the current position of a key movable component and its potential target zone. Select actions that greedily minimize this distance."""

