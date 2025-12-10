"""
ARC-AGI prompt templates for the verl-agent framework.
"""

import importlib

ARC_AGI_BASIC_TEMPLATE = """
# CONTEXT
You are an agent playing a dynamic game. Your objective is to WIN and avoid GAME_OVER while minimizing actions.

One action produces one Frame. One Frame is made of one or more sequential Grids. Each Grid is a matrix size of 64x64, each cell represents a visual component of the game.

# CURRENT GRID:
<image>


# GAME STATE
Current score: {score}

# INTERACTIVE COMPONENTS
{component_context}

# TURN
Based on the current grid, interactive components, choose one interactive component to interact with to advance toward your game objective.

# ACTION FORMAT
You must output ONLY the coordinates where you want to click, in the format (x, y) where:
- x and y are integers between 0 and 63 (inclusive)
- The grid is 0-indexed, so (0, 0) is top-left and (63, 63) is bottom-right
- Coordinates outside this range are invalid and will cause errors
Do not include any other text, just the coordinates.

Example response:
<think>
[Your detailed analysis of the current board state, review of interactive components and their positions, review of game state, and choose one interactive component to interact with to advance toward your game objective.
</think>
<answer>(4, 32)</answer>
"""

ARC_AGI_BASIC_TEMPLATE_WITH_HISTORY = """
# CONTEXT
You are an agent playing a dynamic game. Your objective is to WIN and avoid GAME_OVER while minimizing actions.

One action produces one Frame. One Frame is made of one or more sequential Grids. Each Grid is a matrix size of 64x64, each cell represents a visual component of the game.

# HISTORY
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} actions you took:
{action_history}

# CURRENT STEP
You are now at step {current_step}.

# CURRENT GRID:
<image>


# GAME STATE
Current score: {score}

# INTERACTIVE COMPONENTS
{component_context}

# TURN
Based on your action history, the current grid, and interactive components, choose one interactive component to interact with to advance toward your game objective.

# ACTION FORMAT
You must output ONLY the coordinates where you want to click, in the format (x, y) where:
- x and y are integers between 0 and 63 (inclusive)
- The grid is 0-indexed, so (0, 0) is top-left and (63, 63) is bottom-right
- Coordinates outside this range are invalid and will cause errors
Do not include any other text, just the coordinates.

Example response:
<think>
[Your detailed analysis of your previous actions, the current board state, review of interactive components and their positions, review of game state, and choose one interactive component to interact with to advance toward your game objective.
</think>
<answer>(4, 32)</answer>
"""

ARC_AGI_BASIC_TEMPLATE_BOARD = """
# CONTEXT
You are an agent playing a dynamic game. Your objective is to WIN and avoid GAME_OVER while minimizing actions.

One action produces one Frame. One Frame is made of one or more sequential Grids. Each Grid is a matrix, each cell represents a visual component of the game.

# CURRENT GRID:
{grid_text}

Note: The grid is represented as list[list[int]]. To access cell at position (x, y), use grid[y][x] where y is the row index (0 = top) and x is the column index (0 = left).

# GAME STATE
Current score: {score}

# INTERACTIVE COMPONENTS
{component_context}

# TURN
Based on the current grid, interactive components, choose one interactive component to interact with to advance toward your game objective.

# ACTION FORMAT
You must output ONLY the coordinates where you want to click, in the format (x, y) where:
- x is the column index (horizontal position, 0 = leftmost)
- y is the row index (vertical position, 0 = topmost)
- Coordinates outside the grid range are invalid and will cause errors
Do not include any other text, just the coordinates.

Example response:
<think>
[Your detailed analysis of the current board state, review of interactive components and their positions, review of game state, and choose one interactive component to interact with to advance toward your game objective.
</think>
<answer>(4, 32)</answer>
"""

ARC_AGI_BASIC_TEMPLATE_WITH_HISTORY_BOARD = """
# CONTEXT
You are an agent playing a dynamic game. Your objective is to WIN and avoid GAME_OVER while minimizing actions.

One action produces one Frame. One Frame is made of one or more sequential Grids. Each Grid is a matrix, each cell represents a visual component of the game.

# HISTORY
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} actions you took:
{action_history}

# CURRENT STEP
You are now at step {current_step}.

# CURRENT GRID:
{grid_text}

Note: The grid is represented as list[list[int]]. To access cell at position (x, y), use grid[y][x] where y is the row index (0 = top) and x is the column index (0 = left).

# GAME STATE
Current score: {score}

# INTERACTIVE COMPONENTS
{component_context}

# TURN
Based on your action history, the current grid, and interactive components, choose one interactive component to interact with to advance toward your game objective.

# ACTION FORMAT
You must output ONLY the coordinates where you want to click, in the format (x, y) where:
- x is the column index (horizontal position, 0 = leftmost)
- y is the row index (vertical position, 0 = topmost)
- Coordinates outside the grid range are invalid and will cause errors
Do not include any other text, just the coordinates.

Example response:
<think>
[Your detailed analysis of your previous actions, the current board state, review of interactive components and their positions, review of game state, and choose one interactive component to interact with to advance toward your game objective.
</think>
<answer>(4, 32)</answer>
"""

ARC_AGI_MATH_TEMPLATE = """
# CONTEXT
You are an agent playing a dynamic game. Your objective is to WIN and avoid GAME_OVER while minimizing actions.

One action produces one Frame. One Frame is made of one or more sequential Grids. Each Grid is a matrix size of 64x64, each cell represents a visual component of the game.

{analytical_approach}

# CURRENT GRID:
<image>

# GAME STATE
Current score: {score}

# INTERACTIVE COMPONENTS
{component_context}

# TURN
Use the analytical approach above as a systematic thinking framework:
1. Analyze the current grid using the principles provided in the ANALYTICAL APPROACH section
2. Apply the analytical method to identify patterns, goal states, and potential actions
3. Use the mathematical or logical reasoning as a guide to evaluate candidate actions
4. Choose one interactive component to interact with to advance toward your game objective

# ACTION FORMAT
You must output ONLY the coordinates where you want to click, in the format (x, y) where:
- x and y are integers between 0 and 63 (inclusive)
- The grid is 0-indexed, so (0, 0) is top-left and (63, 63) is bottom-right
- Coordinates outside this range are invalid and will cause errors
Do not include any other text, just the coordinates.

Example response:
<think>
Using the analytical approach: I'll analyze the game state by examining the spatial configuration of components. The interactive components show several options, and I need to identify which represents the movable agent and which might be static targets or obstacles.

Looking at the geometric patterns and coordinate positions, I can see potential groupings and alignments. Applying the reasoning framework, I should evaluate the distance or relationship between the current state and probable goal configurations.

Based on this analysis, interacting with the component at (4, 32) appears to advance toward the objective.
</think>
<answer>(4, 32)</answer>
"""

def load_analytical_approach(version: str):
    """
    Load analytical approach from math module.
    
    Args:
        version: Version identifier (e.g., 'v1', 'v2', 'v3', 'v4')
        
    Returns:
        str: The analytical approach content
    """
    module_name = f"agent_system.environments.prompts.math.{version}"
    module = importlib.import_module(module_name)
    return module.ANALYTICAL_APPROACH


def get_arc_template(template_name: str = "ARC_AGI_BASIC_TEMPLATE", math_version: str = None, with_history: bool = False):
    """
    Get ARC-AGI template by name.
    
    Args:
        template_name: Name of the template variable (default: 'ARC_AGI_BASIC_TEMPLATE')
                      Supported values:
                      - 'ARC_AGI_BASIC_TEMPLATE' or 'basic': Basic template with image
                      - 'ARC_AGI_BASIC_TEMPLATE_BOARD' or 'basic_board': Basic template with text-based grid board
                      - 'ARC_AGI_MATH_V1_TEMPLATE': Math template with v1 analytical approach
                      - 'ARC_AGI_MATH_V2_TEMPLATE': Math template with v2 analytical approach
                      - 'ARC_AGI_MATH_V3_TEMPLATE': Math template with v3 analytical approach
                      - 'ARC_AGI_MATH_V4_TEMPLATE': Math template with v4 analytical approach
        math_version: Version of math analytical approach to use (e.g., 'v1', 'v2', 'v3', 'v4')
                     If provided, overrides the version specified in template_name
        with_history: If True, returns template with history support (default: False)
        
    Returns:
        str: The selected template
    """
    if template_name == 'ARC_AGI_BASIC_TEMPLATE' or template_name == 'basic':
        if with_history:
            return ARC_AGI_BASIC_TEMPLATE_WITH_HISTORY
        return ARC_AGI_BASIC_TEMPLATE
    
    if template_name == 'ARC_AGI_BASIC_TEMPLATE_BOARD' or template_name == 'basic_board':
        if with_history:
            return ARC_AGI_BASIC_TEMPLATE_WITH_HISTORY_BOARD
        return ARC_AGI_BASIC_TEMPLATE_BOARD
    
    if template_name.startswith('ARC_AGI_MATH'):
        if math_version is None:
            if 'V1' in template_name:
                math_version = 'v1'
            elif 'V2' in template_name:
                math_version = 'v2'
            elif 'V3' in template_name:
                math_version = 'v3'
            elif 'V4' in template_name:
                math_version = 'v4'
            else:
                raise ValueError(f"Unknown math version: {math_version}. Available: ['v1', 'v2', 'v3', 'v4']")
        
        analytical_approach = load_analytical_approach(math_version)
        return ARC_AGI_MATH_TEMPLATE.format(
            analytical_approach=analytical_approach,
            score="{score}",
            component_context="{component_context}"
        )
    
    raise ValueError(f"Unknown template: {template_name}. Available: ['ARC_AGI_BASIC_TEMPLATE', 'basic', 'ARC_AGI_BASIC_TEMPLATE_BOARD', 'basic_board', 'ARC_AGI_MATH_V1_TEMPLATE', 'ARC_AGI_MATH_V2_TEMPLATE', 'ARC_AGI_MATH_V3_TEMPLATE', 'ARC_AGI_MATH_V4_TEMPLATE']")