"""
ARC-AGI prompt templates for the verl-agent framework.
"""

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

def get_arc_template(template_name: str = "ARC_AGI_BASIC_TEMPLATE"):
    """
    Get ARC-AGI template by name.
    
    Args:
        template_name: Name of the template variable (default: 'ARC_AGI_BASIC_TEMPLATE')
        
    Returns:
        str: The selected template
    """
    templates = {
        'ARC_AGI_BASIC_TEMPLATE': ARC_AGI_BASIC_TEMPLATE,
        'basic': ARC_AGI_BASIC_TEMPLATE,  # Allow 'basic' as shorthand
    }
    
    if template_name not in templates:
        raise ValueError(f"Unknown template: {template_name}. Available: {list(templates.keys())}")
    
    return templates[template_name]