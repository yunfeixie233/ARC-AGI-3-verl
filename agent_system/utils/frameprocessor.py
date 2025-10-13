# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import numpy as np
from collections import deque
from typing import List, Dict, Tuple

logger = logging.getLogger(__name__)


class FrameProcessor:
    """Simplified frame processor for segmenting frames into connected components.
    
    This version removes the complex merging logic and only filters out 1x1 pixel components.
    """
    
    OFFSETS4: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
    OFFSETS8: tuple[tuple[int, int], ...] = ((-1, -1), (-1, 1), (1, -1), (1, 1), (-1, 0), (1, 0), (0, -1), (0, 1))
    
    # Values to ignore when creating bounding boxes
    IGNORED_VALUES = {4, 3}
    
    # Color mapping from hex values to readable names
    COLOR_NAMES = {
        "#FFFFFF": "white", "#CCCCCC": "light gray", "#999999": "gray", 
        "#666666": "dark gray", "#333333": "very dark gray", "#000000": "black",
        "#E53AA3": "magenta", "#FF7BCC": "light pink", "#F93C31": "red", 
        "#1E93FF": "blue", "#88D8F1": "light blue", "#FFDC00": "yellow",
        "#FF851B": "orange", "#921231": "dark red", "#4FCC30": "green", 
        "#A356D6": "purple"
    }
    
    # Color mapping for grid cells (from generate_grid_image_with_zone)
    KEY_COLORS = {
        0: "#FFFFFF", 1: "#CCCCCC", 2: "#999999", 3: "#666666", 4: "#333333",
        5: "#000000", 6: "#E53AA3", 7: "#FF7BCC", 8: "#F93C31", 9: "#1E93FF",
        10: "#88D8F1", 11: "#FFDC00", 12: "#FF851B", 13: "#921231",
        14: "#4FCC30", 15: "#A356D6",
    }

    def __init__(self):
        self.connectivity_rank = 4

    def segment_frame(self, frame: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        """
        Segment `frame` into {self.connectivity_rank}-connected components (same color).

        Returns
        -------
        tuple[np.ndarray, list[dict]]
            - np.ndarray: label map with component IDs
            - list[dict]: One dict per component with keys
                - bounding_box : (x1, y1, x2, y2)   # inclusive pixel coords
                - color        : int                # original greyscale value
                - area         : int                # pixel count
                - is_rectangle : bool               # fully fills its bounding box
                - number_of_twins : int             # number of other components considered twins
                - twin_ids     : list[int]          # ids (0-based) of those twins
        """
        h, w = frame.shape
        label_map = np.zeros((h, w), dtype=int) - 1
        components: list[dict] = []
        cid = -1

        offsets = self.OFFSETS4 if self.connectivity_rank == 4 else self.OFFSETS8

        for y in range(h):
            for x in range(w):
                if label_map[y, x] != -1:
                    continue
                    
                color = int(frame[y, x])
                if color in self.IGNORED_VALUES:
                    label_map[y, x] = -2
                    continue
                    
                cid += 1
                q = deque([(y, x)])
                label_map[y, x] = cid

                min_x = max_x = x
                min_y = max_y = y
                area = 0

                while q:
                    cy, cx = q.popleft()
                    area += 1
                    min_x, max_x = min(min_x, cx), max(max_x, cx)
                    min_y, max_y = min(min_y, cy), max(max_y, cy)

                    for dy, dx in offsets:
                        ny, nx = cy + dy, cx + dx
                        if (
                            0 <= ny < h and 0 <= nx < w
                            and label_map[ny, nx] == -1
                            and frame[ny, nx] == color
                            and frame[ny, nx] not in self.IGNORED_VALUES
                        ):
                            label_map[ny, nx] = cid
                            q.append((ny, nx))

                rect_area = (max_x - min_x + 1) * (max_y - min_y + 1)
                is_rect = area == rect_area

                components.append(
                    dict(
                        bounding_box=(min_x, min_y, max_x, max_y),
                        color=color,
                        area=area,
                        is_rectangle=is_rect,
                    )
                )

        for i, comp in enumerate(components):
            twins = [
                j
                for j, other in enumerate(components)
                if i != j
                and other["area"] == comp["area"]
                and other["is_rectangle"] == comp["is_rectangle"]
                and other["color"] == comp["color"]
            ]
            comp["number_of_twins"] = len(twins)
            comp["twin_ids"] = twins

        return label_map, components

    def _filter_small_components(self, components: list[dict]) -> list[dict]:
        """
        Filter out 1x1 pixel components of any color.
        
        Args:
            components: List of component dictionaries
            
        Returns:
            List of components with 1x1 components removed
        """
        if not components:
            return components
            
        filtered_components = []
        removed_count = 0
        
        for comp in components:
            x1, y1, x2, y2 = comp["bounding_box"]
            width = x2 - x1 + 1
            height = y2 - y1 + 1
            
            if width == 1 and height == 1:
                logger.debug(f"FrameProcessor: Filtering out 1x1 component of color {comp['color']} at bbox=({x1}, {y1}, {x2}, {y2})")
                removed_count += 1
            else:
                filtered_components.append(comp)
        
        if removed_count > 0:
            logger.debug(f"FrameProcessor: Filtered out {removed_count} small 1x1 components, {len(filtered_components)} components remaining")
        
        return filtered_components

    def build_component_context(self, components: List[Dict]) -> str:
        """Build a context string from detected components.
        
        Args:
            components: List of component dictionaries from segment_frame
            
        Returns:
            A formatted string describing all components
        """
        
        n_components = len(components)
        
        # print(f"FrameProcessor: Building component context for {n_components} components")
        component_list = []
        
        for i, comp in enumerate(components):
            x1, y1, x2, y2 = comp["bounding_box"]
            color_num = comp["color"]
            
            center_x = round((x1 + x2) / 2.0)
            center_y = round((y1 + y2) / 2.0)
            
            hex_color = self.KEY_COLORS.get(color_num, "#888888")
            color_name = self.COLOR_NAMES.get(hex_color, f"unknown color {color_num}")
            
            comp_str = f"Component {i+1}: center=({center_x},{center_y}), color={color_name}"
            component_list.append(comp_str)
        
        component_context = f"Game board has {n_components} interactive components in total:\n"
        component_context += "\n".join(component_list)
        
        return component_context

    def test_functionality(self, test_grid: np.ndarray) -> None:
        """
        Test the simplified functionality with a simple test grid.
        """
        logger.info("=== TESTING SIMPLIFIED FRAMEPROCESSOR FUNCTIONALITY ===")
        logger.info(f"Test grid shape: {test_grid.shape}")
        logger.info(f"Test grid:\n{test_grid}")
        logger.info(f"Ignored values: {self.IGNORED_VALUES}")
        
        label_map, components = self.segment_frame(test_grid)
        
        logger.info(f"Final components ({len(components)}):")
        for i, comp in enumerate(components):
            logger.info(f"  Component {i}: color={comp['color']}, bbox={comp['bounding_box']}, area={comp['area']}")
        
        logger.info("=== END TEST ===")

