import math
import random
import sys
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Dict, List, Optional, Set, Tuple

import pygame


# -----------------------------
# Configuration & Constants
# -----------------------------

WINDOW_WIDTH = 1000
WINDOW_HEIGHT = 700

PANEL_WIDTH = 280  # Right-side control / metrics panel
GRID_MARGIN = 1    # Pixel gap between cells for grid lines

BACKGROUND_COLOR = (30, 30, 30)
GRID_BG_COLOR = (245, 245, 245)
TEXT_COLOR = (230, 230, 230)

COLOR_EMPTY = (255, 255, 255)
COLOR_WALL = (25, 25, 25)
COLOR_START = (0, 120, 215)
COLOR_GOAL = (160, 32, 240)
COLOR_FRONTIER = (255, 215, 0)
COLOR_VISITED = (70, 130, 180)
COLOR_PATH = (0, 200, 0)
COLOR_AGENT = (0, 255, 255)

BUTTON_BG = (60, 60, 60)
BUTTON_BG_ACTIVE = (90, 90, 90)
BUTTON_BORDER = (160, 160, 160)

DEFAULT_OBSTACLE_DENSITY = 0.30
MIN_OBSTACLE_DENSITY = 0.05
MAX_OBSTACLE_DENSITY = 0.60

DYNAMIC_OBSTACLE_PROBABILITY = 0.02  # Chance per simulation step when dynamic mode ON

STEPS_PER_FRAME = 4  # Search node expansions per frame (controls animation speed)
AGENT_MOVE_DELAY = 0.03  # Seconds between steps along final path


# -----------------------------
# Enums & Type Definitions
# -----------------------------


class AlgorithmType(Enum):
    ASTAR = "A* Search"
    GBFS = "Greedy Best-First Search"


class HeuristicType(Enum):
    MANHATTAN = "Manhattan"
    EUCLIDEAN = "Euclidean"


class SearchStatus(Enum):
    IDLE = auto()
    RUNNING = auto()
    SUCCESS = auto()
    FAILURE = auto()


class AgentState(Enum):
    IDLE = auto()
    SEARCHING = auto()
    MOVING = auto()
    NO_PATH = auto()


Position = Tuple[int, int]


# -----------------------------
# Core Grid & Node Structures
# -----------------------------


@dataclass
class Node:
    row: int
    col: int
    is_wall: bool = False
    is_start: bool = False
    is_goal: bool = False

    # Search-related attributes
    g_cost: float = field(default=float("inf"))
    h_cost: float = field(default=0.0)
    f_cost: float = field(default=float("inf"))
    parent: Optional["Node"] = field(default=None, compare=False)

    in_open_set: bool = field(default=False, compare=False)
    in_closed_set: bool = field(default=False, compare=False)
    in_path: bool = field(default=False, compare=False)

    def reset_search_state(self) -> None:
        self.g_cost = float("inf")
        self.h_cost = 0.0
        self.f_cost = float("inf")
        self.parent = None
        self.in_open_set = False
        self.in_closed_set = False
        self.in_path = False


class Grid:
    def __init__(self, rows: int, cols: int, grid_rect: pygame.Rect) -> None:
        self.rows = rows
        self.cols = cols
        self.grid_rect = grid_rect

        self.cell_size = min(
            grid_rect.width // cols if cols > 0 else 1,
            grid_rect.height // rows if rows > 0 else 1,
        )

        self.nodes: List[List[Node]] = [
            [Node(r, c) for c in range(cols)] for r in range(rows)
        ]

        self.start: Node = self.nodes[rows // 2][cols // 4]
        self.start.is_start = True
        self.goal: Node = self.nodes[rows // 2][(3 * cols) // 4]
        self.goal.is_goal = True

    # ------------- Utility methods -------------

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.rows and 0 <= col < self.cols

    def get_node(self, row: int, col: int) -> Node:
        return self.nodes[row][col]

    def clear_obstacles(self) -> None:
        for row in self.nodes:
            for node in row:
                if not node.is_start and not node.is_goal:
                    node.is_wall = False

    def clear_search_state(self) -> None:
        for row in self.nodes:
            for node in row:
                node.reset_search_state()

    def clear_paths_only(self) -> None:
        for row in self.nodes:
            for node in row:
                node.in_open_set = False
                node.in_closed_set = False
                node.in_path = False
                node.g_cost = float("inf")
                node.h_cost = 0.0
                node.f_cost = float("inf")
                node.parent = None

    def randomize_obstacles(self, density: float) -> None:
        self.clear_obstacles()
        for row in self.nodes:
            for node in row:
                if node.is_start or node.is_goal:
                    continue
                node.is_wall = random.random() < density

    def toggle_wall_at(self, row: int, col: int) -> None:
        node = self.get_node(row, col)
        if node.is_start or node.is_goal:
            return
        node.is_wall = not node.is_wall

    def set_start(self, row: int, col: int) -> None:
        if not self.in_bounds(row, col):
            return
        node = self.get_node(row, col)
        if node.is_goal or node.is_wall:
            return
        self.start.is_start = False
        self.start = node
        self.start.is_start = True

    def set_goal(self, row: int, col: int) -> None:
        if not self.in_bounds(row, col):
            return
        node = self.get_node(row, col)
        if node.is_start or node.is_wall:
            return
        self.goal.is_goal = False
        self.goal = node
        self.goal.is_goal = True

    def neighbors(self, node: Node) -> List[Node]:
        results: List[Node] = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = node.row + dr, node.col + dc
            if self.in_bounds(nr, nc):
                neighbor = self.get_node(nr, nc)
                if not neighbor.is_wall:
                    results.append(neighbor)
        return results

    # ------------- Dynamic obstacles -------------

    def spawn_dynamic_obstacle(
        self, probability: float, forbidden: Set[Tuple[int, int]]
    ) -> Optional[Node]:
        if random.random() > probability:
            return None

        candidates: List[Node] = []
        for row in self.nodes:
            for node in row:
                if (
                    not node.is_wall
                    and not node.is_start
                    and not node.is_goal
                    and (node.row, node.col) not in forbidden
                ):
                    candidates.append(node)

        if not candidates:
            return None

        chosen = random.choice(candidates)
        chosen.is_wall = True
        return chosen

    # ------------- Coordinate transforms -------------

    def pixel_to_cell(self, x: int, y: int) -> Optional[Tuple[int, int]]:
        if not self.grid_rect.collidepoint(x, y):
            return None
        gx = x - self.grid_rect.left
        gy = y - self.grid_rect.top
        col = gx // self.cell_size
        row = gy // self.cell_size
        if not self.in_bounds(row, col):
            return None
        return row, col

    def draw(self, surface: pygame.Surface) -> None:
        pygame.draw.rect(surface, GRID_BG_COLOR, self.grid_rect)

        for row in self.nodes:
            for node in row:
                left = self.grid_rect.left + node.col * self.cell_size
                top = self.grid_rect.top + node.row * self.cell_size
                rect = pygame.Rect(
                    left + GRID_MARGIN,
                    top + GRID_MARGIN,
                    self.cell_size - 2 * GRID_MARGIN,
                    self.cell_size - 2 * GRID_MARGIN,
                )

                color = COLOR_EMPTY
                if node.is_wall:
                    color = COLOR_WALL
                if node.in_closed_set:
                    color = COLOR_VISITED
                if node.in_open_set:
                    color = COLOR_FRONTIER
                if node.in_path:
                    color = COLOR_PATH
                if node.is_start:
                    color = COLOR_START
                if node.is_goal:
                    color = COLOR_GOAL

                pygame.draw.rect(surface, color, rect)


# -----------------------------
# Heuristics
# -----------------------------


def manhattan(a: Node, b: Node) -> float:
    return abs(a.row - b.row) + abs(a.col - b.col)


def euclidean(a: Node, b: Node) -> float:
    return math.hypot(a.row - b.row, a.col - b.col)


HEURISTIC_FUNCTIONS: Dict[HeuristicType, Callable[[Node, Node], float]] = {
    HeuristicType.MANHATTAN: manhattan,
    HeuristicType.EUCLIDEAN: euclidean,
}


# -----------------------------
# Search Algorithms
# -----------------------------


class SearchAlgorithm:
    def __init__(
        self,
        grid: Grid,
        start: Node,
        goal: Node,
        heuristic: HeuristicType,
    ) -> None:
        import heapq

        self.grid = grid
        self.start = start
        self.goal = goal
        self.heuristic_type = heuristic
        self.heuristic_fn = HEURISTIC_FUNCTIONS[heuristic]

        self.open_heap: List[Tuple[float, int, Node]] = []
        self.tie_breaker = 0
        self.status = SearchStatus.IDLE
        self.nodes_expanded = 0
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self._heapq = heapq

        self._initialize()

    def _push(self, node: Node, priority: float) -> None:
        self.tie_breaker += 1
        self._heapq.heappush(self.open_heap, (priority, self.tie_breaker, node))
        node.in_open_set = True

    def _pop(self) -> Node:
        _, _, node = self._heapq.heappop(self.open_heap)
        return node

    def _initialize(self) -> None:
        self.grid.clear_paths_only()
        self.open_heap.clear()
        self.tie_breaker = 0
        self.nodes_expanded = 0
        self.status = SearchStatus.RUNNING
        self.start_time = time.perf_counter()
        self.end_time = 0.0

        self.start.g_cost = 0.0
        self.start.h_cost = self.heuristic_fn(self.start, self.goal)
        self.start.f_cost = self._evaluate(self.start)
        self._push(self.start, self.start.f_cost)

    def _evaluate(self, node: Node) -> float:
        raise NotImplementedError

    def step(self) -> SearchStatus:
        if self.status is not SearchStatus.RUNNING:
            return self.status

        if not self.open_heap:
            self.status = SearchStatus.FAILURE
            self.end_time = time.perf_counter()
            return self.status

        current = self._pop()
        current.in_open_set = False
        current.in_closed_set = True
        self.nodes_expanded += 1

        if current is self.goal:
            self.status = SearchStatus.SUCCESS
            self.end_time = time.perf_counter()
            self._reconstruct_path()
            return self.status

        for neighbor in self.grid.neighbors(current):
            tentative_g = current.g_cost + 1.0
            if tentative_g < neighbor.g_cost:
                neighbor.parent = current
                neighbor.g_cost = tentative_g
                neighbor.h_cost = self.heuristic_fn(neighbor, self.goal)
                neighbor.f_cost = self._evaluate(neighbor)
                if not neighbor.in_open_set and not neighbor.in_closed_set:
                    self._push(neighbor, neighbor.f_cost)
                elif neighbor.in_open_set:
                    # Reinsert with updated priority
                    self._push(neighbor, neighbor.f_cost)

        return self.status

    def run_all(self) -> SearchStatus:
        while self.status is SearchStatus.RUNNING:
            self.step()
        return self.status

    def _reconstruct_path(self) -> None:
        node = self.goal
        while node is not None:
            node.in_path = True
            node = node.parent

    @property
    def path(self) -> List[Node]:
        if self.status is not SearchStatus.SUCCESS:
            return []
        path_nodes: List[Node] = []
        node = self.goal
        while node is not None:
            path_nodes.append(node)
            node = node.parent
        path_nodes.reverse()
        return path_nodes

    @property
    def execution_time_ms(self) -> float:
        if self.end_time == 0.0:
            return (time.perf_counter() - self.start_time) * 1000.0
        return (self.end_time - self.start_time) * 1000.0


class AStarSearch(SearchAlgorithm):
    def _evaluate(self, node: Node) -> float:
        return node.g_cost + node.h_cost


class GreedyBestFirstSearch(SearchAlgorithm):
    def _evaluate(self, node: Node) -> float:
        return node.h_cost


# -----------------------------
# Agent
# -----------------------------


class Agent:
    def __init__(self, grid: Grid) -> None:
        self.grid = grid
        self.state = AgentState.IDLE
        self.algorithm_type = AlgorithmType.ASTAR
        self.heuristic_type = HeuristicType.MANHATTAN
        self.dynamic_mode = False

        self.current_node: Node = grid.start
        self.current_path: List[Node] = []
        self.path_index: int = 0

        self.search: Optional[SearchAlgorithm] = None

        self.last_move_time: float = 0.0

        self.latest_nodes_expanded: int = 0
        self.latest_path_cost: float = 0.0
        self.latest_exec_time_ms: float = 0.0

    # ------------- Configuration -------------

    def set_algorithm(self, algo: AlgorithmType) -> None:
        self.algorithm_type = algo

    def set_heuristic(self, heuristic: HeuristicType) -> None:
        self.heuristic_type = heuristic

    def toggle_dynamic_mode(self) -> None:
        self.dynamic_mode = not self.dynamic_mode

    # ------------- Search & Movement -------------

    def reset(self) -> None:
        self.state = AgentState.IDLE
        self.grid.clear_search_state()
        self.current_node = self.grid.start
        self.current_path = []
        self.path_index = 0
        self.search = None
        self.latest_nodes_expanded = 0
        self.latest_path_cost = 0.0
        self.latest_exec_time_ms = 0.0

    def start_search(self) -> None:
        self.grid.clear_paths_only()
        self.current_node = self.grid.start
        self.current_path = []
        self.path_index = 0

        if self.algorithm_type == AlgorithmType.ASTAR:
            self.search = AStarSearch(
                self.grid, self.grid.start, self.grid.goal, self.heuristic_type
            )
        else:
            self.search = GreedyBestFirstSearch(
                self.grid, self.grid.start, self.grid.goal, self.heuristic_type
            )

        self.state = AgentState.SEARCHING

    def _replan_from_current(self) -> None:
        self.grid.clear_paths_only()
        if self.algorithm_type == AlgorithmType.ASTAR:
            self.search = AStarSearch(
                self.grid, self.current_node, self.grid.goal, self.heuristic_type
            )
        else:
            self.search = GreedyBestFirstSearch(
                self.grid, self.current_node, self.grid.goal, self.heuristic_type
            )
        self.state = AgentState.SEARCHING

    def update(self) -> None:
        if self.state == AgentState.SEARCHING and self.search is not None:
            for _ in range(STEPS_PER_FRAME):
                status = self.search.step()
                if status is SearchStatus.SUCCESS:
                    path = self.search.path
                    self.current_path = path
                    self.path_index = 0
                    self.state = AgentState.MOVING
                    self.current_node = path[0] if path else self.current_node
                    self.latest_nodes_expanded = self.search.nodes_expanded
                    self.latest_path_cost = max(0.0, len(path) - 1)
                    self.latest_exec_time_ms = self.search.execution_time_ms
                    self.last_move_time = time.perf_counter()
                    break
                if status is SearchStatus.FAILURE:
                    self.state = AgentState.NO_PATH
                    self.latest_nodes_expanded = self.search.nodes_expanded
                    self.latest_path_cost = float("inf")
                    self.latest_exec_time_ms = self.search.execution_time_ms
                    break

        elif self.state == AgentState.MOVING and self.current_path:
            now = time.perf_counter()
            if now - self.last_move_time >= AGENT_MOVE_DELAY:
                self.last_move_time = now
                if self.path_index < len(self.current_path) - 1:
                    self.path_index += 1
                    self.current_node = self.current_path[self.path_index]

                    if self.current_node.is_wall:
                        # Should not normally happen; handle defensively
                        self._replan_from_current()
                else:
                    self.state = AgentState.IDLE
                    self.current_node = self.grid.goal

    def handle_dynamic_obstacles(self, spawned_node: Optional[Node]) -> None:
        if (
            self.state == AgentState.MOVING
            and spawned_node is not None
            and self.current_path
        ):
            blocked_positions = {(n.row, n.col) for n in self.current_path[self.path_index :]}
            if (spawned_node.row, spawned_node.col) in blocked_positions:
                self._replan_from_current()

    def current_forbidden_cells_for_dynamic(self) -> Set[Tuple[int, int]]:
        forbidden: Set[Tuple[int, int]] = {
            (self.grid.start.row, self.grid.start.col),
            (self.grid.goal.row, self.grid.goal.col),
            (self.current_node.row, self.current_node.col),
        }
        # Slightly bias away from existing path to avoid constant re-plans
        for node in self.current_path[self.path_index :]:
            forbidden.add((node.row, node.col))
        return forbidden

    def draw_agent(self, surface: pygame.Surface, grid: Grid) -> None:
        node = self.current_node
        left = grid.grid_rect.left + node.col * grid.cell_size
        top = grid.grid_rect.top + node.row * grid.cell_size
        padding = grid.cell_size * 0.2
        rect = pygame.Rect(
            left + padding,
            top + padding,
            grid.cell_size - 2 * padding,
            grid.cell_size - 2 * padding,
        )
        pygame.draw.rect(surface, COLOR_AGENT, rect)


# -----------------------------
# Simple UI Components
# -----------------------------


class UIButton:
    def __init__(
        self,
        rect: pygame.Rect,
        label: str,
        font: pygame.font.Font,
        toggle: bool = False,
    ) -> None:
        self.rect = rect
        self.label = label
        self.font = font
        self.toggle = toggle
        self.is_active = False

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                if self.toggle:
                    self.is_active = not self.is_active
                return True
        return False

    def draw(self, surface: pygame.Surface) -> None:
        bg = BUTTON_BG_ACTIVE if self.is_active else BUTTON_BG
        pygame.draw.rect(surface, bg, self.rect, border_radius=4)
        pygame.draw.rect(surface, BUTTON_BORDER, self.rect, 1, border_radius=4)

        text_surf = self.font.render(self.label, True, TEXT_COLOR)
        text_rect = text_surf.get_rect(center=self.rect.center)
        surface.blit(text_surf, text_rect)


# -----------------------------
# Main Application
# -----------------------------


class PathfindingApp:
    def __init__(self, rows: int, cols: int) -> None:
        pygame.init()
        pygame.display.set_caption("Dynamic Informed Search Pathfinding (Pygame)")

        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        self.clock = pygame.time.Clock()

        self.font_small = pygame.font.SysFont("consolas", 16)
        self.font_medium = pygame.font.SysFont("consolas", 20)
        self.font_large = pygame.font.SysFont("consolas", 24, bold=True)

        grid_rect = pygame.Rect(
            10,
            10,
            WINDOW_WIDTH - PANEL_WIDTH - 20,
            WINDOW_HEIGHT - 20,
        )
        self.grid = Grid(rows, cols, grid_rect)
        self.agent = Agent(self.grid)

        self.obstacle_density = DEFAULT_OBSTACLE_DENSITY

        self.buttons: Dict[str, UIButton] = {}
        self._create_buttons()

        self.running = True

    # ------------- UI setup -------------

    def _create_buttons(self) -> None:
        panel_left = WINDOW_WIDTH - PANEL_WIDTH + 10
        x = panel_left
        y = 20
        w = PANEL_WIDTH - 20
        h = 32
        gap = 10

        self.buttons["start_search"] = UIButton(
            pygame.Rect(x, y, w, h), "Start Search [SPACE]", self.font_small
        )
        y += h + gap

        self.buttons["algorithm"] = UIButton(
            pygame.Rect(x, y, w, h), "Algorithm: A*", self.font_small
        )
        y += h + gap

        self.buttons["heuristic"] = UIButton(
            pygame.Rect(x, y, w, h), "Heuristic: Manhattan", self.font_small
        )
        y += h + gap

        self.buttons["dynamic"] = UIButton(
            pygame.Rect(x, y, w, h),
            "Dynamic Mode: OFF",
            self.font_small,
            toggle=True,
        )
        y += h + gap

        self.buttons["random_maze"] = UIButton(
            pygame.Rect(x, y, w, h),
            "Random Maze (density)",
            self.font_small,
        )
        y += h + gap

        self.buttons["clear_obstacles"] = UIButton(
            pygame.Rect(x, y, w, h),
            "Clear Obstacles",
            self.font_small,
        )

    # ------------- Event handling -------------

    def _handle_mouse_grid(self, event: pygame.event.Event) -> None:
        if event.type not in (pygame.MOUSEBUTTONDOWN,):
            return

        pos = event.pos
        cell = self.grid.pixel_to_cell(*pos)
        if cell is None:
            return
        row, col = cell

        mods = pygame.key.get_mods()
        s_pressed = mods & pygame.KMOD_SHIFT
        g_pressed = mods & pygame.KMOD_CTRL

        if event.button == 1:
            if s_pressed:
                self.agent.reset()
                self.grid.set_start(row, col)
                self.agent.current_node = self.grid.start
            elif g_pressed:
                self.agent.reset()
                self.grid.set_goal(row, col)
            else:
                self.agent.reset()
                self.grid.toggle_wall_at(row, col)

    def _handle_buttons(self, event: pygame.event.Event) -> None:
        for key, button in self.buttons.items():
            clicked = button.handle_event(event)
            if not clicked:
                continue

            if key == "start_search":
                self.agent.start_search()
            elif key == "algorithm":
                if self.agent.algorithm_type == AlgorithmType.ASTAR:
                    self.agent.set_algorithm(AlgorithmType.GBFS)
                    button.label = "Algorithm: GBFS"
                else:
                    self.agent.set_algorithm(AlgorithmType.ASTAR)
                    button.label = "Algorithm: A*"
                self.agent.reset()
            elif key == "heuristic":
                if self.agent.heuristic_type == HeuristicType.MANHATTAN:
                    self.agent.set_heuristic(HeuristicType.EUCLIDEAN)
                    button.label = "Heuristic: Euclidean"
                else:
                    self.agent.set_heuristic(HeuristicType.MANHATTAN)
                    button.label = "Heuristic: Manhattan"
                self.agent.reset()
            elif key == "dynamic":
                self.agent.toggle_dynamic_mode()
                button.label = (
                    "Dynamic Mode: ON" if self.agent.dynamic_mode else "Dynamic Mode: OFF"
                )
            elif key == "random_maze":
                self.agent.reset()
                self.grid.randomize_obstacles(self.obstacle_density)
            elif key == "clear_obstacles":
                self.agent.reset()
                self.grid.clear_obstacles()

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif event.key == pygame.K_SPACE:
                    self.agent.start_search()
                elif event.key == pygame.K_r:
                    self.agent.reset()
                elif event.key == pygame.K_c:
                    self.agent.reset()
                    self.grid.clear_obstacles()
                elif event.key == pygame.K_LEFTBRACKET:
                    self.obstacle_density = max(
                        MIN_OBSTACLE_DENSITY, self.obstacle_density - 0.05
                    )
                elif event.key == pygame.K_RIGHTBRACKET:
                    self.obstacle_density = min(
                        MAX_OBSTACLE_DENSITY, self.obstacle_density + 0.05
                    )
            elif event.type == pygame.MOUSEBUTTONDOWN:
                self._handle_mouse_grid(event)
                self._handle_buttons(event)

    # ------------- Update & Draw -------------

    def update(self) -> None:
        spawned_node: Optional[Node] = None
        if self.agent.dynamic_mode and self.agent.state == AgentState.MOVING:
            forbidden = self.agent.current_forbidden_cells_for_dynamic()
            spawned_node = self.grid.spawn_dynamic_obstacle(
                DYNAMIC_OBSTACLE_PROBABILITY, forbidden
            )

        self.agent.handle_dynamic_obstacles(spawned_node)
        self.agent.update()

    def _draw_panel(self) -> None:
        panel_rect = pygame.Rect(
            WINDOW_WIDTH - PANEL_WIDTH, 0, PANEL_WIDTH, WINDOW_HEIGHT
        )
        pygame.draw.rect(self.screen, BACKGROUND_COLOR, panel_rect)

        title = self.font_large.render("Controls & Metrics", True, TEXT_COLOR)
        self.screen.blit(
            title,
            (panel_rect.left + 20, panel_rect.top + 5),
        )

        for button in self.buttons.values():
            button.draw(self.screen)

        y = 260
        x = panel_rect.left + 10

        self._draw_text("Instructions:", x, y, self.font_medium)
        y += 24
        self._draw_text("LMB: toggle wall", x, y, self.font_small)
        y += 18
        self._draw_text("Shift + LMB: set Start", x, y, self.font_small)
        y += 18
        self._draw_text("Ctrl + LMB: set Goal", x, y, self.font_small)
        y += 18
        self._draw_text("R: reset search", x, y, self.font_small)
        y += 18
        self._draw_text("C: clear obstacles", x, y, self.font_small)
        y += 18
        self._draw_text("[ / ]: density +/-", x, y, self.font_small)

        y += 30
        self._draw_text("Metrics (last search):", x, y, self.font_medium)
        y += 24

        expanded = self.agent.latest_nodes_expanded
        cost = (
            "∞"
            if self.agent.latest_path_cost == float("inf")
            else f"{self.agent.latest_path_cost:.0f}"
        )
        time_ms = self.agent.latest_exec_time_ms

        self._draw_text(f"Nodes expanded: {expanded}", x, y, self.font_small)
        y += 20
        self._draw_text(f"Path cost: {cost}", x, y, self.font_small)
        y += 20
        self._draw_text(f"Exec time: {time_ms:.2f} ms", x, y, self.font_small)
        y += 30

        density_percent = int(self.obstacle_density * 100)
        self._draw_text(f"Density: {density_percent}%", x, y, self.font_small)

        y += 30
        self._draw_text("Legend:", x, y, self.font_medium)
        y += 24
        self._draw_legend_item("Frontier", COLOR_FRONTIER, x, y)
        y += 18
        self._draw_legend_item("Visited", COLOR_VISITED, x, y)
        y += 18
        self._draw_legend_item("Path", COLOR_PATH, x, y)
        y += 18
        self._draw_legend_item("Start", COLOR_START, x, y)
        y += 18
        self._draw_legend_item("Goal", COLOR_GOAL, x, y)
        y += 18
        self._draw_legend_item("Wall", COLOR_WALL, x, y)

    def _draw_text(
        self,
        text: str,
        x: int,
        y: int,
        font: pygame.font.Font,
        color: Tuple[int, int, int] = TEXT_COLOR,
    ) -> None:
        surf = font.render(text, True, color)
        self.screen.blit(surf, (x, y))

    def _draw_legend_item(
        self, label: str, color: Tuple[int, int, int], x: int, y: int
    ) -> None:
        box = pygame.Rect(x, y + 2, 14, 14)
        pygame.draw.rect(self.screen, color, box)
        pygame.draw.rect(self.screen, (0, 0, 0), box, 1)
        self._draw_text(label, x + 20, y, self.font_small)

    def draw(self) -> None:
        self.screen.fill(BACKGROUND_COLOR)
        self.grid.draw(self.screen)
        if self.agent.state in (AgentState.MOVING, AgentState.IDLE, AgentState.NO_PATH):
            self.agent.draw_agent(self.screen, self.grid)
        self._draw_panel()
        pygame.display.flip()

    # ------------- Main loop -------------

    def run(self) -> None:
        while self.running:
            self.clock.tick(60)
            self.handle_events()
            self.update()
            self.draw()
        pygame.quit()


# -----------------------------
# Entry Point & CLI
# -----------------------------


def ask_grid_dimensions() -> Tuple[int, int]:
    print("Dynamic Pathfinding Agent (Pygame)")
    print("Enter grid dimensions (rows x cols). Reasonable values: 15–40.")

    def read_int(prompt: str, default: int) -> int:
        try:
            raw = input(f"{prompt} [{default}]: ").strip()
            if not raw:
                return default
            value = int(raw)
            return max(5, min(80, value))
        except Exception:
            return default

    rows = read_int("Rows", 25)
    cols = read_int("Cols", 35)
    return rows, cols


def main() -> None:
    rows, cols = ask_grid_dimensions()
    app = PathfindingApp(rows, cols)
    app.run()


if __name__ == "__main__":
    main()