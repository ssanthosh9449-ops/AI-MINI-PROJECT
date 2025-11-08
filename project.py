"""
Pac-Man Game with A* Pathfinding AI
====================================
A classic Pac-Man implementation featuring:
- Manual control with arrow keys
- AI mode using A* pathfinding algorithm
- Four ghosts with different behaviors (chase, ambush, patrol, random)
- Toggle between manual and AI modes with SPACE key

Controls:
- Arrow Keys: Move Pac-Man (manual mode)
- SPACE: Toggle AI mode on/off
- R: Restart game
"""

import pygame
import heapq
import sys

# ============================================================================
# INITIALIZATION
# ============================================================================

pygame.init()

# ============================================================================
# CONSTANTS
# ============================================================================

# Display settings
CELL_SIZE = 30
COLS = 19
ROWS = 22
WIDTH = COLS * CELL_SIZE
HEIGHT = ROWS * CELL_SIZE + 60  # Extra space for UI
FPS = 8

# Color definitions
BLACK = (0, 0, 0)
BLUE = (0, 0, 255)
YELLOW = (255, 255, 0)
WHITE = (255, 255, 255)
RED = (255, 0, 0)
PINK = (255, 192, 203)
CYAN = (0, 255, 255)
ORANGE = (255, 184, 82)
GREEN = (0, 255, 0)

# Maze layout: 0=empty/ghost house, 1=wall, 2=dot, 3=power pellet
MAZE = [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1],
    [1, 2, 1, 1, 2, 1, 1, 1, 2, 1, 2, 1, 1, 1, 2, 1, 1, 2, 1],
    [1, 3, 1, 1, 2, 1, 1, 1, 2, 1, 2, 1, 1, 1, 2, 1, 1, 3, 1],
    [1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1],
    [1, 2, 1, 1, 2, 1, 2, 1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 2, 1],
    [1, 2, 2, 2, 2, 1, 2, 2, 2, 1, 2, 2, 2, 1, 2, 2, 2, 2, 1],
    [1, 1, 1, 1, 2, 1, 1, 1, 0, 1, 0, 1, 1, 1, 2, 1, 1, 1, 1],
    [1, 2, 2, 2, 2, 1, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2, 2, 2, 1],
    [1, 1, 1, 1, 2, 1, 0, 1, 1, 0, 1, 1, 0, 1, 2, 1, 1, 1, 1],
    [0, 0, 0, 0, 2, 0, 0, 1, 0, 0, 0, 1, 0, 0, 2, 0, 0, 0, 0],
    [1, 1, 1, 1, 2, 1, 0, 1, 1, 1, 1, 1, 0, 1, 2, 1, 1, 1, 1],
    [1, 2, 2, 2, 2, 1, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2, 2, 2, 1],
    [1, 1, 1, 1, 2, 1, 0, 1, 1, 1, 1, 1, 0, 1, 2, 1, 1, 1, 1],
    [1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1],
    [1, 2, 1, 1, 2, 1, 1, 1, 2, 1, 2, 1, 1, 1, 2, 1, 1, 2, 1],
    [1, 3, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 2, 3, 1],
    [1, 1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 2, 1, 2, 1, 2, 1, 1],
    [1, 2, 2, 2, 2, 1, 2, 2, 2, 1, 2, 2, 2, 1, 2, 2, 2, 2, 1],
    [1, 2, 1, 1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 2, 1],
    [1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
]


# ============================================================================
# A* PATHFINDING NODE CLASS
# ============================================================================

class Node:
    """
    Represents a node in the A* pathfinding algorithm.
    
    Attributes:
        x, y: Grid coordinates
        g: Cost from start to current node
        h: Heuristic cost from current node to goal
        f: Total cost (g + h)
        parent: Reference to parent node for path reconstruction
    """
    
    def __init__(self, x, y, g=0, h=0, parent=None):
        self.x = x
        self.y = y
        self.g = g
        self.h = h
        self.f = g + h
        self.parent = parent
    
    def __lt__(self, other):
        """Compare nodes based on f-cost for priority queue."""
        return self.f < other.f
    
    def __eq__(self, other):
        """Check if two nodes are at the same position."""
        return self.x == other.x and self.y == other.y


# ============================================================================
# PAC-MAN CHARACTER CLASS
# ============================================================================

class PacMan:
    """
    Pac-Man character with movement and animation.
    """
    
    def __init__(self):
        """Initialize Pac-Man at starting position."""
        self.x = 9
        self.y = 17
        self.direction = 0  # 0=right, 1=down, 2=left, 3=up
        self.next_direction = 0
        self.mouth_open = 0  # Animation counter for mouth
    
    def update(self, maze):
        """
        Update Pac-Man's position and animation.
        
        Args:
            maze: 2D list representing the game maze
        """
        # Attempt to change direction if requested
        dx, dy = self.get_direction_delta(self.next_direction)
        new_x = self.x + dx
        new_y = self.y + dy
        
        if self.is_valid_move(new_x, new_y, maze):
            self.direction = self.next_direction
        
        # Move in current direction
        dx, dy = self.get_direction_delta(self.direction)
        new_x = self.x + dx
        new_y = self.y + dy
        
        if self.is_valid_move(new_x, new_y, maze):
            self.x = new_x
            self.y = new_y
        
        # Update mouth animation
        self.mouth_open = (self.mouth_open + 1) % 20
    
    def get_direction_delta(self, direction):
        """
        Convert direction to coordinate delta.
        
        Args:
            direction: Integer representing direction (0-3)
            
        Returns:
            Tuple of (dx, dy) for the given direction
        """
        deltas = [(1, 0), (0, 1), (-1, 0), (0, -1)]
        return deltas[direction]
    
    def is_valid_move(self, x, y, maze):
        """
        Check if a position is valid (within bounds and not a wall).
        
        Args:
            x, y: Coordinates to check
            maze: 2D list representing the game maze
            
        Returns:
            Boolean indicating if the move is valid
        """
        if 0 <= x < COLS and 0 <= y < ROWS:
            return maze[y][x] != 1
        return False
    
    def draw(self, screen):
        """
        Draw Pac-Man with mouth animation.
        
        Args:
            screen: Pygame surface to draw on
        """
        cx = int(self.x * CELL_SIZE + CELL_SIZE // 2)
        cy = int(self.y * CELL_SIZE + CELL_SIZE // 2)
        radius = CELL_SIZE // 2 - 3
        
        if self.mouth_open < 10:
            # Closed mouth - draw full circle
            pygame.draw.circle(screen, YELLOW, (cx, cy), radius)
        else:
            # Open mouth - draw pac-man shape
            import math
            start_angle = [0, 90, 180, 270][self.direction]
            points = [(cx, cy)]
            
            for angle in range(start_angle + 30, start_angle + 330, 10):
                rad = math.radians(angle)
                px = cx + int(radius * math.cos(rad))
                py = cy - int(radius * math.sin(rad))
                points.append((px, py))
            
            pygame.draw.polygon(screen, YELLOW, points)


# ============================================================================
# GHOST CHARACTER CLASS
# ============================================================================

class Ghost:
    """
    Ghost enemy with AI behavior patterns.
    
    Each ghost has a unique behavior:
    - 'chase': Directly pursues Pac-Man
    - 'ambush': Targets position ahead of Pac-Man
    - 'patrol': Moves between corner positions
    - 'random': Switches between chasing and fleeing
    """
    
    def __init__(self, x, y, color, chase_mode='chase'):
        """
        Initialize ghost with starting position and behavior.
        
        Args:
            x, y: Starting grid coordinates
            color: RGB tuple for ghost color
            chase_mode: String defining ghost behavior pattern
        """
        self.start_x = x
        self.start_y = y
        self.x = x
        self.y = y
        self.color = color
        self.direction = 0
        self.move_timer = 0
        self.chase_mode = chase_mode
    
    def get_target_pos(self, pacman_x, pacman_y, pacman_dir):
        """
        Calculate target position based on ghost's behavior pattern.
        
        Args:
            pacman_x, pacman_y: Pac-Man's current position
            pacman_dir: Pac-Man's current direction
            
        Returns:
            Tuple of (target_x, target_y) coordinates
        """
        if self.chase_mode == 'chase':
            # Red ghost - directly chase Pac-Man's current position
            return pacman_x, pacman_y
        
        elif self.chase_mode == 'ambush':
            # Pink ghost - target 4 cells ahead of Pac-Man
            dx, dy = [(4, 0), (0, 4), (-4, 0), (0, -4)][pacman_dir]
            target_x = max(0, min(COLS - 1, pacman_x + dx))
            target_y = max(0, min(ROWS - 1, pacman_y + dy))
            return target_x, target_y
        
        elif self.chase_mode == 'patrol':
            # Cyan ghost - patrol between corner positions
            corners = [(2, 2), (COLS - 3, 2), (COLS - 3, ROWS - 3), (2, ROWS - 3)]
            
            # Find nearest corner
            min_dist = float('inf')
            target = corners[0]
            for corner in corners:
                dist = abs(self.x - corner[0]) + abs(self.y - corner[1])
                if dist < min_dist:
                    min_dist = dist
                    target = corner
            return target
        
        else:
            # Orange ghost - random behavior (chase when far, flee when close)
            dist_to_pacman = abs(self.x - pacman_x) + abs(self.y - pacman_y)
            if dist_to_pacman > 8:
                return pacman_x, pacman_y  # Chase if far away
            else:
                return 2, ROWS - 3  # Run to corner if close
    
    def get_best_direction(self, target_x, target_y, maze):
        """
        Choose the best direction to move towards target.
        
        Args:
            target_x, target_y: Target coordinates
            maze: 2D list representing the game maze
            
        Returns:
            Integer representing best direction (0-3)
        """
        import random
        
        best_dir = self.direction
        min_dist = float('inf')
        valid_dirs = []
        
        # Evaluate all four directions
        for d in range(4):
            # Avoid sudden direction reversal unless stuck
            if (d + 2) % 4 == self.direction and len(valid_dirs) > 0:
                continue
            
            dx, dy = [(1, 0), (0, 1), (-1, 0), (0, -1)][d]
            nx = self.x + dx
            ny = self.y + dy
            
            # Ghosts can move through ghost house (value 0) and corridors
            if 0 <= nx < COLS and 0 <= ny < ROWS and maze[ny][nx] != 1:
                dist = abs(nx - target_x) + abs(ny - target_y)
                valid_dirs.append((d, dist))
                
                if dist < min_dist:
                    min_dist = dist
                    best_dir = d
        
        # If stuck, allow any direction including reverse
        if not valid_dirs:
            for d in range(4):
                dx, dy = [(1, 0), (0, 1), (-1, 0), (0, -1)][d]
                nx = self.x + dx
                ny = self.y + dy
                
                if 0 <= nx < COLS and 0 <= ny < ROWS and maze[ny][nx] != 1:
                    dist = abs(nx - target_x) + abs(ny - target_y)
                    valid_dirs.append((d, dist))
                    
                    if dist < min_dist:
                        min_dist = dist
                        best_dir = d
        
        # Add occasional randomness for unpredictability
        if valid_dirs and random.random() < 0.1:
            best_dir = random.choice([d for d, dist in valid_dirs])
        
        return best_dir if valid_dirs else self.direction
    
    def update(self, maze, pacman_x, pacman_y, pacman_dir):
        """
        Update ghost position and AI behavior.
        
        Args:
            maze: 2D list representing the game maze
            pacman_x, pacman_y: Pac-Man's current position
            pacman_dir: Pac-Man's current direction
        """
        self.move_timer += 1
        
        # Move every 3 frames (slower than Pac-Man)
        if self.move_timer >= 3:
            self.move_timer = 0
            
            # Determine target based on behavior pattern
            target_x, target_y = self.get_target_pos(pacman_x, pacman_y, pacman_dir)
            
            # Choose best direction toward target
            self.direction = self.get_best_direction(target_x, target_y, maze)
            
            # Execute move
            dx, dy = [(1, 0), (0, 1), (-1, 0), (0, -1)][self.direction]
            new_x = self.x + dx
            new_y = self.y + dy
            
            if 0 <= new_x < COLS and 0 <= new_y < ROWS and maze[new_y][new_x] != 1:
                self.x = new_x
                self.y = new_y
    
    def reset(self):
        """Reset ghost to starting position."""
        self.x = self.start_x
        self.y = self.start_y
    
    def draw(self, screen):
        """
        Draw ghost with classic ghost shape and eyes.
        
        Args:
            screen: Pygame surface to draw on
        """
        cx = int(self.x * CELL_SIZE + CELL_SIZE // 2)
        cy = int(self.y * CELL_SIZE + CELL_SIZE // 2)
        radius = CELL_SIZE // 2 - 3
        
        # Create transparent surface for ghost body
        s = pygame.Surface((radius * 2, radius * 2 + 5), pygame.SRCALPHA)
        
        # Draw ghost body (rounded top)
        pygame.draw.circle(s, self.color, (radius, radius), radius)
        pygame.draw.rect(s, self.color, (0, radius, radius * 2, radius + 5))
        
        # Draw wavy bottom edge
        for i in range(0, radius * 2, 6):
            pygame.draw.circle(s, self.color, (i, radius * 2 + 2), 3)
        
        screen.blit(s, (cx - radius, cy - radius))
        
        # Draw eyes
        pygame.draw.circle(screen, WHITE, (cx - 5, cy - 5), 4)
        pygame.draw.circle(screen, WHITE, (cx + 5, cy - 5), 4)
        pygame.draw.circle(screen, BLACK, (cx - 5, cy - 5), 2)
        pygame.draw.circle(screen, BLACK, (cx + 5, cy - 5), 2)


# ============================================================================
# MAIN GAME CLASS
# ============================================================================

class Game:
    """
    Main game controller managing game state, AI, and rendering.
    """
    
    def __init__(self):
        """Initialize game window and components."""
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Pac-Man with A* AI")
        self.clock = pygame.time.Clock()
        self.reset_game()
        
        # AI state
        self.ai_mode = False
        self.ai_path = []
        self.ai_target = None
    
    def reset_game(self):
        """Reset all game state to initial values."""
        self.maze = [row[:] for row in MAZE]
        self.pacman = PacMan()
        
        # Initialize ghosts with different behaviors in ghost house
        self.ghosts = [
            Ghost(8, 10, RED, 'chase'),      # Red - Direct chaser
            Ghost(9, 10, PINK, 'ambush'),    # Pink - Ambusher
            Ghost(10, 10, CYAN, 'patrol'),   # Cyan - Corner patrol
            Ghost(11, 10, ORANGE, 'random')  # Orange - Mixed behavior
        ]
        
        self.score = 0
        self.lives = 3
        self.game_over = False
    
    def heuristic(self, x1, y1, x2, y2):
        """
        Calculate Manhattan distance heuristic for A*.
        
        Args:
            x1, y1: Start coordinates
            x2, y2: Goal coordinates
            
        Returns:
            Integer Manhattan distance
        """
        return abs(x1 - x2) + abs(y1 - y2)
    
    def a_star(self, start_x, start_y, goal_x, goal_y):
        """
        A* pathfinding algorithm to find optimal path.
        
        Args:
            start_x, start_y: Starting coordinates
            goal_x, goal_y: Goal coordinates
            
        Returns:
            List of (x, y) tuples representing the path, or empty list if no path
        """
        start = Node(start_x, start_y)
        goal = Node(goal_x, goal_y)
        
        open_set = []
        heapq.heappush(open_set, start)
        closed_set = set()
        
        while open_set:
            current = heapq.heappop(open_set)
            
            # Goal reached - reconstruct path
            if current.x == goal.x and current.y == goal.y:
                path = []
                while current.parent:
                    path.append((current.x, current.y))
                    current = current.parent
                return list(reversed(path))
            
            closed_set.add((current.x, current.y))
            
            # Explore neighbors in all 4 directions
            for dx, dy in [(1, 0), (0, 1), (-1, 0), (0, -1)]:
                nx, ny = current.x + dx, current.y + dy
                
                if (nx, ny) in closed_set:
                    continue
                
                # Check if neighbor is valid (not wall, within bounds)
                if 0 <= nx < COLS and 0 <= ny < ROWS and self.maze[ny][nx] != 1:
                    g = current.g + 1
                    h = self.heuristic(nx, ny, goal.x, goal.y)
                    neighbor = Node(nx, ny, g, h, current)
                    
                    # Check if neighbor already in open set with better path
                    existing = None
                    for node in open_set:
                        if node.x == nx and node.y == ny:
                            existing = node
                            break
                    
                    if existing is None:
                        heapq.heappush(open_set, neighbor)
                    elif g < existing.g:
                        # Found better path to existing node
                        existing.g = g
                        existing.f = g + h
                        existing.parent = current
        
        return []  # No path found
    
    def find_nearest_dot(self):
        """
        Find the nearest collectible (dot or power pellet).
        
        Returns:
            Tuple of (x, y) coordinates of nearest dot, or None if none exist
        """
        min_dist = float('inf')
        target = None
        px, py = self.pacman.x, self.pacman.y
        
        for y in range(ROWS):
            for x in range(COLS):
                if self.maze[y][x] in [2, 3]:  # Dot or power pellet
                    dist = self.heuristic(px, py, x, y)
                    if dist < min_dist:
                        min_dist = dist
                        target = (x, y)
        
        return target
    
    def update_ai(self):
        """Update AI pathfinding and set Pac-Man's direction."""
        # Recalculate path if empty or target reached
        if not self.ai_path:
            self.ai_target = self.find_nearest_dot()
            if self.ai_target:
                self.ai_path = self.a_star(
                    self.pacman.x, self.pacman.y,
                    self.ai_target[0], self.ai_target[1]
                )
        
        # Follow the calculated path
        if self.ai_path:
            next_pos = self.ai_path[0]
            
            # Check if we've reached the next waypoint
            if self.pacman.x == next_pos[0] and self.pacman.y == next_pos[1]:
                self.ai_path.pop(0)
                if not self.ai_path:
                    return
                next_pos = self.ai_path[0] if self.ai_path else None
            
            if next_pos:
                # Determine direction to move towards next waypoint
                dx = next_pos[0] - self.pacman.x
                dy = next_pos[1] - self.pacman.y
                
                if dx > 0:
                    self.pacman.next_direction = 0  # Right
                elif dx < 0:
                    self.pacman.next_direction = 2  # Left
                elif dy > 0:
                    self.pacman.next_direction = 1  # Down
                elif dy < 0:
                    self.pacman.next_direction = 3  # Up
    
    def draw_maze(self):
        """Draw the maze including walls, dots, and power pellets."""
        for y in range(ROWS):
            for x in range(COLS):
                cell = self.maze[y][x]
                px = x * CELL_SIZE
                py = y * CELL_SIZE
                
                if cell == 1:  # Wall
                    pygame.draw.rect(self.screen, BLUE, (px, py, CELL_SIZE, CELL_SIZE))
                    pygame.draw.rect(self.screen, (0, 0, 150), 
                                   (px, py, CELL_SIZE, CELL_SIZE), 2)
                elif cell == 2:  # Regular dot
                    cx = px + CELL_SIZE // 2
                    cy = py + CELL_SIZE // 2
                    pygame.draw.circle(self.screen, WHITE, (cx, cy), 3)
                elif cell == 3:  # Power pellet
                    cx = px + CELL_SIZE // 2
                    cy = py + CELL_SIZE // 2
                    pygame.draw.circle(self.screen, WHITE, (cx, cy), 6)
    
    def draw_path(self):
        """Visualize the AI's calculated path."""
        if self.ai_mode and self.ai_path:
            for i, (x, y) in enumerate(self.ai_path):
                cx = x * CELL_SIZE + CELL_SIZE // 2
                cy = y * CELL_SIZE + CELL_SIZE // 2
                color = GREEN if i == 0 else (0, 150, 0)
                pygame.draw.circle(self.screen, color, (cx, cy), 4)
    
    def check_collision(self):
        """Check and handle collisions with dots and ghosts."""
        px, py = self.pacman.x, self.pacman.y
        
        # Check dot/pellet collection
        if self.maze[py][px] == 2:
            self.maze[py][px] = 0
            self.score += 10
            if self.ai_mode:
                self.ai_path = []  # Recalculate path after collecting
        elif self.maze[py][px] == 3:
            self.maze[py][px] = 0
            self.score += 50
            if self.ai_mode:
                self.ai_path = []
        
        # Check ghost collision
        for ghost in self.ghosts:
            if self.pacman.x == ghost.x and self.pacman.y == ghost.y:
                self.lives -= 1
                if self.lives > 0:
                    # Reset positions
                    self.pacman.x = 9
                    self.pacman.y = 17
                    for g in self.ghosts:
                        g.reset()
                    self.ai_path = []
                else:
                    self.game_over = True
    
    def draw_ui(self):
        """Draw score, lives, mode indicator, and instructions."""
        font = pygame.font.Font(None, 36)
        
        # Score and lives
        score_text = font.render(f"Score: {self.score}", True, WHITE)
        lives_text = font.render(f"Lives: {self.lives}", True, WHITE)
        
        # Mode indicator (colored based on mode)
        mode_color = GREEN if self.ai_mode else YELLOW
        mode_text = font.render(
            f"Mode: {'AI (A*)' if self.ai_mode else 'Manual'}", 
            True, mode_color
        )
        
        self.screen.blit(score_text, (10, HEIGHT - 50))
        self.screen.blit(lives_text, (210, HEIGHT - 50))
        self.screen.blit(mode_text, (360, HEIGHT - 50))
        
        # Game over message
        if self.game_over:
            game_over_text = font.render("GAME OVER - Press R to Restart", True, RED)
            text_rect = game_over_text.get_rect(center=(WIDTH // 2, HEIGHT // 2))
            pygame.draw.rect(self.screen, BLACK, text_rect.inflate(20, 20))
            self.screen.blit(game_over_text, text_rect)
        
        # Control instructions
        small_font = pygame.font.Font(None, 22)
        instructions = small_font.render(
            "SPACE: Toggle AI | Arrow Keys: Move | R: Restart", 
            True, WHITE
        )
        self.screen.blit(instructions, (10, HEIGHT - 25))
    
    def run(self):
        """Main game loop."""
        running = True
        
        while running:
            # Event handling
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        # Toggle AI mode
                        self.ai_mode = not self.ai_mode
                        self.ai_path = []
                        print(f"Switched to {'AI' if self.ai_mode else 'Manual'} mode")
                    
                    elif event.key == pygame.K_r:
                        # Restart game
                        self.reset_game()
                        self.ai_path = []
                    
                    elif not self.ai_mode and not self.game_over:
                        # Manual control (only when not in AI mode)
                        if event.key == pygame.K_RIGHT:
                            self.pacman.next_direction = 0
                        elif event.key == pygame.K_DOWN:
                            self.pacman.next_direction = 1
                        elif event.key == pygame.K_LEFT:
                            self.pacman.next_direction = 2
                        elif event.key == pygame.K_UP:
                            self.pacman.next_direction = 3
            
            # Game logic updates (only when game is active)
            if not self.game_over:
                # Update AI pathfinding if in AI mode
                if self.ai_mode:
                    self.update_ai()
                
                # Update all game objects
                self.pacman.update(self.maze)
                for ghost in self.ghosts:
                    ghost.update(self.maze, self.pacman.x, 
                               self.pacman.y, self.pacman.direction)
                
                # Check for collisions
                self.check_collision()
            
            # Rendering
            self.screen.fill(BLACK)
            self.draw_maze()
            self.draw_path()  # Show AI path if active
            self.pacman.draw(self.screen)
            for ghost in self.ghosts:
                ghost.draw(self.screen)
            self.draw_ui()
            
            # Update display and maintain framerate
            pygame.display.flip()
            self.clock.tick(FPS)
        
        # Cleanup
        pygame.quit()
        sys.exit()


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    game = Game()
    game.run()
