import pygame
import random
import numpy as np

class FlappyBirdEnv:
    def __init__(self):
        pygame.init()
        self.screen = pygame.Surface((800, 800))
        self.clock = pygame.time.Clock()

        self.WIDTH, self.HEIGHT = 800, 800
        self.BIRD_X = 50
        self.PIPE_W = 50
        self.GAP_SIZE = 200
        self.PIPE_SPEED = 5

        # Physics (gentle)
        self.gravity = 0.6
        self.flap_power = -9.0
        self.max_fall_speed = 10.0

        self.reset()

    def reset(self):
        self.bird_y = self.HEIGHT // 2
        self.bird_speed_y = 0.0
        self.score = 0
        self.obstacles = []
        self.pipe_timer = 0
        self.pipe_cooldown = 60
        self.done = False

        # Spawn one pipe closer so scoring is reachable early
        self.obstacles += self.spawn_pipe_pair(x=400)
        return self.get_state()

    def spawn_pipe_pair(self, x=None):
        top_height = random.randint(100, self.HEIGHT - self.GAP_SIZE - 100)
        bottom_height = self.HEIGHT - top_height - self.GAP_SIZE
        x = self.WIDTH if x is None else int(x)
        return [
            {"rect": pygame.Rect(x, 0, self.PIPE_W, top_height), "scored": False, "type": "top"},
            {"rect": pygame.Rect(x, self.HEIGHT - bottom_height, self.PIPE_W, bottom_height), "scored": False, "type": "bottom"},
        ]

    def _find_next_top_pipe(self):
        for i in range(0, len(self.obstacles), 2):
            top_pipe = self.obstacles[i]
            if top_pipe["rect"].right >= self.BIRD_X:
                return top_pipe
        return None

    def get_state(self):
        next_top = self._find_next_top_pipe()
        if next_top is None:
            # fallback when no pipe ahead (should be rare)
            dx = float(self.WIDTH - self.BIRD_X)
            gap_y = float(self.HEIGHT // 2)
        else:
            dx = float(next_top["rect"].x - self.BIRD_X)  # left edge relative to bird
            gap_y = float(next_top["rect"].height + self.GAP_SIZE // 2)

        dy = gap_y - float(self.bird_y)

        # Normalize: dx, dy to [-1, 1]-ish range; speed normalized; include pipe speed
        dx_norm = np.clip(dx / self.WIDTH, -1.0, 1.0)
        dy_norm = np.clip(dy / self.HEIGHT, -1.0, 1.0)
        vy_norm = np.clip(self.bird_speed_y / 10.0, -1.0, 1.0)
        ps_norm = self.PIPE_SPEED / 10.0

        return np.array([dx_norm, dy_norm, vy_norm, ps_norm], dtype=np.float32)

    def step(self, action):
        if self.done:
            return self.get_state(), 0.0, True

        # Base survival reward
        reward = 0.1

        # Action
        if action == 1:
            self.bird_speed_y = self.flap_power

        # Physics
        self.bird_y += self.bird_speed_y
        self.bird_speed_y = min(self.bird_speed_y + self.gravity, self.max_fall_speed)

        # Bounds (bird is 50px tall)
        if self.bird_y <= 0 or self.bird_y >= self.HEIGHT - 50:
            self.done = True
            return self.get_state(), -10.0, True  # softer penalty helps early exploration

        # Move pipes and cull off-screen
        for pipe in self.obstacles:
            pipe["rect"].x -= self.PIPE_SPEED
        self.obstacles = [p for p in self.obstacles if p["rect"].right > 0]

        # Collision
        bird_rect = pygame.Rect(self.BIRD_X, int(self.bird_y), 50, 50)
        for pipe in self.obstacles:
            if bird_rect.colliderect(pipe["rect"]):
                self.done = True
                return self.get_state(), -10.0, True

        # Spawn
        self.pipe_timer += 1
        if self.pipe_timer >= self.pipe_cooldown:
            self.pipe_timer = 0
            self.obstacles += self.spawn_pipe_pair()

        # Shaping: encourage staying near the gap center
        _, dy_norm, _, _ = self.get_state()
        reward -= 0.002 * abs(dy_norm)

        # Score once per pair: check only top pipes
        for i in range(0, len(self.obstacles), 2):
            if i < len(self.obstacles):
                top_pipe = self.obstacles[i]
                if top_pipe["rect"].right < self.BIRD_X and not top_pipe["scored"]:
                    top_pipe["scored"] = True
                    self.score += 1
                    reward += 5.0

        return self.get_state(), reward, False