import pygame
import torch
from flappy_env import FlappyBirdEnv
from dqn_agent import DQN

# Constants
STATE_DIM = 4
ACTION_DIM = 2
MODEL_PATH = "flappy_dqn_model.pth"
WINDOW_WIDTH = 800
WINDOW_HEIGHT = 800
FPS = 60

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
YELLOW = (255, 255, 0)


class GameRenderer:
    def __init__(self):
        pygame.init()
        self.window = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Flappy Bird - AI Playing")
        self.font = pygame.font.Font(None, 36)
        self.clock = pygame.time.Clock()

    def draw_game(self, env):
        self.window.fill(WHITE)

        # Draw bird
        bird_rect = pygame.Rect(env.BIRD_X, int(env.bird_y), 50, 50)
        pygame.draw.rect(self.window, RED, bird_rect)
        pygame.draw.rect(self.window, BLACK, bird_rect, 2)

        # Draw pipes
        for pipe in env.obstacles:
            color = GREEN if pipe["type"] == "top" else BLUE
            pygame.draw.rect(self.window, color, pipe["rect"])
            pygame.draw.rect(self.window, BLACK, pipe["rect"], 2)

        # Draw score
        score_text = self.font.render(f"Score: {env.score}", True, BLACK)
        self.window.blit(score_text, (10, 10))

        # Draw epsilon (for debugging)
        if hasattr(self, 'epsilon'):
            epsilon_text = self.font.render(f"Epsilon: {self.epsilon:.3f}", True, BLACK)
            self.window.blit(epsilon_text, (10, 50))

        # Draw state info (for debugging)
        state = env.get_state()
        state_text = self.font.render(f"State: [{state[0]:.2f}, {state[1]:.2f}, {state[2]:.2f}, {state[3]:.2f}]", True,
                                      BLACK)
        self.window.blit(state_text, (10, WINDOW_HEIGHT - 30))

        pygame.display.flip()

    def draw_game_over(self, final_score):
        # Semi-transparent overlay
        overlay = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
        overlay.set_alpha(128)
        overlay.fill(BLACK)
        self.window.blit(overlay, (0, 0))

        # Game over text
        game_over_text = self.font.render("Game Over!", True, RED)
        score_text = self.font.render(f"Final Score: {final_score}", True, WHITE)
        restart_text = self.font.render("Press SPACE to restart or ESC to quit", True, WHITE)

        # Center the text
        go_rect = game_over_text.get_rect(center=(WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 - 50))
        score_rect = score_text.get_rect(center=(WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2))
        restart_rect = restart_text.get_rect(center=(WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 + 50))

        self.window.blit(game_over_text, go_rect)
        self.window.blit(score_text, score_rect)
        self.window.blit(restart_text, restart_rect)

        pygame.display.flip()


def load_trained_model(device):
    """Load the trained DQN model"""
    try:
        model = DQN(STATE_DIM, ACTION_DIM).to(device)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        print(f"✅ Model loaded successfully from {MODEL_PATH}")
        return model
    except FileNotFoundError:
        print(f"❌ Model file not found: {MODEL_PATH}")
        print("Please train the model first by running train_dqn.py")
        return None
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None


def select_action(model, device, state):
    """Select action using the trained model"""
    with torch.no_grad():
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        q_values = model(state_tensor)
        action = q_values.argmax().item()
    return action


def main():
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    model = load_trained_model(device)
    if model is None:
        return

    # Initialize game components
    env = FlappyBirdEnv()
    renderer = GameRenderer()

    # Game state
    state = env.reset()
    running = True
    game_over = False

    print("🎮 Game started! Watch the AI play Flappy Bird")
    print("Press ESC to quit, SPACE to restart when game over")

    while running:
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE and game_over:
                    # Restart game
                    state = env.reset()
                    game_over = False
                elif event.key == pygame.K_h:
                    # Toggle human control for testing
                    action = 1  # Flap
                    state, reward, game_over = env.step(action)

        if not game_over:
            # AI selects action
            action = select_action(model, device, state)

            # Execute action
            next_state, reward, done = env.step(action)
            state = next_state

            if done:
                game_over = True
                print(f"🎯 Game Over! Final Score: {env.score}")

        # Render game
        if game_over:
            renderer.draw_game_over(env.score)
        else:
            renderer.draw_game(env)

        # Control frame rate
        renderer.clock.tick(FPS)

    pygame.quit()
    print("👋 Thanks for watching!")


if __name__ == "__main__":
    main()