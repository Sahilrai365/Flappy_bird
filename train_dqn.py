import torch
import numpy as np
import matplotlib.pyplot as plt
from flappy_env import FlappyBirdEnv
from dqn_agent import DQNAgent

# Training parameters
NUM_EPISODES = 2000
MAX_STEPS_PER_EPISODE = 2000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_SAVE_PATH = "flappy_dqn_model.pth"


def plot_training_progress(scores, avg_scores):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(scores)
    plt.title('Episode Scores')
    plt.xlabel('Episode')
    plt.ylabel('Score')

    plt.subplot(1, 2, 2)
    plt.plot(avg_scores)
    plt.title('Average Score (Last 100 Episodes)')
    plt.xlabel('Episode')
    plt.ylabel('Average Score')

    plt.tight_layout()
    plt.savefig('training_progress.png')
    plt.close()


def main():
    # Initialize environment and agent
    env = FlappyBirdEnv()
    agent = DQNAgent(state_dim=4, action_dim=2, device=DEVICE)

    # Training metrics
    episode_scores = []
    episode_rewards = []
    avg_scores = []
    best_score = 0

    print(f"Starting training on {DEVICE}")
    print(f"Training for {NUM_EPISODES} episodes")

    for episode in range(NUM_EPISODES):
        state = env.reset()
        total_reward = 0.0
        steps = 0

        while steps < MAX_STEPS_PER_EPISODE:
            # Select and execute action
            action = agent.select_action(state)
            next_state, reward, done = env.step(action)

            # Store transition
            agent.store_transition(state, action, reward, next_state, done)

            # Train the agent
            agent.train_step()

            # Update state and metrics
            state = next_state
            total_reward += reward
            steps += 1

            if done:
                break

        # Record episode metrics
        episode_scores.append(env.score)
        episode_rewards.append(total_reward)

        # Calculate average score
        if len(episode_scores) >= 100:
            avg_score = np.mean(episode_scores[-100:])
            avg_scores.append(avg_score)
        else:
            avg_score = np.mean(episode_scores)
            avg_scores.append(avg_score)

        # Print progress
        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            print(f"Episode {episode + 1:4d} | "
                  f"Score: {env.score:2d} | "
                  f"Reward: {total_reward:7.2f} | "
                  f"Avg Reward(50): {avg_reward:7.2f} | "
                  f"Avg Score(100): {avg_score:5.2f} | "
                  f"Epsilon: {agent.epsilon:.3f}")

        # Save best model
        if env.score > best_score:
            best_score = env.score
            agent.save_model(MODEL_SAVE_PATH)
            print(f"✅ New best score: {best_score} - Model saved!")

        # Plot progress every 200 episodes
        if (episode + 1) % 200 == 0:
            plot_training_progress(episode_scores, avg_scores)

    # Final save and plot
    agent.save_model(MODEL_SAVE_PATH)
    plot_training_progress(episode_scores, avg_scores)

    print(f"\n🎉 Training completed!")
    print(f"Best score achieved: {best_score}")
    print(f"Final average score: {avg_scores[-1]:.2f}")
    print(f"Model saved to: {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()