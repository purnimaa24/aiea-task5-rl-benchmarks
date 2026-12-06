import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

# Create the CarRacing environment
env = gym.make("CarRacing-v3", continuous=True)
env = Monitor(env, filename="carracing_rewards.csv")

# Set up PPO with TensorBoard logging
model = PPO(
    "CnnPolicy",
    env,
    verbose=1,
    device="cpu",
    n_steps=256,
    batch_size=64,
    tensorboard_log="./tensorboard_logs/",
)

# Train for an initial benchmark
model.learn(total_timesteps=5000, tb_log_name="PPO_CarRacing")
model.save("ppo_carracing")
env.close()

print("Training complete! Model and rewards saved.")
