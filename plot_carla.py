from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib.pyplot as plt

log_dir = "/home/ubuntu/persistent/carla-gym-env/tensorboard_DQN/SAC_CARLA_1"

ea = EventAccumulator(log_dir)
ea.Reload()

events = ea.Scalars("rollout/ep_rew_mean")
steps = [event.step for event in events]
rewards = [event.value for event in events]

if not rewards:
    raise RuntimeError("No CARLA episode rewards recorded yet.")

plt.figure(figsize=(8, 5))
plt.plot(steps, rewards, marker="o")
plt.xlabel("Training Timesteps")
plt.ylabel("Mean Episode Reward")
plt.title("SAC on CARLA Gym: Reward Over Time")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("/home/ubuntu/persistent/task5/carla_rewards.png", dpi=200)

print("Graph saved: carla_rewards.png")
print("Reward points:", len(rewards))
print("Steps:", steps)
print("Rewards:", rewards)
