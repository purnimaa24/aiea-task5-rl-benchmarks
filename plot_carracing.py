import glob
import pandas as pd
import matplotlib.pyplot as plt

files = glob.glob("*.monitor.csv")
if not files:
    raise FileNotFoundError("No Monitor CSV found")

df = pd.read_csv(files[0], comment="#")
df["timesteps"] = df["l"].cumsum()

plt.figure(figsize=(8, 5))
plt.plot(df["timesteps"], df["r"], marker="o")
plt.xlabel("Training Timesteps")
plt.ylabel("Episode Reward")
plt.title("PPO on CarRacing-v3: Reward Over Time")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("carracing_rewards.png", dpi=200)

print("Graph saved: carracing_rewards.png")
print(df[["timesteps", "r"]])
