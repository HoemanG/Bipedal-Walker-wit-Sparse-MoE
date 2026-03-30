import os
import glob
import torch
import numpy as np
import pandas as pd
import gymnasium as gym
import matplotlib.pyplot as plt
from tianshou.data import Batch
from tianshou.policy import TD3Policy

from MoE_ActorNet import MoEActor, Critic

device = "cuda" if torch.cuda.is_available() else "cpu"

class MoETD3Policy(TD3Policy):
    def __init__(self, *args, balance_coef=0.01, **kwargs):
        super().__init__(*args, **kwargs)
        self.balance_coef = balance_coef

def get_latest_checkpoint(ckpt_dir):
    checkpoints = glob.glob(os.path.join(ckpt_dir, "*.pth"))
    if not checkpoints:
        return None
    latest_ckpt = max(checkpoints, key=os.path.getmtime)
    return latest_ckpt

def main():
    # Setup directories
    os.makedirs("Reports/Table", exist_ok=True)
    os.makedirs("Reports/Graphs", exist_ok=True)

    print("Initializing environment...")
    env = gym.make("BipedalWalker-v3", render_mode="human")
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    print("Setting up model networks...")
    actor = MoEActor(state_dim, action_dim).to(device)
    critic1 = Critic(state_dim, action_dim).to(device)
    critic2 = Critic(state_dim, action_dim).to(device)

    # Dummy optimizers to satisfy Tianshou init
    actor_optim = torch.optim.Adam(actor.parameters(), lr=1e-4)
    critic1_optim = torch.optim.Adam(critic1.parameters(), lr=1e-4)
    critic2_optim = torch.optim.Adam(critic2.parameters(), lr=1e-4)

    policy = MoETD3Policy(
        actor=actor,
        actor_optim=actor_optim,
        critic1=critic1,
        critic1_optim=critic1_optim,
        critic2=critic2,
        critic2_optim=critic2_optim,
        action_space=env.action_space
    ).to(device)

    ckpt_path = get_latest_checkpoint("Models/best")
    if not ckpt_path:
        print("No checkpoint found in Models/best/")
        return
        
    print(f"Loading checkpoint: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device)
    policy.load_state_dict(checkpoint["policy"])
    policy.eval() # Disable exploration noise and fix behavior
    
    num_episodes = 5
    
    episode_rewards = []
    episode_lengths = []
    expert_usage_history = [] 

    print("Starting evaluation loop...")
    for ep in range(1, num_episodes + 1):
        obs, info = env.reset()
        done = False
        truncated = False
        reward_sum = 0
        steps = 0
        
        ep_expert_probs = []

        while not (done or truncated):
            batch = Batch(obs=[obs], info=info)
            with torch.no_grad():
                result = policy(batch)
            
            action = result.act[0]
            if isinstance(action, torch.Tensor):
                action = action.detach().cpu().numpy()
            
            # Step in env
            obs, reward, done, truncated, info = env.step(action)
            reward_sum += reward
            steps += 1
            
            # Track expert probabilities if available
            if hasattr(policy.actor, "last_expert_probs"):
                # Move to cpu and convert to numpy array
                ep_expert_probs.append(policy.actor.last_expert_probs.cpu().numpy())

        print(f"Episode {ep} | Reward: {reward_sum:.2f} | Steps: {steps}")
        episode_rewards.append(reward_sum)
        episode_lengths.append(steps)
        
        if ep_expert_probs:
            # Average probabilities across the entire episode
            avg_probs = np.mean(ep_expert_probs, axis=0)
            expert_usage_history.append(avg_probs)
        else:
            expert_usage_history.append(np.zeros(policy.actor.n_experts))

    env.close()
    print("Evaluation completed. Saving reports...")

    # Data structuring
    df = pd.DataFrame({
        "Episode": range(1, num_episodes + 1),
        "Reward": episode_rewards,
        "Length": episode_lengths
    })
    
    # Process expert utilization
    if expert_usage_history:
        num_experts = len(expert_usage_history[0])
        expert_columns = [f"Expert_{i}_Prob" for i in range(num_experts)]
        expert_df = pd.DataFrame(expert_usage_history, columns=expert_columns)
        
        # Merge dataframes
        df_full = pd.concat([df, expert_df], axis=1)
    else:
        df_full = df
    
    # Save CSV
    csv_path = "Reports/Table/test_results.csv"
    df_full.to_csv(csv_path, index=False)
    print(f"Saved results to {csv_path}")

    # Plot Rewards
    plt.figure(figsize=(10, 5))
    plt.plot(df["Episode"], df["Reward"], marker='o', linestyle='-', color='b', label='Total Reward')
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Evaluation Rewards over Episodes")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("Reports/Graphs/rewards.png")
    plt.close()
    print("Saved reward plot to Reports/Graphs/rewards.png")

    # Plot Expert Utilization 
    if expert_usage_history:
        plt.figure(figsize=(10, 5))
        for i, col in enumerate(expert_columns):
            plt.plot(df["Episode"], expert_df[col], marker='s', linestyle='--', label=f'Expert {i}')
        plt.xlabel("Episode")
        plt.ylabel("Average Action Probability")
        plt.title("Expert Utilization per Episode")
        plt.grid(True)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig("Reports/Graphs/expert_probabilities.png")
        plt.close()
        print("Saved expert probability plot to Reports/Graphs/expert_probabilities.png")

if __name__ == "__main__":
    main()
