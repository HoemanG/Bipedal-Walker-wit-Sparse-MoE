import gymnasium as gym
import torch
import numpy as np
import os
from datetime import datetime

from tianshou.env import DummyVectorEnv
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.policy import TD3Policy
from tianshou.trainer import offpolicy_trainer

from MoE_ActorNet import MLP, Critic

os.makedirs("Models", exist_ok=True)
os.makedirs("Models/interupted_TD3", exist_ok=True)
os.makedirs("Models/final_TD3", exist_ok=True)


device = "cuda" if torch.cuda.is_available() else "cpu"
try:
    env_num = os.cpu_count() // 2 # type: ignore
except Exception as e:
    print("Couldn't get CPU count")
    raise e # re-raise e for traceback

# Set up the env
train_envs = DummyVectorEnv([
                    lambda: gym.make("BipedalWalker-v3") for _ in range(env_num)
            ])
test_envs = DummyVectorEnv([
                    lambda: gym.make("BipedalWalker-v3") for _ in range(env_num)
            ])

# Env setup
env = gym.make("BipedalWalker-v3")

state_dim = env.observation_space.shape[0] # type: ignore
action_dim = env.action_space.shape[0] # type: ignore
max_action = env.action_space.high[0] # type:ignore 


# nets
base_actor = MLP(state_dim, action_dim).to(device=device)
critic1 = Critic(state_dim, action_dim).to(device)
critic2 = Critic(state_dim, action_dim).to(device)

# optims
base_actor_optim = torch.optim.Adam(base_actor.parameters(), lr=1e-3)
critic1_optim = torch.optim.Adam(critic1.parameters(), lr=1e-3)
critic2_optim = torch.optim.Adam(critic2.parameters(), lr=1e-3)

policy = TD3Policy(
    actor=base_actor,
    actor_optim=base_actor_optim,
    critic1=critic1,
    critic1_optim=critic1_optim,
    critic2=critic2,
    critic2_optim=critic2_optim,
    tau=0.005,
    gamma=0.99,
    exploration_noise=0.1,
    policy_noise=0.2,
    noise_clip=0.5,
    update_actor_freq=2,
)

buffer = VectorReplayBuffer(
    total_size=50000,
    buffer_num=len(train_envs)
)

train_collector = Collector(policy, train_envs, buffer)
test_collector = Collector(policy, test_envs)

# collector
train_collector.collect(n_step=5000, random=True)

# train_loop
try:
    result = offpolicy_trainer(
                policy=policy,
                train_collector=train_collector,
                test_collector=test_collector,
                max_epoch=100,   # short warmup
                step_per_epoch=5000,
                step_per_collect=1000,
                episode_per_test=10,
                batch_size=256,
            )
    print("\n[BASELINE] TD3 (Tianshou) training complete!")
    print(f"Results: {result}")
    
    final_TD3_path = os.path.join("Models/final_TD3", "TD3_single.pth")
    torch.save(policy.state_dict(), final_TD3_path)
    print(f"Model saved: {final_TD3_path}")

# checkpoint
except KeyboardInterrupt:
    ts_now = datetime.now().strftime("%Y%m%d_%H%M%S")
    interrupted_path = os.path.join("Models", "interupted_TD3/", f"TD3_single_{ts_now}.pth")
    torch.save(policy.state_dict(), interrupted_path)
    print(f"\n[BASELINE] Interrupted! Saved: {interrupted_path}")

except Exception as e:
    ts_now = datetime.now().strftime("%Y%m%d_%H%M%S")
    crash_path = os.path.join("Models", "interupted_TD3/", f"TD3_single{ts_now}.pth")
    torch.save(policy.state_dict(), crash_path)
    print(f"\n[BASELINE] CRASH! Emergency save: {crash_path}")
    raise e
