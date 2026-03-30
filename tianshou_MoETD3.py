import gymnasium as gym
import torch
import numpy as np
import os
from datetime import datetime

from tianshou.env import DummyVectorEnv
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.policy import TD3Policy
from tianshou.trainer import offpolicy_trainer

from MoE_ActorNet import MLP, MoEActor, Critic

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
# print(max_action)

def save_checkpoint(path, policy, actor_optim, critic1_optim, critic2_optim, epoch=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    checkpoint = {
        "policy": policy.state_dict(),
        "actor_optim": actor_optim.state_dict(),
        "critic1_optim": critic1_optim.state_dict(),
        "critic2_optim": critic2_optim.state_dict(),
        "epoch": epoch,
    }

    torch.save(checkpoint, path)
    print(f"[CHECKPOINT] Saved to {path}")

def save_fn(policy):
    ts_now = datetime.now().strftime("%Y%m%d_%H%M%S")
    interrupted_path = os.path.join("Models", "interupted/", f"TD3_MoE_{ts_now}.pth")
    save_checkpoint(
        path=interrupted_path,
        policy=policy,
        actor_optim=actor_optim,
        critic1_optim=critic1_optim,
        critic2_optim=critic2_optim
    )

current_epoch = {"value": 0}  # mutable container

def train_fn(epoch, env_step):
    current_epoch["value"] = epoch

def save_best_fn(policy):
    os.makedirs("Models/best", exist_ok=True)
    best_path = os.path.join("Models", "best", "TD3_MoE_Best.pth")
    save_checkpoint(
        path=best_path,
        policy=policy,
        actor_optim=actor_optim,
        critic1_optim=critic1_optim,
        critic2_optim=critic2_optim,
        epoch=current_epoch["value"]
    )


class MoETD3Policy(TD3Policy):
    def __init__(self, *args, balance_coef=0.01, **kwargs):
        super().__init__(*args, **kwargs)
        self.balance_coef = balance_coef

    def learn(self, batch, **kwargs):
        res = super().learn(batch, **kwargs)
        if hasattr(self.actor, "last_balance_loss"):
            res["loss/balance"] = self.actor.last_balance_loss.item()
            
        if hasattr(self.actor, "last_expert_probs"):
            probs = self.actor.last_expert_probs
            for i, p in enumerate(probs):
                res[f"prob/expert_{i}"] = p.item()
                
        return res

    def _update_actor(self, batch):
        # Standard TD3 actor update
        action, _ = self.actor(batch.obs)
        actor_loss = -self.critic1(batch.obs, action).mean()

        # 🔥 Inject MoE loss
        if hasattr(self.actor, "last_balance_loss"):
            actor_loss = actor_loss + self.balance_coef * self.actor.last_balance_loss

        self.actor_optim.zero_grad()
        actor_loss.backward()
        self.actor_optim.step()

        return actor_loss

# nets
actor = MoEActor(state_dim, action_dim).to(device=device)
state_dict = torch.load("Models/final_TD3/TD3_single.pth")



actor_dict = {
    k.replace("actor.", ""): v
    for k, v in state_dict.items()
    if k.startswith("actor.")
}

for expert in actor.experts:
    expert.load_state_dict(actor_dict)
    # Add random noise to break symmetry, or else the gating network 
    # receives zero Q-value gradient because every expert is an identical clone!
    with torch.no_grad():
        for param in expert.parameters():
            param.add_(torch.randn_like(param) * 0.05)


def load_checkpoint(path, policy, actor_optim=None, critic1_optim=None, critic2_optim=None, device="cpu"):
    checkpoint = torch.load(path, map_location=device)

    # Load weights
    policy.load_state_dict(checkpoint["policy"])

    # Load optimizers if provided
    if actor_optim is not None and "actor_optim" in checkpoint:
        actor_optim.load_state_dict(checkpoint["actor_optim"])

    if critic1_optim is not None and "critic1_optim" in checkpoint:
        critic1_optim.load_state_dict(checkpoint["critic1_optim"])

    if critic2_optim is not None and "critic2_optim" in checkpoint:
        critic2_optim.load_state_dict(checkpoint["critic2_optim"])

    epoch = checkpoint.get("epoch", None)

    print(f"[CHECKPOINT] Loaded from {path}")
    return epoch

critic1 = Critic(state_dim, action_dim).to(device)
critic2 = Critic(state_dim, action_dim).to(device)

# optims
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
    tau=0.005,
    gamma=0.99,
    exploration_noise=0.1,
    policy_noise=0.2,
    noise_clip=0.5,
    update_actor_freq=2,
    balance_coef=2.0,
)

'''checkpoint_path = ""
if os.path.exists(checkpoint_path):
    print(f"Found checkpoint! Loading {checkpoint_path}...")
    start_epoch = load_checkpoint(
        path=checkpoint_path,
        policy=policy,
        actor_optim=actor_optim,
        critic1_optim=critic1_optim,
        critic2_optim=critic2_optim,
        device=device
    )
    # Update current epoch if it was returned
    if start_epoch is not None:
        current_epoch["value"] = start_epoch'''

buffer = VectorReplayBuffer(
    total_size=1000000,
    buffer_num=len(train_envs)
)

train_collector = Collector(policy, train_envs, buffer)
test_collector = Collector(policy, test_envs)

# collector
train_collector.collect(n_step=10000, random=True)

# train_loop
try:
    result = offpolicy_trainer(
        policy=policy,
        train_collector=train_collector,
        test_collector=test_collector,
        max_epoch=100,
        step_per_epoch=10000,
        step_per_collect=1000,   
        episode_per_test=10,     
        batch_size=256,
        save_best_fn=save_best_fn,
        train_fn=train_fn,
    )
    print("\n[BASELINE] TD3 (Tianshou) training complete!")
    print(f"Results: {result}")
    
    final_path = os.path.join("Models/Final", "TD3_MoE.pth")
    torch.save(policy.state_dict(), final_path)
    print(f"Model saved: {final_path}")

# checkpoint
except KeyboardInterrupt:
    ts_now = datetime.now().strftime("%Y%m%d_%H%M%S")
    interrupted_path = os.path.join("Models", "interupted/", f"TD3_MoE_{ts_now}.pth")
    save_checkpoint(
        path=interrupted_path,
        policy=policy,
        actor_optim=actor_optim,
        critic1_optim=critic1_optim,
        critic2_optim=critic2_optim,
        epoch=current_epoch
    )
    print(f"\n[BASELINE] Interrupted! Saved: {interrupted_path}")

except Exception as e:
    ts_now = datetime.now().strftime("%Y%m%d_%H%M%S")
    crash_path = os.path.join("Models", "interupted/", f"TD3_MoE{ts_now}.pth")
    torch.save(policy.state_dict(), crash_path)
    print(f"\n[BASELINE] CRASH! Emergency save: {crash_path}")
    raise e

