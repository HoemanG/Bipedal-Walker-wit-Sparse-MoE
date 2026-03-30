import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim)
        )
        self.last_balance_loss = None

    def forward(self, obs, state=None, info={}):
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.net[0].weight.device)
        action = torch.tanh(self.net(obs))
        return action, state
        
class MoEActor(nn.Module):
    def __init__(self, state_dim, action_dim, n_experts=4, top_k=2, noise_std=0.5):
        super().__init__()

        self.n_experts = n_experts
        self.top_k = top_k
        self.noise_std = noise_std
        self.action_dim = action_dim

        self.experts = nn.ModuleList([
            MLP(state_dim, action_dim) for _ in range(n_experts)
        ])

        self.gating = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, n_experts)
        )

    def forward(self, obs, state=None, info={}):
        device = self.gating[0].weight.device

        if not isinstance(obs, torch.Tensor):
            obs = torch.tensor(obs, dtype=torch.float32, device=device)
        else:
            obs = obs.to(device)

        logits = self.gating(obs)

        if self.training:
            noise = torch.randn_like(logits) * self.noise_std
            logits = logits + noise
            
        probs = torch.softmax(logits, dim=-1)

        topk_vals, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        topk_vals = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-8)

        batch_size = obs.size(0)
        action = torch.zeros(batch_size, self.action_dim, device=device)

        # Vectorized sparse scatter routing over experts
        for i, expert in enumerate(self.experts):
            # Find batch elements that scheduled this expert
            mask = (topk_idx == i) # [batch_size, top_k]
            b_idx, k_idx = torch.where(mask)
            
            if len(b_idx) > 0:
                # Query the expert specifically for the relevant inputs
                expert_inputs = obs[b_idx]
                expert_actions, _ = expert(expert_inputs)
                
                # Fetch corresponding gating weights and accumulate
                expert_weights = topk_vals[b_idx, k_idx].unsqueeze(-1)
                action[b_idx] += expert_weights * expert_actions

        mean_probs = probs.mean(dim=0)
        
        # Standard MoE Coefficient of Variation balance loss + logit regularization
        cv_loss = self.n_experts * (mean_probs ** 2).sum() - 1.0
        logit_reg = (logits ** 2).mean() * 0.01

        entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean()
        self.last_balance_loss = cv_loss - 0.01 * entropy + logit_reg
        self.last_expert_probs = mean_probs.detach()

        return action, state
        

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, s, a):
        s = torch.as_tensor(s, dtype=torch.float32, device=self.net[0].weight.device)
        a = torch.as_tensor(a, dtype=torch.float32, device=self.net[0].weight.device)

        return self.net(torch.cat([s, a], dim=1))