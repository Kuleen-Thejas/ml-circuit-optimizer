"""
Deep Q-Network (DQN) agent for analog circuit parameter optimization.

State:  [R_normalized, FoM_normalized]  (2-D continuous)
Actions: 5 discrete resistance multipliers:
         0 → ×0.5   (large decrease)
         1 → ×0.85  (small decrease)
         2 → ×1.0   (keep)
         3 → ×1.15  (small increase)
         4 → ×2.0   (large increase)

Reward: FoM(current) - FoM(previous)   [Eq. 2 from paper]
"""

import random
import math
import numpy as np
from collections import deque

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from config import (
    DQN_LR, DQN_GAMMA, DQN_EPS_START, DQN_EPS_END, DQN_EPS_DECAY,
    DQN_BATCH, DQN_BUF_SIZE, DQN_TARGET_UPD, RC_R_MIN, RC_R_MAX,
)


# ── Action space ──────────────────────────────────────────────────────────────

ACTION_MULTIPLIERS = [0.5, 0.85, 1.0, 1.15, 2.0]
N_ACTIONS = len(ACTION_MULTIPLIERS)


def apply_action(r_current: float, action: int) -> float:
    r_new = r_current * ACTION_MULTIPLIERS[action]
    return float(np.clip(r_new, RC_R_MIN, RC_R_MAX))


# ── Neural network ────────────────────────────────────────────────────────────

if TORCH_AVAILABLE:
    class QNetwork(nn.Module):
        def __init__(self, state_dim: int = 2, n_actions: int = N_ACTIONS):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Linear(64, n_actions),
            )

        def forward(self, x):
            return self.net(x)


# ── Replay buffer ─────────────────────────────────────────────────────────────

class ReplayBuffer:
    def __init__(self, capacity: int = DQN_BUF_SIZE):
        self.buf = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buf.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        return random.sample(self.buf, batch_size)

    def __len__(self):
        return len(self.buf)


# ── DQN Agent ─────────────────────────────────────────────────────────────────

class DQNAgent:
    """
    DQN agent as described in the paper.
    Works with or without PyTorch (numpy fallback uses random policy for demo).
    """

    def __init__(self, r_init: float, fom_init: float = 0.0):
        self.r_current  = r_init
        self.fom_prev   = fom_init
        self.epsilon    = DQN_EPS_START
        self.step_count = 0
        self.episode_count = 0

        if TORCH_AVAILABLE:
            self.device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.policy   = QNetwork().to(self.device)
            self.target   = QNetwork().to(self.device)
            self.target.load_state_dict(self.policy.state_dict())
            self.target.eval()
            self.optimizer = optim.Adam(self.policy.parameters(), lr=DQN_LR)
            self.loss_fn   = nn.MSELoss()
        else:
            self.policy = None
            print("[DQN] PyTorch not found — using random-action fallback.")

        self.buffer = ReplayBuffer()

    # ── state encoding ────────────────────────────────────────────────────────

    def _encode_state(self, r: float, fom: float) -> np.ndarray:
        r_norm   = (math.log10(max(r, 1e-3)) - math.log10(RC_R_MIN)) / \
                   (math.log10(RC_R_MAX) - math.log10(RC_R_MIN))
        fom_norm = math.tanh(fom / 1000.0)   # soft-clamp FoM to (-1, 1)
        return np.array([r_norm, fom_norm], dtype=np.float32)

    # ── action selection ──────────────────────────────────────────────────────

    def select_action(self, state_vec: np.ndarray) -> int:
        if random.random() < self.epsilon or not TORCH_AVAILABLE:
            return random.randint(0, N_ACTIONS - 1)

        with torch.no_grad():
            s = torch.FloatTensor(state_vec).unsqueeze(0).to(self.device)
            q = self.policy(s)
            return int(q.argmax(dim=1).item())

    # ── learning step ─────────────────────────────────────────────────────────

    def update(self):
        if not TORCH_AVAILABLE or len(self.buffer) < DQN_BATCH:
            return None

        batch = self.buffer.sample(DQN_BATCH)
        states, actions, rewards, next_states, dones = zip(*batch)

        states      = torch.FloatTensor(np.array(states)).to(self.device)
        actions     = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards     = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones       = torch.FloatTensor(dones).to(self.device)

        # current Q values
        q_vals = self.policy(states).gather(1, actions).squeeze(1)

        # target Q values (Bellman)
        with torch.no_grad():
            max_next_q = self.target(next_states).max(dim=1)[0]
            q_targets  = rewards + DQN_GAMMA * max_next_q * (1 - dones)

        loss = self.loss_fn(q_vals, q_targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    # ── one environment step ──────────────────────────────────────────────────

    def step(self, simulate_fn):
        """
        Execute one DQN step.
        simulate_fn(r) -> fom   (calls LTspice, returns FoM for that resistance)
        Returns (action, r_new, fom_new, reward)
        """
        state = self._encode_state(self.r_current, self.fom_prev)
        action = self.select_action(state)
        r_new  = apply_action(self.r_current, action)

        fom_new = simulate_fn(r_new)
        reward  = fom_new - self.fom_prev

        next_state = self._encode_state(r_new, fom_new)
        self.buffer.push(state, action, reward, next_state, 0)

        self.r_current = r_new
        self.fom_prev  = fom_new
        self.step_count += 1

        self.update()
        return action, r_new, fom_new, reward

    def end_episode(self, episode: int):
        """Call at the end of each episode to decay epsilon and update target."""
        self.episode_count += 1
        self.epsilon = max(DQN_EPS_END, self.epsilon * DQN_EPS_DECAY)
        if TORCH_AVAILABLE and episode % DQN_TARGET_UPD == 0:
            self.target.load_state_dict(self.policy.state_dict())

    def save(self, path: str):
        if TORCH_AVAILABLE:
            torch.save(self.policy.state_dict(), path)
            print(f"[DQN] Model saved to {path}")

    def load(self, path: str):
        if TORCH_AVAILABLE:
            self.policy.load_state_dict(torch.load(path, map_location=self.device))
            self.target.load_state_dict(self.policy.state_dict())
            print(f"[DQN] Model loaded from {path}")
