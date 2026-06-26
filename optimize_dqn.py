"""
DQN-based optimization loop — reproduces Figs 8 and 9 from the paper.

Fig 8: Optimized result — resistance converges toward value giving fc = 1 kHz
Fig 9: Episode-wise reward trajectory showing learning progress
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import math

from config import (
    RESULTS_DIR, RC_CAPACITANCE, RC_TARGET_FREQ, RC_R_INIT,
    DQN_EPISODES, DQN_MAX_STEPS,
)
from ltspice_runner import simulate_rc_ac, get_cutoff_frequency
from fom import fom_filter, reward_from_fom
from dqn_agent import DQNAgent, ACTION_MULTIPLIERS


# ── LTspice-backed simulation function ───────────────────────────────────────

def _ltspice_simulate(r_ohm: float, episode: int, step: int) -> float:
    """Run one LTspice AC simulation and return FoM for the given resistance."""
    rd = simulate_rc_ac(r_ohm, RC_CAPACITANCE,
                        sim_id=f"dqn_ep{episode}_s{step}")
    fc = get_cutoff_frequency(rd, "out")
    return fom_filter(fc, RC_TARGET_FREQ)


# ── Analytical fallback (no LTspice, for quick testing) ──────────────────────

def _analytical_simulate(r_ohm: float, **_) -> float:
    """Compute FoM analytically — same result as LTspice for ideal RC."""
    fc = 1.0 / (2 * math.pi * r_ohm * RC_CAPACITANCE)
    return fom_filter(fc, RC_TARGET_FREQ)


# ── Main training loop ────────────────────────────────────────────────────────

def run_dqn_optimization(use_ltspice: bool = True,
                         episodes: int = DQN_EPISODES,
                         max_steps: int = DQN_MAX_STEPS,
                         save: bool = True):
    """
    Run DQN optimization to find R that gives cutoff frequency ≈ target.

    use_ltspice : True  -> calls LTspice for each evaluation (slow, accurate)
                  False -> uses analytical formula (fast, for testing)
    """

    sim_fn_name = "LTspice" if use_ltspice else "Analytical"
    print(f"\n{'='*60}")
    print(f"  DQN Optimization — RC Low-Pass Filter")
    print(f"  Target frequency : {RC_TARGET_FREQ:.0f} Hz")
    print(f"  Capacitance      : {RC_CAPACITANCE*1e6:.1f} µF")
    print(f"  Starting R       : {RC_R_INIT:.1f} Ohm")
    print(f"  Simulator        : {sim_fn_name}")
    print(f"  Episodes         : {episodes}  |  Steps/ep : {max_steps}")
    print(f"{'='*60}\n")

    # initial FoM at starting R
    if use_ltspice:
        try:
            fom_init = _ltspice_simulate(RC_R_INIT, 0, 0)
        except Exception as e:
            print(f"[WARNING] LTspice failed: {e}\n  Falling back to analytical.")
            use_ltspice = False
            fom_init = _analytical_simulate(RC_R_INIT)
    else:
        fom_init = _analytical_simulate(RC_R_INIT)

    agent = DQNAgent(r_init=RC_R_INIT, fom_init=fom_init)

    episode_rewards  = []   # total reward per episode
    episode_best_r   = []   # best R seen each episode
    episode_best_fom = []   # best FoM seen each episode

    best_r_overall  = RC_R_INIT
    best_fom_overall = fom_init

    for ep in range(1, episodes + 1):
        # reset R to a random start each episode (helps exploration)
        agent.r_current = np.random.uniform(50.0, 5000.0)
        if use_ltspice:
            try:
                agent.fom_prev = _ltspice_simulate(agent.r_current, ep, 0)
            except Exception:
                agent.fom_prev = _analytical_simulate(agent.r_current)
        else:
            agent.fom_prev = _analytical_simulate(agent.r_current)

        ep_reward = 0.0
        ep_best_r   = agent.r_current
        ep_best_fom = agent.fom_prev

        for step in range(max_steps):
            def _sim(r, ep=ep, step=step):
                if use_ltspice:
                    try:
                        return _ltspice_simulate(r, ep, step)
                    except Exception:
                        return _analytical_simulate(r)
                return _analytical_simulate(r)

            action, r_new, fom_new, reward = agent.step(_sim)
            ep_reward += reward

            if fom_new > ep_best_fom:
                ep_best_fom = fom_new
                ep_best_r   = r_new

            if fom_new > best_fom_overall:
                best_fom_overall = fom_new
                best_r_overall   = r_new

        agent.end_episode(ep)
        episode_rewards.append(ep_reward)
        episode_best_r.append(ep_best_r)
        episode_best_fom.append(ep_best_fom)

        fc_best = 1.0 / (2 * math.pi * ep_best_r * RC_CAPACITANCE)
        print(f"  Ep {ep:>4d}/{episodes} | "
              f"eps={agent.epsilon:.3f} | "
              f"reward={ep_reward:+.3f} | "
              f"best_R={ep_best_r:.1f} Ohm | "
              f"fc={fc_best:.1f} Hz | "
              f"FoM={ep_best_fom:.4f}")

    fc_final = 1.0 / (2 * math.pi * best_r_overall * RC_CAPACITANCE)
    print(f"\n{'='*60}")
    print(f"  RESULT: R = {best_r_overall:.1f} Ohm  ->  fc = {fc_final:.1f} Hz")
    print(f"  Target:     {RC_TARGET_FREQ:.0f} Hz")
    print(f"  Error:      {abs(fc_final - RC_TARGET_FREQ):.1f} Hz")
    print(f"{'='*60}\n")

    _plot_results(episode_rewards, episode_best_r, episode_best_fom,
                  best_r_overall, save)

    return best_r_overall, fc_final, episode_rewards


# ── Plotting ──────────────────────────────────────────────────────────────────

def _plot_results(episode_rewards, episode_best_r, episode_best_fom,
                  best_r_overall, save):
    episodes = list(range(1, len(episode_rewards) + 1))

    # Fig 9 — reward over episodes (learning curve)
    fig9, ax9 = plt.subplots(figsize=(10, 4))
    ax9.plot(episodes, episode_rewards, color="steelblue", linewidth=0.8)
    # smoothed
    window = max(1, len(episode_rewards) // 20)
    smoothed = np.convolve(episode_rewards,
                           np.ones(window) / window, mode="valid")
    ax9.plot(range(window, len(episode_rewards) + 1), smoothed,
             color="crimson", linewidth=2, label=f"Smoothed (w={window})")
    ax9.set_xlabel("Episode")
    ax9.set_ylabel("Total Episode Reward")
    ax9.set_title("Fig 9 — DQN Training: Episode-wise Reward\n"
                  "(Improving reward -> algorithm learning better R values)")
    ax9.legend()
    ax9.grid(True, alpha=0.3)
    plt.tight_layout()
    if save:
        p = os.path.join(RESULTS_DIR, "fig9_dqn_rewards.png")
        fig9.savefig(p, dpi=150)
        print(f"  Saved -> {p}")
    plt.show()

    # Fig 8 — optimized R trajectory and best result
    fig8, axes = plt.subplots(1, 2, figsize=(13, 5))

    # left: R trajectory
    ax_r = axes[0]
    ax_r.plot(episodes, episode_best_r, color="darkorange", linewidth=0.8)
    fc_target_r = 1.0 / (2 * math.pi * RC_TARGET_FREQ * 1e-6)   # R for target fc
    ax_r.axhline(fc_target_r, color="green", linestyle="--",
                 label=f"Optimal R~{fc_target_r:.0f} Ohm")
    ax_r.axhline(best_r_overall, color="red", linestyle="-.",
                 label=f"Found R~{best_r_overall:.0f} Ohm")
    ax_r.set_xlabel("Episode")
    ax_r.set_ylabel("Best R in episode (Ω)")
    ax_r.set_title("Resistance Trajectory")
    ax_r.legend(fontsize=8)
    ax_r.grid(True, alpha=0.3)

    # right: frequency response at best R (analytical)
    ax_f = axes[1]
    freq = np.logspace(1, 6, 2000)
    omega = 2 * np.pi * freq
    H_best = 1 / (1 + 1j * omega * best_r_overall * 1e-6)
    H_opt  = 1 / (1 + 1j * omega * fc_target_r * 1e-6)

    ax_f.semilogx(freq, 20 * np.log10(np.abs(H_best)),
                  color="red", label=f"DQN result (R={best_r_overall:.0f} Ohm)")
    ax_f.semilogx(freq, 20 * np.log10(np.abs(H_opt)),
                  color="green", linestyle="--",
                  label=f"Ideal (R={fc_target_r:.0f} Ohm)")
    ax_f.axhline(-3, color="k", linestyle=":", linewidth=0.8, label="-3 dB")
    ax_f.axvline(RC_TARGET_FREQ, color="gray", linestyle=":",
                 linewidth=0.8, label=f"Target {RC_TARGET_FREQ:.0f} Hz")
    ax_f.set_xlabel("Frequency (Hz)")
    ax_f.set_ylabel("Magnitude (dB)")
    ax_f.set_title(f"Fig 8 — Optimized RC Filter\n(target fc = {RC_TARGET_FREQ:.0f} Hz)")
    ax_f.legend(fontsize=8)
    ax_f.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    if save:
        p = os.path.join(RESULTS_DIR, "fig8_dqn_optimized.png")
        fig8.savefig(p, dpi=150)
        print(f"  Saved -> {p}")
    plt.show()
