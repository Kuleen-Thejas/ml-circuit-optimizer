"""
Parameter sweep module — reproduces Figs 4, 5, 7 from the paper.

Fig 4: Time-domain (transient) response of RC filter for several R values
Fig 5: Frequency (AC) response of RC filter for several R values
Fig 7: AC response of pi filter for several Rload values
"""

import numpy as np
import matplotlib.pyplot as plt
import os

from config import RESULTS_DIR, RC_CAPACITANCE
from ltspice_runner import (
    simulate_rc_tran, simulate_rc_ac,
    simulate_pi_ac, simulate_pi_tran,
    get_cutoff_frequency,
)


# ── Figure 4 — RC transient sweep ─────────────────────────────────────────────

def sweep_rc_transient(r_values=None, freq_hz=1e3, save=True):
    """
    Reproduce Fig 4: time-domain response of RC low-pass filter
    as resistance increases (sine wave amplitude decreases).
    """
    if r_values is None:
        r_values = [100, 500, 1000, 5000, 10000]

    fig, ax = plt.subplots(figsize=(10, 5))
    print("Running RC transient sweep (Fig 4)...")

    for i, r in enumerate(r_values):
        print(f"  Simulating R={r} Ohm ...", end=" ", flush=True)
        try:
            rd = simulate_rc_tran(r, RC_CAPACITANCE, freq_hz,
                                  sim_id=f"sweep_tran_{i}")
            t = rd.get_time()
            v = rd.get_voltage("out").real
            ax.plot(t * 1e3, v, label=f"R={r} Ohm")
            print("OK")
        except Exception as e:
            print(f"FAILED ({e})")

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Output Voltage (V)")
    ax.set_title("Fig 4 — RC Low-Pass Filter: Time-Domain Response\n"
                 "(Amplitude decreases as R increases)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save:
        path = os.path.join(RESULTS_DIR, "fig4_rc_transient.png")
        fig.savefig(path, dpi=150)
        print(f"  Saved -> {path}")
    plt.show()
    return fig


# ── Figure 5 — RC frequency (AC) sweep ───────────────────────────────────────

def sweep_rc_ac(r_values=None, save=True):
    """
    Reproduce Fig 5: frequency-domain (Bode magnitude) response of RC filter
    showing cutoff frequency shifting left as R increases.
    """
    if r_values is None:
        r_values = [100, 500, 1000, 5000, 10000]

    fig, ax = plt.subplots(figsize=(10, 5))
    print("Running RC AC sweep (Fig 5)...")

    for i, r in enumerate(r_values):
        print(f"  Simulating R={r} Ohm ...", end=" ", flush=True)
        try:
            rd = simulate_rc_ac(r, RC_CAPACITANCE, sim_id=f"sweep_ac_{i}")
            freq = rd.get_frequency()
            v    = rd.get_voltage("out")
            mag_db = 20 * np.log10(np.abs(v) + 1e-30)
            fc = get_cutoff_frequency(rd, "out")
            ax.semilogx(freq, mag_db, label=f"R={r} Ohm  (fc≈{fc:.0f} Hz)")
            print(f"fc = {fc:.1f} Hz")
        except Exception as e:
            print(f"FAILED ({e})")

    ax.axhline(-3, color="k", linestyle="--", linewidth=0.8, label="-3 dB")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title("Fig 5 — RC Low-Pass Filter: Frequency Characteristics\n"
                 "(Cutoff frequency decreases as R increases)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()

    if save:
        path = os.path.join(RESULTS_DIR, "fig5_rc_ac.png")
        fig.savefig(path, dpi=150)
        print(f"  Saved -> {path}")
    plt.show()
    return fig


# ── Figure 7 — Pi filter AC sweep ────────────────────────────────────────────

def sweep_pi_ac(r_values=None, l_henry=1e-3, c_farad=1e-6, save=True):
    """
    Reproduce Fig 7: AC response of pi filter as Rload varies.
    """
    if r_values is None:
        r_values = [100, 500, 1000, 5000, 10000]

    fig, ax = plt.subplots(figsize=(10, 5))
    print("Running pi filter AC sweep (Fig 7)...")

    for i, r in enumerate(r_values):
        print(f"  Simulating Rload={r} Ohm ...", end=" ", flush=True)
        try:
            rd = simulate_pi_ac(r, l_henry, c_farad, sim_id=f"pi_ac_{i}")
            freq = rd.get_frequency()
            v    = rd.get_voltage("mid")
            mag_db = 20 * np.log10(np.abs(v) + 1e-30)
            ax.semilogx(freq, mag_db, label=f"Rload={r} Ohm")
            print("OK")
        except Exception as e:
            print(f"FAILED ({e})")

    ax.axhline(-3, color="k", linestyle="--", linewidth=0.8, label="-3 dB")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title("Fig 7 — Pi Filter: Output vs Rload Variation")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()

    if save:
        path = os.path.join(RESULTS_DIR, "fig7_pi_ac.png")
        fig.savefig(path, dpi=150)
        print(f"  Saved -> {path}")
    plt.show()
    return fig


# ── Analytical reference (no LTspice required) ────────────────────────────────

def sweep_analytical(r_values=None, c_farad=1e-6, save=True):
    """Analytical Bode plot — useful as a sanity check without LTspice."""
    if r_values is None:
        r_values = [100, 500, 1000, 5000, 10000]

    freq = np.logspace(1, 7, 1000)
    fig, ax = plt.subplots(figsize=(10, 5))

    for r in r_values:
        omega = 2 * np.pi * freq
        H = 1 / (1 + 1j * omega * r * c_farad)
        ax.semilogx(freq, 20 * np.log10(np.abs(H)), label=f"R={r} Ohm")

    ax.axhline(-3, color="k", linestyle="--", linewidth=0.8, label="-3 dB")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title("RC Low-Pass Filter — Analytical Bode Plot (no LTspice)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()

    if save:
        path = os.path.join(RESULTS_DIR, "analytical_bode.png")
        fig.savefig(path, dpi=150)
        print(f"  Saved -> {path}")
    plt.show()
    return fig
