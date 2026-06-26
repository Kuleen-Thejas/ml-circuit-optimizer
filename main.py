"""
Main entry point for the ML-based analog circuit design automation program.

Usage:
  python main.py --mode sweep_rc_tran     # Fig 4: RC time-domain sweep
  python main.py --mode sweep_rc_ac       # Fig 5: RC frequency sweep
  python main.py --mode sweep_pi          # Fig 7: Pi filter sweep
  python main.py --mode dqn_ltspice       # Figs 8/9: DQN with LTspice
  python main.py --mode dqn_analytical    # Figs 8/9: DQN (no LTspice needed)
  python main.py --mode analytical_bode   # Sanity-check Bode plot (no LTspice)
  python main.py --mode all_analytical    # All plots without LTspice
"""

import argparse
import sys
import os

from config import LTSPICE_EXE, RESULTS_DIR


def check_ltspice():
    if LTSPICE_EXE is None:
        print("\n[WARNING] LTspice executable not found automatically.")
        print("  Please install LTspice XVII or LTspice 24 from:")
        print("  https://www.analog.com/en/resources/design-tools/ltspice-simulator.html")
        print("  Then set LTSPICE_EXE in config.py manually.\n")
        return False
    print(f"[OK] LTspice found: {LTSPICE_EXE}")
    return True


def run_sweep_rc_tran():
    from sweep import sweep_rc_transient
    sweep_rc_transient()


def run_sweep_rc_ac():
    from sweep import sweep_rc_ac
    sweep_rc_ac()


def run_sweep_pi():
    from sweep import sweep_pi_ac
    sweep_pi_ac()


def run_analytical_bode():
    from sweep import sweep_analytical
    sweep_analytical()


def run_dqn(use_ltspice: bool):
    from optimize_dqn import run_dqn_optimization
    r_opt, fc_opt, rewards = run_dqn_optimization(use_ltspice=use_ltspice)
    print(f"\nDone. Optimal R = {r_opt:.2f} Ω  →  fc = {fc_opt:.2f} Hz")
    print(f"Results saved in: {RESULTS_DIR}")


def run_all_analytical():
    from sweep import sweep_analytical, sweep_pi_ac
    import numpy as np
    import matplotlib.pyplot as plt
    import math
    from config import RC_CAPACITANCE, RC_TARGET_FREQ
    from fom import fom_filter
    from dqn_agent import DQNAgent, ACTION_MULTIPLIERS
    from optimize_dqn import run_dqn_optimization

    print("\n=== Running all demos in analytical mode (no LTspice required) ===\n")
    sweep_analytical()
    run_dqn(use_ltspice=False)


MODES = {
    "sweep_rc_tran"  : run_sweep_rc_tran,
    "sweep_rc_ac"    : run_sweep_rc_ac,
    "sweep_pi"       : run_sweep_pi,
    "dqn_ltspice"    : lambda: run_dqn(True),
    "dqn_analytical" : lambda: run_dqn(False),
    "analytical_bode": run_analytical_bode,
    "all_analytical" : run_all_analytical,
}


def main():
    parser = argparse.ArgumentParser(
        description="ML-based Analog Circuit Design Automation (IC-NIDC 2023 recreation)"
    )
    parser.add_argument(
        "--mode", choices=list(MODES.keys()), default="all_analytical",
        help="Which demo to run (default: all_analytical)"
    )
    args = parser.parse_args()

    print("\n" + "="*60)
    print("  ML-Based Design Automation for Analog/RF Circuits")
    print("  Recreation of: Lee & Song, IC-NIDC 2023")
    print("="*60)

    # Modes that need LTspice
    ltspice_modes = {"sweep_rc_tran", "sweep_rc_ac", "sweep_pi", "dqn_ltspice"}
    if args.mode in ltspice_modes:
        if not check_ltspice():
            print(f"\n[ERROR] Mode '{args.mode}' requires LTspice.")
            print("  Use --mode dqn_analytical or --mode analytical_bode instead.\n")
            sys.exit(1)
    else:
        if LTSPICE_EXE:
            print(f"[INFO] LTspice found at: {LTSPICE_EXE}")
        else:
            print("[INFO] LTspice not found — running in analytical mode.")

    print(f"\nMode: {args.mode}\n")
    MODES[args.mode]()


if __name__ == "__main__":
    main()
