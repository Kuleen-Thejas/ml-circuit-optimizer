"""
Configuration: paths and shared settings.
Edit LTSPICE_EXE if auto-detection fails.
"""
import os

# --- LTspice executable ---
def _find_ltspice():
    candidates = [
        r"C:\Program Files\ADI\LTspice\LTspice.exe",
        r"C:\Program Files (x86)\ADI\LTspice\LTspice.exe",
        os.path.expanduser(r"~\AppData\Local\Programs\ADI\LTspice\LTspice.exe"),
        r"C:\Program Files\LTC\LTspiceXVII\XVIIx64.exe",
        r"C:\Program Files (x86)\LTC\LTspiceXVII\XVIIx64.exe",
        r"C:\Program Files\ADI\LTspice XVII\XVIIx64.exe",
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None

LTSPICE_EXE = _find_ltspice()

# --- Directories ---
ROOT_DIR     = os.path.dirname(os.path.abspath(__file__))
CIRCUITS_DIR = os.path.join(ROOT_DIR, "circuits")
RESULTS_DIR  = os.path.join(ROOT_DIR, "results")

os.makedirs(CIRCUITS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR,  exist_ok=True)

# --- DQN hyper-parameters ---
DQN_EPISODES   = 200
DQN_MAX_STEPS  = 50
DQN_LR         = 1e-3
DQN_GAMMA      = 0.99
DQN_EPS_START  = 1.0
DQN_EPS_END    = 0.05
DQN_EPS_DECAY  = 0.97        # multiplied each episode
DQN_BATCH      = 64
DQN_BUF_SIZE   = 10_000
DQN_TARGET_UPD = 10          # update target network every N episodes

# --- Circuit defaults ---
RC_CAPACITANCE  = 1e-6       # 1 µF
RC_TARGET_FREQ  = 1_000.0    # 1 kHz
RC_R_INIT       = 500.0      # starting resistance (Ω)
RC_R_MIN        = 10.0
RC_R_MAX        = 10_000.0
