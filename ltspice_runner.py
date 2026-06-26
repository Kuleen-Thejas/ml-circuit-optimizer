"""
LTspice interface: generate SPICE netlists, run simulations, return parsed data.

Two modes — chosen automatically:
  1. Hand-drawn .asc  : if you drew the circuit in LTspice and saved it to
                        circuits/rc_lowpass.asc (or pi_filter.asc), Python
                        edits the .param line inside it and runs that file.
  2. Auto-generated   : if no .asc exists, Python writes a .sp netlist from
     .sp netlist         a template and runs that instead.

To use your own schematic, draw it in LTspice with:
  - R1 value set to  {Rval}
  - A SPICE directive: .param Rval=159
  - A SPICE directive: .ac dec 200 1 10Meg  (or .tran for time-domain)
  Then save as circuits/rc_lowpass.asc  (or circuits/pi_filter.asc)
"""
import os
import re
import subprocess
import time

from config import LTSPICE_EXE, CIRCUITS_DIR
from raw_parser import parse_raw, RawData


# ── Netlist templates ─────────────────────────────────────────────────────────

def _rc_ac_netlist(r_ohm: float, c_farad: float = 1e-6) -> str:
    return f"""\
* RC Low-Pass Filter — AC Analysis
* Paper: ML-Based Design Automation for Analog/RF Circuits (IC-NIDC 2023)
V1 in 0 AC 1
R1 in out {r_ohm}
C1 out 0 {c_farad}
.ac dec 200 1 10Meg
.backanno
.end
"""

def _rc_tran_netlist(r_ohm: float, c_farad: float = 1e-6,
                     freq_hz: float = 1e3, tstop: float = 10e-3) -> str:
    return f"""\
* RC Low-Pass Filter — Transient Analysis
V1 in 0 SINE(0 1 {freq_hz})
R1 in out {r_ohm}
C1 out 0 {c_farad}
.tran {tstop / 200} {tstop}
.backanno
.end
"""

def _pi_filter_netlist(r_load: float, l_henry: float = 1e-3,
                       c_farad: float = 1e-6) -> str:
    return f"""\
* Pi Filter - AC Analysis
* Topology: shunt C1 | series L1 | shunt C2 | shunt Rload
V1 in 0 AC 1
C1 in 0 {c_farad}
L1 in mid {l_henry}
C2 mid 0 {c_farad}
Rload mid 0 {r_load}
.ac dec 200 1 10Meg
.backanno
.end
"""

def _pi_filter_tran_netlist(r_load: float, l_henry: float = 1e-3,
                             c_farad: float = 1e-6, freq_hz: float = 1e3) -> str:
    return f"""\
* Pi Filter - Transient Analysis
V1 in 0 SINE(0 1 {freq_hz})
C1 in 0 {c_farad}
L1 in mid {l_henry}
C2 mid 0 {c_farad}
Rload mid 0 {r_load}
.tran {1/freq_hz/200} {10/freq_hz}
.backanno
.end
"""


# ── .asc schematic modifier ───────────────────────────────────────────────────

def _set_asc_param(asc_path: str, param: str, value: float):
    """
    Find the line  .param Rval=<anything>  inside the .asc file
    and replace the number with the new value.
    This is how Python controls your hand-drawn LTspice schematic.
    """
    with open(asc_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    # matches e.g.  ".param Rval=159"  or  ".param Rval = 159"
    pattern     = rf'(\.param\s+{re.escape(param)}\s*=\s*)[^\s\n]+'
    replacement = rf'\g<1>{value}'
    new_content = re.sub(pattern, replacement, content, flags=re.IGNORECASE)

    if new_content == content:
        raise ValueError(
            f"Could not find '.param {param}=...' in {asc_path}.\n"
            f"Make sure your schematic has a SPICE directive: .param {param}=159"
        )

    with open(asc_path, "w", encoding="utf-8") as f:
        f.write(new_content)


def _run_asc(asc_path: str, timeout: int = 60) -> str:
    """Run LTspice on a .asc schematic file. Returns path to .raw output."""
    result = subprocess.run(
        [LTSPICE_EXE, "-b", asc_path],
        capture_output=True,
        timeout=timeout,
    )
    time.sleep(0.4)
    raw_path = asc_path.replace(".asc", ".raw")
    if not os.path.exists(raw_path):
        stderr = result.stderr.decode("utf-8", errors="ignore")
        raise FileNotFoundError(
            f"LTspice did not produce '{raw_path}'.\n"
            f"stderr: {stderr}"
        )
    return raw_path


# ── Run helpers ───────────────────────────────────────────────────────────────

def _write_and_run(netlist: str, filename: str, timeout: int = 60) -> str:
    """Write netlist to CIRCUITS_DIR, run LTspice, return path to .raw file."""
    if LTSPICE_EXE is None:
        raise RuntimeError(
            "LTspice not found. Install LTspice XVII/24 and check config.py."
        )
    sp_path = os.path.join(CIRCUITS_DIR, filename)
    with open(sp_path, "w") as f:
        f.write(netlist)

    result = subprocess.run(
        [LTSPICE_EXE, "-b", sp_path],
        capture_output=True,
        timeout=timeout,
    )
    time.sleep(0.4)  # give LTspice time to flush the .raw file

    raw_path = sp_path.replace(".sp", ".raw")
    if not os.path.exists(raw_path):
        stderr = result.stderr.decode("utf-8", errors="ignore")
        raise FileNotFoundError(
            f"LTspice did not produce '{raw_path}'.\n"
            f"LTspice stderr: {stderr}\n"
            f"Return code: {result.returncode}"
        )
    return raw_path


# ── Public API ────────────────────────────────────────────────────────────────
#
# Each function checks for a hand-drawn .asc first.
# If found  → edits .param Rval=... inside it and runs the .asc
# If not    → generates a .sp netlist from the template and runs that
# The rest of the codebase (DQN, sweep, FoM) never needs to know which mode.

def _try_asc_else_sp(asc_path, param, value, sp_netlist, sp_filename):
    """
    Try the hand-drawn .asc path first; fall back to auto-generated .sp
    if the .asc doesn't exist or is missing the expected .param line.
    """
    if os.path.exists(asc_path):
        try:
            _set_asc_param(asc_path, param, value)
            raw_path = _run_asc(asc_path)
            print(f"    [used hand-drawn: {os.path.basename(asc_path)}]", flush=True)
            return raw_path
        except (ValueError, FileNotFoundError) as e:
            print(f"    [.asc failed ({e}), falling back to .sp]", flush=True)

    return _write_and_run(sp_netlist, sp_filename)


def simulate_rc_ac(r_ohm: float, c_farad: float = 1e-6,
                   sim_id: str = "rc_ac") -> RawData:
    """Run AC simulation of RC low-pass filter. Returns RawData."""
    raw_path = _try_asc_else_sp(
        asc_path   = os.path.join(CIRCUITS_DIR, "rc_lowpass.asc"),
        param      = "Rval",
        value      = r_ohm,
        sp_netlist = _rc_ac_netlist(r_ohm, c_farad),
        sp_filename= f"{sim_id}.sp",
    )
    return parse_raw(raw_path)


def simulate_rc_tran(r_ohm: float, c_farad: float = 1e-6,
                     freq_hz: float = 1e3, sim_id: str = "rc_tran") -> RawData:
    """Run transient simulation of RC low-pass filter. Returns RawData."""
    raw_path = _try_asc_else_sp(
        asc_path   = os.path.join(CIRCUITS_DIR, "rc_lowpass_tran.asc"),
        param      = "Rval",
        value      = r_ohm,
        sp_netlist = _rc_tran_netlist(r_ohm, c_farad, freq_hz),
        sp_filename= f"{sim_id}.sp",
    )
    return parse_raw(raw_path)


def simulate_pi_ac(r_load: float, l_henry: float = 1e-3,
                   c_farad: float = 1e-6, sim_id: str = "pi_ac") -> RawData:
    """Run AC simulation of pi filter. Returns RawData."""
    raw_path = _try_asc_else_sp(
        asc_path   = os.path.join(CIRCUITS_DIR, "pi_filter.asc"),
        param      = "Rval",
        value      = r_load,
        sp_netlist = _pi_filter_netlist(r_load, l_henry, c_farad),
        sp_filename= f"{sim_id}.sp",
    )
    return parse_raw(raw_path)


def simulate_pi_tran(r_load: float, l_henry: float = 1e-3,
                     c_farad: float = 1e-6, freq_hz: float = 1e3,
                     sim_id: str = "pi_tran") -> RawData:
    """Run transient simulation of pi filter. Returns RawData."""
    raw_path = _try_asc_else_sp(
        asc_path   = os.path.join(CIRCUITS_DIR, "pi_filter_tran.asc"),
        param      = "Rval",
        value      = r_load,
        sp_netlist = _pi_filter_tran_netlist(r_load, l_henry, c_farad, freq_hz),
        sp_filename= f"{sim_id}.sp",
    )
    return parse_raw(raw_path)


def get_cutoff_frequency(rd: RawData, output_node: str = "out") -> float:
    """
    Extract -3 dB cutoff frequency from AC RawData.
    Returns frequency (Hz) where |H(f)| first drops to 1/√2 of its DC value.
    """
    import numpy as np

    freq = rd.get_frequency()
    v_out = rd.get_voltage(output_node)
    magnitude = np.abs(v_out)

    # DC/low-frequency value is the first sample
    v_dc = magnitude[0]
    threshold = v_dc / (2 ** 0.5)   # −3 dB

    # find first crossing below threshold
    below = np.where(magnitude <= threshold)[0]
    if len(below) == 0:
        return float(freq[-1])  # never crossed — return highest freq

    idx = below[0]
    if idx == 0:
        return float(freq[0])

    # linear interpolation between samples
    f1, f2 = float(freq[idx - 1]), float(freq[idx])
    m1, m2 = float(magnitude[idx - 1]), float(magnitude[idx])
    if m2 == m1:
        return f1
    t = (threshold - m1) / (m2 - m1)
    return f1 + t * (f2 - f1)
