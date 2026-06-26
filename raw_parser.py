"""
LTspice .raw file parser.
Primary: uses the 'ltspice' PyPI package.
Fallback: manual ASCII .raw parser (requires .option ascii in the netlist).
"""
import os
import re
import struct
import numpy as np


class RawData:
    """Holds parsed simulation data in a uniform interface."""

    def __init__(self):
        self.variables = {}   # name -> np.ndarray (complex for AC, real for tran)
        self.flags = []
        self.sim_type = ""    # "AC", "Transient", etc.

    def get_frequency(self):
        for k in self.variables:
            if "frequency" in k.lower() or k.lower() == "freq":
                return np.abs(self.variables[k]).astype(float)
        raise KeyError("No frequency axis found in .raw data")

    def get_time(self):
        for k in self.variables:
            if k.lower() in ("time", "t"):
                return self.variables[k].real.astype(float)
        raise KeyError("No time axis found in .raw data")

    def get_voltage(self, node):
        """Return voltage array for a node name like 'out' or 'V(out)'."""
        candidates = [
            node,
            f"V({node})",
            f"v({node})",
            node.upper(),
            node.lower(),
        ]
        for c in candidates:
            if c in self.variables:
                return self.variables[c]
        raise KeyError(f"Node '{node}' not found. Available: {list(self.variables.keys())}")


def parse_raw(raw_path: str) -> RawData:
    """Parse a LTspice .raw file. Tries ltspice package first, then manual."""
    try:
        return _parse_via_package(raw_path)
    except Exception:
        pass
    try:
        return _parse_ascii_manual(raw_path)
    except Exception:
        pass
    return _parse_binary_manual(raw_path)


# ── ltspice-package backend ──────────────────────────────────────────────────

def _parse_via_package(raw_path: str) -> RawData:
    import ltspice
    l = ltspice.Ltspice(raw_path)
    l.parse()

    rd = RawData()
    # detect sim type
    try:
        rd.variables["frequency"] = l.get_frequency()
        rd.sim_type = "AC"
    except Exception:
        try:
            rd.variables["time"] = l.get_time()
            rd.sim_type = "Transient"
        except Exception:
            pass

    for name in l.variables:
        try:
            rd.variables[name] = l.get_data(name)
        except Exception:
            pass
    return rd


# ── ASCII manual backend ─────────────────────────────────────────────────────

def _parse_ascii_manual(raw_path: str) -> RawData:
    with open(raw_path, "r", encoding="utf-8", errors="ignore") as f:
        raw_text = f.read()

    if "Values:" not in raw_text:
        raise ValueError("Not an ASCII .raw file")

    rd = RawData()
    header, data_section = raw_text.split("Values:", 1)

    # parse header metadata
    for line in header.splitlines():
        if line.startswith("Plotname:"):
            rd.sim_type = line.split(":", 1)[1].strip()
        if line.startswith("Flags:"):
            rd.flags = line.split(":", 1)[1].strip().split()

    is_complex = "complex" in rd.flags

    # parse variable names
    var_names = []
    in_vars = False
    for line in header.splitlines():
        if line.strip().startswith("Variables:"):
            in_vars = True
            continue
        if in_vars and line.strip() and line[0].isspace():
            parts = line.split()
            if len(parts) >= 2:
                var_names.append(parts[1])
        elif in_vars and line.strip() and not line[0].isspace():
            in_vars = False

    # parse data values
    n_vars = len(var_names)
    columns = [[] for _ in range(n_vars)]

    current_point = []
    for line in data_section.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        # Each point starts with an index number
        parts = line.split()
        for token in parts:
            # tokens may be "1.23e+04,5.67e-02" (real,imag) or just "1.23e+04"
            if "," in token:
                r_str, i_str = token.split(",", 1)
                val = complex(float(r_str), float(i_str))
            else:
                try:
                    val = float(token)
                except ValueError:
                    continue
            current_point.append(val)
            if len(current_point) == n_vars:
                for i, v in enumerate(current_point):
                    columns[i].append(v)
                current_point = []

    for i, name in enumerate(var_names):
        arr = np.array(columns[i])
        rd.variables[name] = arr

    return rd


# ── Binary manual backend ─────────────────────────────────────────────────────

def _parse_binary_manual(raw_path: str) -> RawData:
    """Minimal binary .raw parser for AC (complex double) and Tran (float64) data.
    LTspice XVII/24 writes the header in UTF-16-LE followed by binary data."""
    with open(raw_path, "rb") as f:
        raw_bytes = f.read()

    # LTspice 17/24 uses UTF-16-LE for the header.
    # The binary section marker is also UTF-16-LE encoded.
    split_token_u16 = "Binary:\n".encode("utf-16-le")
    split_token_u16_cr = "Binary:\r\n".encode("utf-16-le")
    split_token_ascii = b"Binary:\n"
    split_token_ascii_cr = b"Binary:\r\n"

    binary_offset = None
    header_encoding = "utf-16-le"

    for tok in (split_token_u16, split_token_u16_cr):
        idx = raw_bytes.find(tok)
        if idx != -1:
            binary_offset = idx + len(tok)
            header_encoding = "utf-16-le"
            header_bytes = raw_bytes[:idx]
            break

    if binary_offset is None:
        for tok in (split_token_ascii, split_token_ascii_cr):
            idx = raw_bytes.find(tok)
            if idx != -1:
                binary_offset = idx + len(tok)
                header_encoding = "latin-1"
                header_bytes = raw_bytes[:idx]
                break

    if binary_offset is None:
        raise ValueError("Cannot locate binary section in .raw file")

    binary_data = raw_bytes[binary_offset:]
    header = header_bytes.decode(header_encoding, errors="ignore")

    rd = RawData()
    n_points = 0
    n_vars = 0

    for line in header.splitlines():
        if line.startswith("Plotname:"):
            rd.sim_type = line.split(":", 1)[1].strip()
        elif line.startswith("Flags:"):
            rd.flags = line.split(":", 1)[1].strip().split()
        elif line.startswith("No. Points:"):
            n_points = int(line.split(":", 1)[1].strip())
        elif line.startswith("No. Variables:"):
            n_vars = int(line.split(":", 1)[1].strip())

    var_names = []
    in_vars = False
    for line in header.splitlines():
        if line.strip().startswith("Variables:"):
            in_vars = True
            continue
        if in_vars and line.strip() and line[0] in (" ", "\t"):
            parts = line.split()
            if len(parts) >= 2:
                var_names.append(parts[1])
        elif in_vars and line.strip() and line[0] not in (" ", "\t"):
            in_vars = False

    is_complex = "complex" in rd.flags

    if is_complex:
        # AC: each sample is n_vars complex doubles (16 bytes each)
        fmt = f"{n_vars * 2}d"   # real + imag interleaved
        sample_size = n_vars * 16
        columns = [[] for _ in range(n_vars)]
        for i in range(n_points):
            chunk = binary_data[i * sample_size: (i + 1) * sample_size]
            floats = struct.unpack(fmt, chunk)
            for j in range(n_vars):
                columns[j].append(complex(floats[2 * j], floats[2 * j + 1]))
    else:
        # Transient: first var is double (8 bytes), rest are float (4 bytes)
        sample_size = 8 + (n_vars - 1) * 4
        columns = [[] for _ in range(n_vars)]
        for i in range(n_points):
            offset = i * sample_size
            t_val = struct.unpack("d", binary_data[offset: offset + 8])[0]
            columns[0].append(t_val)
            for j in range(1, n_vars):
                start = offset + 8 + (j - 1) * 4
                val = struct.unpack("f", binary_data[start: start + 4])[0]
                columns[j].append(val)

    for i, name in enumerate(var_names):
        rd.variables[name] = np.array(columns[i])

    return rd
