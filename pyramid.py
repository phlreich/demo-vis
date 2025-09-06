#!/usr/bin/env python3

# example usage:
# uv run pyramid.py 1.1 0.25 auto --country DE --year 2025 --estimate-survival

import argparse
import shutil
import sys
import time
from math import ceil
from typing import List, Optional, Tuple

import numpy as np

# Optional deps (country init)
try:
    import requests
except ImportError:
    requests = None
try:
    import pycountry
except ImportError:
    pycountry = None

# ===== Display constants =====
CLEAR_TO_EOL = "\x1b[K"
CURSOR_HOME = "\x1b[H"
HIDE_CURSOR = "\x1b[?25l"
SHOW_CURSOR = "\x1b[?25h"
ALTBUF_ON = "\x1b[?1049h"
ALTBUF_OFF = "\x1b[?1049l"

RESET = "\x1b[0m"
DIM = "\x1b[90m"
BLUE = "\x1b[34m"
CYAN = "\x1b[36m"

AXIS_CHAR = "│"
AXIS_TICK_CHAR = "┼"

MALE_TEXTURES = ["█", "▓", "▒", "░"]
FEMALE_TEXTURES = ["#", "*", "+", "."]

# ===== Demography settings =====
A_MAX = 100              # 100 is open-ended (100+)
REPRO_START = 15
REPRO_END = 49           # inclusive

IDB_BASE = "https://api.census.gov/data/timeseries/idb/1year"  # used for POP (and survival estimation)

# ---------- Console helpers ----------
def supports_color() -> bool:
    return sys.stdout.isatty()

def colorize(s: str, code: str) -> str:
    return f"{code}{s}{RESET}" if supports_color() else s

def get_terminal():
    ts = shutil.get_terminal_size(fallback=(80, 24))
    return ts.columns, ts.lines

# ---------- CSV helpers ----------
def read_csv_two_cols(path: str) -> dict:
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.lower().startswith("age"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            try:
                age = int(parts[0]); val = float(parts[1])
                out[age] = val
            except Exception:
                continue
    return out

# ---------- Country init (POP only) ----------
def iso2_from_country(user_str: str) -> Optional[str]:
    if not user_str:
        return None
    s = user_str.strip()
    if len(s) == 2 and s.isalpha():
        return s.upper()
    if pycountry is not None:
        try:
            return pycountry.countries.lookup(s).alpha_2
        except Exception:
            return None
    aliases = {"uk": "GB", "uae": "AE", "czechia": "CZ", "south korea": "KR", "north korea": "KP", "ivory coast": "CI"}
    return aliases.get(s.lower())

def idb_request(params: dict) -> Optional[list]:
    if requests is None:
        return None
    try:
        r = requests.get(IDB_BASE, params=params, timeout=15)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None

def fetch_pop_year(iso2: str, year: int, sex_code: str) -> Optional[Tuple[np.ndarray, str]]:
    """sex_code: '1' male, '2' female, '0' both."""
    base = {"get": "POP,AGE,SEX,YR,NAME", "for": "genc standard countries and areas:" + iso2, "time": str(year), "SEX": sex_code}
    rows = idb_request(base)
    if not rows or len(rows) <= 1:
        return None
    header = rows[0]
    ia = header.index("AGE"); ip = header.index("POP"); iname = header.index("NAME")
    name = rows[1][iname]
    mp = {}
    for r in rows[1:]:
        a_str = r[ia]
        a = A_MAX if not a_str.isdigit() else int(a_str)
        mp[a] = float(r[ip])
    arr = np.array([mp.get(a, 0.0) for a in range(0, A_MAX)])
    arr = np.append(arr, mp.get(A_MAX, 0.0))  # 100+
    return arr, name

def latest_year_with_data(iso2: str) -> Optional[int]:
    from datetime import datetime
    current_year = datetime.utcnow().year
    for yr in range(current_year, 1949, -1):
        rows = idb_request({
            "get": "POP,AGE,SEX,YR",
            "for": "genc standard countries and areas:" + iso2,
            "time": str(yr),
            "AGE": "0",
            "SEX": "0"
        })
        if rows and len(rows) > 1:
            return yr
    return None

def choose_adjacent_year_pair(iso2: str, around_year: Optional[int]) -> Optional[Tuple[int,int]]:
    """
    Prefer (y, y+1) with y close to around_year; otherwise fall back to latest-1, latest.
    """
    if around_year is not None:
        # Try (around_year, around_year+1), else search nearby downwards
        candidates = []
        for delta in range(0, 8):  # scan a small window
            y0 = around_year - delta
            candidates.append((y0, y0+1))
        for y0, y1 in candidates:
            a = idb_request({"get": "POP", "for": f"genc standard countries and areas:{iso2}", "time": str(y0), "AGE":"0","SEX":"0"})
            b = idb_request({"get": "POP", "for": f"genc standard countries and areas:{iso2}", "time": str(y1), "AGE":"0","SEX":"0"})
            if a and len(a) > 1 and b and len(b) > 1:
                return y0, y1
    # fallback: latest-1, latest
    latest = latest_year_with_data(iso2)
    if latest and latest > 1950:
        prev = latest - 1
        a = idb_request({"get": "POP", "for": f"genc standard countries and areas:{iso2}", "time": str(prev), "AGE":"0","SEX":"0"})
        if a and len(a) > 1:
            return prev, latest
    return None

# ---------- Stylized rates (fallbacks) ----------
def make_default_asfr_shape() -> np.ndarray:
    ages = np.arange(A_MAX + 1, dtype=float)
    mean, sd = 28.0, 5.5
    shape = np.exp(-0.5 * ((ages - mean) / sd) ** 2)
    mask = (ages >= REPRO_START) & (ages <= REPRO_END)
    shape[~mask] = 0.0
    s = shape.sum()
    return shape / s if s > 0 else shape

def load_asfr(tfr: float, asfr_csv: Optional[str]) -> np.ndarray:
    if asfr_csv:
        mp = read_csv_two_cols(asfr_csv)
        asfr = np.array([mp.get(a, 0.0) for a in range(0, A_MAX)])
        asfr = np.append(asfr, mp.get(A_MAX, mp.get(100, 0.0)))
        return asfr
    return tfr * make_default_asfr_shape()

def make_fallback_survival(sex: str) -> np.ndarray:
    """
    Friendlier fallback than the previous version: reasonable open-ended survival (~0.64–0.67).
    """
    ages = np.arange(A_MAX + 1, dtype=float)
    # Gompertz-Makeham-ish hazard; tuned so s[100] ~ 0.64–0.67
    if sex == "male":
        A, B, c = 0.0005, 2.3e-5, 1.105
    else:
        A, B, c = 0.00035, 2.0e-5, 1.105
    mu = A + B * (c ** ages)
    s = np.exp(-mu)
    s[0] = 0.993 if sex == "male" else 0.994
    s[1:5] = np.maximum(s[1:5], 0.9990)
    s[A_MAX] = float(np.exp(-(A + B * (c ** A_MAX))))
    return np.clip(s, 0.0, 0.9995)

def load_survival(csv_path: Optional[str], sex: str) -> np.ndarray:
    if csv_path:
        mp = read_csv_two_cols(csv_path)
        s = np.array([mp.get(a, 0.0) for a in range(0, A_MAX)])
        s = np.append(s, mp.get(A_MAX, mp.get(100, 0.0)))
        return np.clip(s, 0.0, 0.9995)
    return make_fallback_survival(sex)

# ---------- Estimate survival from IDB ----------
def smooth_and_clip(s: np.ndarray) -> np.ndarray:
    """Light smoothing + clipping for stability."""
    s = np.clip(s, 0.0, 0.9995)
    # 3-point triangular smoother
    kernel = np.array([0.25, 0.5, 0.25])
    s2 = s.copy()
    s2[1:-1] = np.convolve(s, kernel, mode="same")[1:-1]
    # Encourage non-increasing with age from 30+ (keeps infant/child bump)
    for a in range(31, A_MAX + 1):
        s2[a] = min(s2[a], s2[a-1])
    return np.clip(s2, 0.0, 0.9995)

def estimate_survival_from_idb(iso2: str, around_year: Optional[int]) -> Optional[Tuple[np.ndarray, np.ndarray, Tuple[int,int], str]]:
    pair = choose_adjacent_year_pair(iso2, around_year)
    if not pair:
        return None
    y0, y1 = pair
    m0 = fetch_pop_year(iso2, y0, "1"); m1 = fetch_pop_year(iso2, y1, "1")
    f0 = fetch_pop_year(iso2, y0, "2"); f1 = fetch_pop_year(iso2, y1, "2")
    if not m0 or not m1 or not f0 or not f1:
        return None
    male_t, cname = m0[0], m0[1]
    male_t1, _ = m1
    female_t, _ = f0
    female_t1, _ = f1
    eps = 1e-9

    # Ages 0..99
    s_m = np.zeros(A_MAX + 1); s_f = np.zeros(A_MAX + 1)
    denom_m = np.maximum(male_t[:A_MAX], eps)     # 0..99
    denom_f = np.maximum(female_t[:A_MAX], eps)
    s_m[:A_MAX] = male_t1[1:A_MAX+1] / denom_m    # 0..99 -> 1..100
    s_f[:A_MAX] = female_t1[1:A_MAX+1] / denom_f

    # Open-ended 100+: solve for s[100] using cohort identity
    # n100+_t1 = s[99]*n99_t + s100plus*n100+_t
    s99m = s_m[99]; s99f = s_f[99]
    n100m_t = max(male_t[A_MAX], 0.0); n100m_t1 = max(male_t1[A_MAX], 0.0)
    n100f_t = max(female_t[A_MAX], 0.0); n100f_t1 = max(female_t1[A_MAX], 0.0)

    s100m = (n100m_t1 - s99m * male_t[99]) / max(n100m_t, eps)
    s100f = (n100f_t1 - s99f * female_t[99]) / max(n100f_t, eps)
    s_m[A_MAX] = s100m; s_f[A_MAX] = s100f

    s_m = smooth_and_clip(s_m)
    s_f = smooth_and_clip(s_f)
    return s_m, s_f, (y0, y1), cname

# ---------- Pyramid helpers ----------
def group_sums(arr: np.ndarray, group_size: int) -> List[float]:
    n = arr.shape[0]
    n_lines = ceil(n / group_size)
    out = []
    for i in range(n_lines):
        a = i * group_size
        b = min((i + 1) * group_size, n)
        out.append(float(arr[a:b].sum()))
    return out

def crosses_5yr(age_low: int, age_high: int) -> bool:
    for a in range(age_low, age_high + 1):
        if a % 5 == 0:
            return True
    return False

def baseline_max_side_from_arrays(male: np.ndarray, female: np.ndarray, group_size: int) -> float:
    m = group_sums(male, group_size)
    f = group_sums(female, group_size)
    return max(max(m) if m else 1.0, max(f) if f else 1.0)

def render_frame(male, female, tfr, year, group_size, cols, rows, max_age, fixed_scale, meta: str):
    header_lines = 1
    n_rows = rows - header_lines
    if n_rows < 1 or cols < 5:
        return ["Resize terminal larger, please."]

    bar_total = max(3, cols // 2)
    bar_side = (bar_total - 1) // 2
    leftover = cols - bar_total
    left_margin = leftover // 2
    right_margin = leftover - left_margin

    male_y2o = group_sums(male[:max_age+1], group_size)
    fem_y2o = group_sums(female[:max_age+1], group_size)
    male_o2y = list(reversed(male_y2o))
    fem_o2y = list(reversed(fem_y2o))

    total_cohorts = ceil((max_age + 1) / group_size)

    if total_cohorts >= n_rows:
        start = total_cohorts - n_rows
        male_o2y = male_o2y[start:]; fem_o2y = fem_o2y[start:]
        top_cohort_offset = start
    else:
        pad = n_rows - total_cohorts
        male_o2y = [0.0] * pad + male_o2y
        fem_o2y = [0.0] * pad + fem_o2y
        top_cohort_offset = 0

    lines = []
    header = f"TFR={tfr:.2f} | Year={year} | Ages/line={group_size} | Leslie (ASFR+Survival est={ 'IDB' if 'IDB' in meta else 'fallback'}) | {meta}"
    if len(header) < cols:
        header = header.center(cols)
    lines.append(header[:cols])

    max_side = fixed_scale or 1.0

    for i in range(n_rows):
        m = male_o2y[i]; f = fem_o2y[i]
        m_len = max(0, min(int(round((m / max_side) * bar_side)), bar_side))
        f_len = max(0, min(int(round((f / max_side) * bar_side)), bar_side))
        tex_i = i % len(MALE_TEXTURES)
        m_char = MALE_TEXTURES[tex_i]; f_char = FEMALE_TEXTURES[tex_i]
        left_pad = " " * (bar_side - m_len)
        right_pad = " " * (bar_side - f_len)

        cohort_idx_from_oldest = top_cohort_offset + i
        age_high = max_age - cohort_idx_from_oldest * group_size
        age_low = max(age_high - (group_size - 1), 0)
        axis_glyph = AXIS_TICK_CHAR if crosses_5yr(age_low, age_high) else AXIS_CHAR
        axis = colorize(axis_glyph, DIM)

        line = (
            (" " * left_margin) +
            left_pad + colorize(m_char * m_len, BLUE) +
            axis +
            colorize(f_char * f_len, CYAN) + right_pad +
            (" " * right_margin)
        )
        if len(line) < cols:
            line += " " * (cols - len(line))
        else:
            line = line[:cols]
        lines.append(line)
    return lines

def draw_lines_diff(new_lines, old_lines, force_full=False):
    if force_full or (not old_lines) or (len(new_lines) != len(old_lines)):
        sys.stdout.write(CURSOR_HOME)
        for ln in new_lines:
            sys.stdout.write(ln + CLEAR_TO_EOL + "\n")
        sys.stdout.flush()
        return new_lines
    for idx, (old, new) in enumerate(zip(old_lines, new_lines)):
        if old != new:
            sys.stdout.write(f"\x1b[{idx+1};1H{new}{CLEAR_TO_EOL}")
    sys.stdout.flush()
    return new_lines

# ---------- Simulation core (implicit Leslie) ----------
def advance_one_year(
    male: np.ndarray,
    female: np.ndarray,
    asfr: np.ndarray,
    s_male: np.ndarray,
    s_female: np.ndarray,
    srb: float
) -> Tuple[np.ndarray, np.ndarray]:
    births_total = float(np.dot(female, asfr))
    p_male = srb / (1.0 + srb)
    male_newborn = births_total * p_male
    female_newborn = births_total * (1.0 - p_male)

    nm = np.zeros_like(male); nf = np.zeros_like(female)
    nm[0] = male_newborn; nf[0] = female_newborn

    nm[1:A_MAX+1] += male[0:A_MAX] * s_male[0:A_MAX]
    nf[1:A_MAX+1] += female[0:A_MAX] * s_female[0:A_MAX]

    nm[A_MAX] += male[A_MAX] * s_male[A_MAX]     # stayers in 100+
    nf[A_MAX] += female[A_MAX] * s_female[A_MAX]
    return nm, nf

# ---------- CLI & main ----------
def parse_gpl_arg(raw: str):
    s = str(raw).strip().lower()
    if s in ("auto", "fit", "auto100", "0-100"):
        return None
    try:
        v = int(s)
        return v if v > 0 else None
    except ValueError:
        return None

def main():
    parser = argparse.ArgumentParser(description="Console age pyramid (Leslie: ASFR + mortality, open-ended 100+).")
    parser.add_argument("tfr", type=float, help="Total Fertility Rate (e.g., 1.7)")
    parser.add_argument("seconds", type=float, help="Seconds per simulated year (e.g., 0.5)")
    parser.add_argument("generations_per_line",
                        help="Positive int, or 'auto' to fit ages 0–100 to screen height.")
    parser.add_argument("--country", "-c", help="Country name or ISO alpha-2 code for initial POP (IDB).")
    parser.add_argument("--year", type=int, help="Data year for initial POP (and survival estimation anchor).")
    parser.add_argument("--asfr-csv", help="CSV: age,asfr (births per woman per year).")
    parser.add_argument("--survival-male-csv", help="CSV: age,s for males.")
    parser.add_argument("--survival-female-csv", help="CSV: age,s for females.")
    parser.add_argument("--estimate-survival", action="store_true",
                        help="Estimate survival from IDB using two adjacent years for the given --country.")
    parser.add_argument("--srb", type=float, default=1.05, help="Sex ratio at birth (boys per girl), default 1.05.")
    args = parser.parse_args()

    tfr = args.tfr
    seconds = args.seconds
    gpl_arg = parse_gpl_arg(args.generations_per_line)

    cols, rows = get_terminal()
    header_lines = 1
    n_rows = max(1, rows - header_lines)

    auto_fit = gpl_arg is None
    if auto_fit:
        max_age = A_MAX
        gpl = max(1, ceil((max_age + 1) / n_rows))
    else:
        gpl = max(1, gpl_arg)
        max_age = min(A_MAX, n_rows * gpl - 1)

    # Initial POP
    meta = ""
    male = np.ones(A_MAX + 1, dtype=float)
    female = np.ones(A_MAX + 1, dtype=float)
    iso2 = None
    if args.country:
        iso2 = iso2_from_country(args.country)
        fetched = None
        if iso2 and requests is not None:
            # Choose latest for init if --year missing
            init_year = args.year if args.year is not None else latest_year_with_data(iso2)
            if init_year is not None:
                m = fetch_pop_year(iso2, init_year, "1")
                f = fetch_pop_year(iso2, init_year, "2")
                if m and f:
                    male, name = m
                    female, _ = f
                    meta = f"Country={name} ({iso2}), Year={init_year}"
        if not meta:
            if not iso2:
                meta = f"Country lookup failed for '{args.country}'"
            elif requests is None:
                meta = "Install 'requests' to enable country init"
            else:
                meta = f"No POP data for '{args.country}', using uniform t0"

    # Rates
    asfr = load_asfr(tfr, args.asfr_csv)
    # Survival priority: CSV overrides > estimation > fallback
    if args.survival_male_csv or args.survival_female_csv:
        s_male = load_survival(args.survival_male_csv, "male")
        s_female = load_survival(args.survival_female_csv, "female")
    elif args.estimate_survival and iso2 and requests is not None:
        est = estimate_survival_from_idb(iso2, args.year)
        if est:
            s_male, s_female, (y0, y1), cname = est
            meta = f"{meta} | IDB survival {y0}->{y1} (IDB)"
        else:
            s_male = make_fallback_survival("male")
            s_female = make_fallback_survival("female")
            meta = f"{meta} | Survival=fallback"
    else:
        s_male = make_fallback_survival("male")
        s_female = make_fallback_survival("female")
        if meta:
            meta = f"{meta} | Survival=fallback"

    fixed_scale = baseline_max_side_from_arrays(male, female, gpl)

    year = 0
    prev_lines = []
    prev_cols, prev_rows = cols, rows

    try:
        sys.stdout.write(ALTBUF_ON + HIDE_CURSOR + CURSOR_HOME)
        sys.stdout.flush()
        while True:
            cols2, rows2 = get_terminal()
            size_changed = (cols2 != prev_cols or rows2 != prev_rows)
            if size_changed:
                cols, rows = cols2, rows2
                n_rows = max(1, rows - header_lines)
                if auto_fit:
                    max_age = A_MAX
                    gpl = max(1, ceil((max_age + 1) / n_rows))
                else:
                    max_age = min(A_MAX, n_rows * gpl - 1)
                fixed_scale = baseline_max_side_from_arrays(male, female, gpl)

            frame_lines = render_frame(male, female, tfr, year, gpl, cols, rows, max_age, fixed_scale, meta)
            prev_lines = draw_lines_diff(frame_lines, prev_lines, force_full=size_changed)

            time.sleep(seconds)
            male, female = advance_one_year(male, female, asfr, s_male, s_female, args.srb)
            year += 1
            prev_cols, prev_rows = cols2, rows2
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write(SHOW_CURSOR + ALTBUF_OFF + RESET + "\n")
        sys.stdout.flush()

if __name__ == "__main__":
    main()
