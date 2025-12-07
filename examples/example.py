"""
examples/example.py

AES509 Final Project — TEC Eclipse Example Script

- Synthetic ZTEC test (dummy data)
- Real TEC data for AREQ, BOGT, CORD, SANT (May 14–17, 2022)
- Plots:
    • Diurnal TEC
    • ΔTEC (%)
    • ZTEC
    • ROTI (all stations)
    • dTEC/dt (all stations)
    • OMNI parameters (stacked)

Run inside project root as:
    %run examples/example.py
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ensure we can import tececlipse package
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tececlipse.tec_tools import (
    read_tec_file,
    read_omni_file,
    compute_delta_tec,
    compute_ztec,
    compute_roti,
    compute_dtec_dt,
    plot_diurnal_all,
    plot_dtec_all,
    plot_ztec_all,
    plot_roti_all,
    plot_dtec_dt_all,
    plot_omni,
    ECLIPSE_START,
    ECLIPSE_MAX,
    ECLIPSE_END,
)

DATA_DIR = PROJECT_ROOT / "data"

# 🔧 FIX: save inside examples/example_output instead of project root
EXAMPLES_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = EXAMPLES_DIR / "example_output"
OUTPUT_DIR.mkdir(exist_ok=True)

STATIONS = ["AREQ", "BOGT", "CORD", "SANT"]


def synthetic_ztec_test():
    """Small synthetic test for ZTEC using dummy data (for rubric)."""
    print("Running synthetic ZTEC test (dummy data)...")
    t = pd.date_range("2022-01-01", periods=60, freq="T")
    tec = 20 + 2.0 * np.sin(2 * np.pi * np.arange(60) / 60.0)
    df = pd.DataFrame({"TEC": tec}, index=t)
    z = compute_ztec(df)
    print("Synthetic ZTEC head:")
    print(z.head(), "\n")


def load_station_all_days(station: str) -> pd.DataFrame:
    """
    Load May14–May17 TEC for one station and merge into a single DataFrame.
    """
    frames = []
    for day in ["May14", "May15", "May16", "May17"]:
        file = DATA_DIR / f"{station}_{day}.csv"
        if not file.exists():
            raise FileNotFoundError(f"Missing TEC file: {file}")
        df = read_tec_file(file)
        frames.append(df)

    merged = pd.concat(frames).sort_index()
    return merged


def main():
    print("=== AES509 Final Project Example ===")

    # -----------------------------------------------------------
    # 0. Synthetic ZTEC test
    # -----------------------------------------------------------
    synthetic_ztec_test()

    # -----------------------------------------------------------
    # 1. Load TEC data for all stations
    # -----------------------------------------------------------
    print("Loading TEC for stations...")
    station_data: dict[str, pd.DataFrame] = {}
    for st in STATIONS:
        df = load_station_all_days(st)
        station_data[st] = df
        print(f"{st}: {len(df)} samples")

    # -----------------------------------------------------------
    # 2. Compute ΔTEC, ZTEC, ROTI, dTEC/dt for each station
    # -----------------------------------------------------------
    delta_dict = {}
    ztec_dict = {}
    roti_dict = {}
    dtecdt_dict = {}

    for st, df in station_data.items():
        delta_dict[st] = compute_delta_tec(df)
        ztec_dict[st] = compute_ztec(df)
        roti_dict[st] = compute_roti(df["TEC"])
        dtecdt_dict[st] = compute_dtec_dt(df["TEC"])

    # -----------------------------------------------------------
    # 3. Plot TEC products (all stations)
    # -----------------------------------------------------------
    print("Plotting TEC products...")

    # Diurnal TEC
    fig, ax = plot_diurnal_all(
        station_data,
        eclipse_start=ECLIPSE_START,
        eclipse_max=ECLIPSE_MAX,
        eclipse_end=ECLIPSE_END,
        save=OUTPUT_DIR / "tec_diurnal_all.png",
    )
    plt.show()

    # ΔTEC
    fig, ax = plot_dtec_all(
        delta_dict,
        eclipse_start=ECLIPSE_START,
        eclipse_max=ECLIPSE_MAX,
        eclipse_end=ECLIPSE_END,
        save=OUTPUT_DIR / "dtec_all.png",
    )
    plt.show()

    # ZTEC
    fig, ax = plot_ztec_all(
        ztec_dict,
        eclipse_start=ECLIPSE_START,
        eclipse_max=ECLIPSE_MAX,
        eclipse_end=ECLIPSE_END,
        save=OUTPUT_DIR / "ztec_all.png",
    )
    plt.show()

    # ROTI
    fig, ax = plot_roti_all(
        roti_dict,
        eclipse_start=ECLIPSE_START,
        eclipse_max=ECLIPSE_MAX,
        eclipse_end=ECLIPSE_END,
        save=OUTPUT_DIR / "roti_all.png",
    )
    plt.show()

    # dTEC/dt
    fig, ax = plot_dtec_dt_all(
        dtecdt_dict,
        eclipse_start=ECLIPSE_START,
        eclipse_max=ECLIPSE_MAX,
        eclipse_end=ECLIPSE_END,
        save=OUTPUT_DIR / "dtecdt_all.png",
    )
    plt.show()

    # -----------------------------------------------------------
    # 4. Load OMNI data and plot
    # -----------------------------------------------------------
    print("Loading OMNI...")
    omni_file = DATA_DIR / "omn_parameter.txt"
    omni = read_omni_file(omni_file)

    # Restrict to TEC date range
    omni_seg = omni.loc["2022-05-14":"2022-05-17"]

    fig, axs = plot_omni(
        omni_seg,
        eclipse_start=ECLIPSE_START,
        eclipse_max=ECLIPSE_MAX,
        eclipse_end=ECLIPSE_END,
        save=OUTPUT_DIR / "omni_all.png",
    )
    plt.show()

    print("=== Example Complete ===")


if __name__ == "__main__":
    main()
