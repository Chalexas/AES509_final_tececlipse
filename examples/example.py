"""
AES 509 Final Project Example
Demonstrates the usage of the tececlipse.tec_tools module.

Run from the project root as:

    python -m examples.example

or from inside the examples folder as:

    python example.py
"""

from pathlib import Path
import pandas as pd
import numpy as np

from tececlipse.tec_tools import (
    read_tec_file,
    read_omni_file,
    compute_delta_eclipse,
    compute_ztec,
    compute_rot,
    compute_roti,
    plot_dtec_all,
    plot_ztec_all,
    plot_full_correlation_heatmap,
    plot_crosscorr_all,
)


def main():
    print("=== Running TEC Eclipse Example ===")

    # ------------------------------------------------------------------
    # Set up paths (robust, works on Windows and Linux)
    # ------------------------------------------------------------------
    here = Path(__file__).resolve().parent              # .../examples
    project_root = here.parent                          # .../AES509_final_tececlipse
    data_dir = project_root / "data"
    out_dir = here / "example_output"

    # Create output directory if it doesn't exist
    out_dir.mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # Load TEC files
    # ------------------------------------------------------------------
    eclipse_path = data_dir / "areqecli.txt"
    quiet_path   = data_dir / "areqquit.txt"

    if not eclipse_path.exists():
        raise FileNotFoundError(f"Missing TEC file: {eclipse_path}")
    if not quiet_path.exists():
        raise FileNotFoundError(f"Missing TEC file: {quiet_path}")

    eclipse = read_tec_file(eclipse_path)
    quiet   = read_tec_file(quiet_path)

    print("Loaded TEC eclipse + quiet-day data.")
    print(eclipse.head())

    # ------------------------------------------------------------------
    # Compute TEC metrics
    # ------------------------------------------------------------------
    delta, quiet_df, eclipse_df = compute_delta_eclipse(eclipse)
    ztec = compute_ztec(eclipse)

    rot  = compute_rot(eclipse)
    roti = compute_roti(rot)

    # (You can print summaries if you like)
    print("Computed ΔTEC, ZTEC, ROT, ROTI.")

    # ------------------------------------------------------------------
    # Load OMNI data
    # ------------------------------------------------------------------
    omni_path = data_dir / "omn_parameter.txt"
    if not omni_path.exists():
        raise FileNotFoundError(f"Missing OMNI file: {omni_path}")

    omni = read_omni_file(omni_path)
    print("Loaded OMNI data.")
    print(omni.head())

    # ------------------------------------------------------------------
    # Plot ΔTEC
    # ------------------------------------------------------------------
    fig1, ax1 = plot_dtec_all(
        {"AREQ": delta},
        start="2022-05-15",
        end="2022-05-16",
    )
    fig1.savefig(out_dir / "areq_delta.png", dpi=300)
    print(f"Saved: {out_dir / 'areq_delta.png'}")

    # ------------------------------------------------------------------
    # Plot ZTEC
    # ------------------------------------------------------------------
    fig2, ax2 = plot_ztec_all(
        {"AREQ": ztec},
        start="2022-05-15",
        end="2022-05-16",
    )
    fig2.savefig(out_dir / "areq_ztec.png", dpi=300)
    print(f"Saved: {out_dir / 'areq_ztec.png'}")

    # ------------------------------------------------------------------
    # Correlation Heatmap: TEC vs OMNI
    # ------------------------------------------------------------------
    plot_full_correlation_heatmap(
        {"AREQ": eclipse},
        omni,
        save=out_dir / "tec_omni_corr.png",
    )
    print(f"Saved: {out_dir / 'tec_omni_corr.png'}")

    # ------------------------------------------------------------------
    # Cross-correlation plots
    # ------------------------------------------------------------------
    plot_crosscorr_all(
        eclipse,
        omni,
        station="AREQ",
        save=out_dir / "tec_crosscorr.png",
    )
    print(f"Saved: {out_dir / 'tec_crosscorr.png'}")

    print("=== Example completed successfully ===")
    print(f"All output saved in: {out_dir}")


if __name__ == "__main__":
    main()
