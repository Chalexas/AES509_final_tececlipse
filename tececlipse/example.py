"""
Example script for AES 509 Final Project
Using the TEC Eclipse Module (tececlipse.tec_tools)
"""

from tececlipse.tec_tools import (
    read_tec_file,
    read_omni_file,
    compute_delta_tec,
    compute_rot,
    compute_roti,
    compute_ztec,
    align_tec_with_omni,
    compute_correlation,
    plot_deviation_rot_roti,
    plot_tec,
    plot_tec_vs_omni
)


def main():

    print("=== AES509 Final Project Example ===")

    # --------------------------------------------------------------
    # Load Eclipse-Day & Quiet-Day TEC for AREQ
    # --------------------------------------------------------------

    eclipse = read_tec_file("data/areqecli.txt")
    quiet   = read_tec_file("data/areqquit.txt")

    print("Loaded eclipse and quiet data:")
    print(eclipse.head())
    print(quiet.head())


    # --------------------------------------------------------------
    # TEC Processing — ΔTEC, ROT, ROTI, ZTEC
    # --------------------------------------------------------------

    delta = compute_delta_tec(eclipse, quiet)
    rot   = compute_rot(eclipse)
    roti  = compute_roti(rot)
    ztec  = compute_ztec(eclipse, quiet)

    print("Computed ΔTEC, ROT, ROTI, ZTEC.")


    # --------------------------------------------------------------
    # Plot — Multi-panel ΔTEC + ROT + ROTI figure
    # --------------------------------------------------------------

    fig = plot_deviation_rot_roti(delta, rot, roti, station="AREQ")
    fig.savefig("areq_deviation_rot_roti.png", dpi=200)
    print("Saved: areq_deviation_rot_roti.png")


    # --------------------------------------------------------------
    # Load OMNI solar wind parameters
    # --------------------------------------------------------------

    omni = read_omni_file("data/omn_parameter.txt")
    print("Loaded OMNI solar wind parameters:")
    print(omni.head())


    # --------------------------------------------------------------
    # TEC–OMNI Alignment & Correlation
    # --------------------------------------------------------------

    combined = align_tec_with_omni(eclipse, omni)
    corr_bz = compute_correlation(eclipse, omni, param="Bz")

    print(f"Correlation between TEC and IMF Bz: {corr_bz:.3f}")


    # --------------------------------------------------------------
    # TEC vs Solar Wind Plot
    # --------------------------------------------------------------

    fig2, _ = plot_tec_vs_omni(eclipse, omni, param="Bz", station="AREQ")
    fig2.savefig("areq_tec_vs_bz.png", dpi=200)
    print("Saved: areq_tec_vs_bz.png")

    print("=== Example Complete ===")


if __name__ == "__main__":
    main()
