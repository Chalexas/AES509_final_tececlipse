"""
TEC Eclipse Analysis Package
============================

This package provides tools for analyzing GNSS TEC variations
during the May 2022 lunar eclipse, including:

- TEC file reading and cleaning
- ΔTEC percentage deviation
- ZTEC normalization
- ROTI and dTEC/dt computation
- Multi-station TEC plotting
- OMNI solar wind / geomagnetic parameter handling

All functions follow NumPy-style documentation and are designed
to be reused as a scientific analysis module.
"""

from .tec_tools import (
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
    QUIET_DAYS,
    ECLIPSE_DAYS,
)

__all__ = [
    "read_tec_file",
    "read_omni_file",
    "compute_delta_tec",
    "compute_ztec",
    "compute_roti",
    "compute_dtec_dt",
    "plot_diurnal_all",
    "plot_dtec_all",
    "plot_ztec_all",
    "plot_roti_all",
    "plot_dtec_dt_all",
    "plot_omni",
    "ECLIPSE_START",
    "ECLIPSE_MAX",
    "ECLIPSE_END",
    "QUIET_DAYS",
    "ECLIPSE_DAYS",
]
