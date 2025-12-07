"""
tec_tools.py

AES509 Final Project - TEC Eclipse Analysis Utilities

Functions included
------------------
- read_tec_file     : robust TEC CSV reader (Date, Time (UTC), TEC (TECU))
- read_omni_file    : OMNI ASCII reader (YEAR DOY HR BZ TEMP DENS SPEED E KP DST F107)
- compute_delta_tec : ΔTEC (%) relative to quiet days (May 14 & 17, 2022)
- compute_ztec      : ZTEC using quiet-day mean/std
- compute_roti      : ROTI from TEC time series
- compute_dtec_dt   : dTEC/dt [TECU/min]
- plot_diurnal_all  : TEC for all stations
- plot_dtec_all     : ΔTEC for all stations
- plot_ztec_all     : ZTEC for all stations
- plot_roti_all     : ROTI for all stations
- plot_dtec_dt_all  : dTEC/dt for all stations
- plot_omni         : stacked OMNI parameters

All plotting functions:
- RETURN (fig, ax) or (fig, axs)
- Optionally save if `save` path is provided
- DO NOT call plt.show() (that’s done in example.py)

Examples
--------
Typical usage from a script or notebook:

>>> from pathlib import Path
>>> from tececlipse.tec_tools import (
...     read_tec_file, compute_delta_tec, compute_ztec,
...     compute_roti, compute_dtec_dt, read_omni_file,
...     plot_diurnal_all, plot_omni, ECLIPSE_START, ECLIPSE_MAX, ECLIPSE_END
... )
>>> df_areq = read_tec_file(Path("data/AREQ_May16.csv"))
>>> delta_areq = compute_delta_tec(df_areq)
>>> ztec_areq = compute_ztec(df_areq)
>>> roti_areq = compute_roti(df_areq["TEC"])
>>> dtecdt_areq = compute_dtec_dt(df_areq["TEC"])
>>> omni = read_omni_file("data/omn_parameter.txt")
>>> fig, ax = plot_diurnal_all({"AREQ": df_areq},
...                            eclipse_start=ECLIPSE_START,
...                            eclipse_max=ECLIPSE_MAX,
...                            eclipse_end=ECLIPSE_END)
>>> fig2, axs = plot_omni(omni,
...                       eclipse_start=ECLIPSE_START,
...                       eclipse_max=ECLIPSE_MAX,
...                       eclipse_end=ECLIPSE_END)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =====================================================================
# 0. CONSTANTS: Eclipse & Quiet Days
# =====================================================================

# Confirmed UTC eclipse times (for shading)
ECLIPSE_START = pd.Timestamp("2022-05-16 01:32:08")
ECLIPSE_MAX   = pd.Timestamp("2022-05-16 04:11:32")
ECLIPSE_END   = pd.Timestamp("2022-05-16 06:50:54")

QUIET_DAYS = ("2022-05-14", "2022-05-17")   # May 14 & 17 (quiet)
ECLIPSE_DAYS = ("2022-05-15", "2022-05-16") # May 15 & 16 (eclipse)


# =====================================================================
# 1. TEC FILE READER
# =====================================================================

def read_tec_file(path: Path | str) -> pd.DataFrame:
    """
    Read a TEC CSV file with columns:
        Date, Time (UTC), TEC (TECU)

    Handles:
        - UTF-8 BOM
        - comma or whitespace separators
        - extra spaces in header
        - non-numeric TEC values

    Parameters
    ----------
    path : str or Path
        Path to the TEC CSV file.

    Returns
    -------
    df : pandas.DataFrame
        DataFrame with a DatetimeIndex and a single column ``'TEC'``.

    Examples
    --------
    Read a single TEC file and inspect the first few rows:

    >>> from tececlipse.tec_tools import read_tec_file
    >>> df = read_tec_file("data/AREQ_May16.csv")
    >>> df.head()  # doctest: +ELLIPSIS
                               TEC
    2022-05-16 00:00:00  ...

    Use a Path object instead of a string:

    >>> from pathlib import Path
    >>> df = read_tec_file(Path("data/AREQ_May14.csv"))
    >>> df.index.dtype_str
    'datetime64[ns]'
    """
    path = Path(path)

    try:
        df = pd.read_csv(
            path,
            encoding="utf-8-sig",
            sep=None,           # auto-detect delimiter (comma/whitespace)
            engine="python",
            header=0
        )
    except Exception as e:
        raise IOError(f"Failed to read TEC file {path}: {e}")

    # Normalise column names
    colmap = {c.lower().strip(): c for c in df.columns}

    try:
        date_col = colmap["date"]
        time_col = colmap["time (utc)"]
        tec_col  = colmap["tec (tecu)"]
    except KeyError:
        raise ValueError(
            f"TEC file {path} must contain columns "
            f"'Date', 'Time (UTC)', 'TEC (TECU)'. "
            f"Found columns: {list(df.columns)}"
        )

    # Build datetime index
    dt = pd.to_datetime(
        df[date_col].astype(str) + " " + df[time_col].astype(str),
        errors="coerce"
    )
    df["datetime"] = dt
    df = df.dropna(subset=["datetime"])
    df = df.set_index("datetime").sort_index()

    # Parse TEC as numeric
    df["TEC"] = pd.to_numeric(df[tec_col], errors="coerce")
    df = df.dropna(subset=["TEC"])

    if df.empty:
        raise ValueError(f"TEC file {path} has no valid TEC records after parsing.")

    return df[["TEC"]]


# =====================================================================
# 2. ΔTEC (%)
# =====================================================================

def compute_delta_tec(df: pd.DataFrame,
                      quiet_days: tuple[str, str] = QUIET_DAYS) -> pd.Series:
    """
    Compute ΔTEC (%) relative to quiet day (May 14 & May 17 by default).

    The disturbance in TEC is defined as::

        ΔTEC(t) = 100 * (TEC(t) - mean_quiet) / mean_quiet

    where ``mean_quiet`` is the mean TEC over the specified quiet days.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame with column ``'TEC'`` and a DatetimeIndex.
    quiet_days : tuple of str, optional
        Dates (``YYYY-MM-DD``) treated as quiet days. By default,
        ``("2022-05-14", "2022-05-17")``.

    Returns
    -------
    delta : pandas.Series
        ΔTEC (%) with the same index as ``df``.

    Examples
    --------
    Compute ΔTEC for a single station using the default quiet days:

    >>> from tececlipse.tec_tools import read_tec_file, compute_delta_tec
    >>> df = read_tec_file("data/AREQ_May16.csv")
    >>> dtec = compute_delta_tec(df)
    >>> dtec.name
    'TEC'

    Use custom quiet days:

    >>> dtec_custom = compute_delta_tec(df, quiet_days=("2022-05-16", "2022-05-16"))
    >>> len(dtec_custom) == len(df)
    True
    """
    qmask = df.index.normalize().isin(pd.to_datetime(list(quiet_days)))
    quiet_mean = df.loc[qmask, "TEC"].mean()

    delta = 100.0 * (df["TEC"] - quiet_mean) / quiet_mean
    return delta


# =====================================================================
# 3. ZTEC
# =====================================================================

def compute_ztec(df: pd.DataFrame,
                 quiet_days: tuple[str, str] = QUIET_DAYS) -> pd.Series:
    """
    Compute ZTEC using quiet-day mean and standard deviation.

    The Z-score normalized TEC is defined as::

        ZTEC(t) = (TEC(t) - mean_quiet) / std_quiet

    where ``mean_quiet`` and ``std_quiet`` are computed from the
    specified quiet days (May 14 & 17 by default).

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame with column ``'TEC'`` and a DatetimeIndex.
    quiet_days : tuple of str, optional
        Dates (``YYYY-MM-DD``) treated as quiet days. By default,
        ``("2022-05-14", "2022-05-17")``.

    Returns
    -------
    z : pandas.Series
        ZTEC series with the same index as ``df`` and name ``"ZTEC"``.

    Examples
    --------
    Compute ZTEC for a station over multiple days:

    >>> from tececlipse.tec_tools import read_tec_file, compute_ztec
    >>> df = read_tec_file("data/AREQ_May16.csv")
    >>> z = compute_ztec(df)
    >>> z.name
    'ZTEC'
    >>> round(float(z.mean()), 1)  # mean is often near 0 for quiet segments
    0.0
    """
    qmask = df.index.normalize().isin(pd.to_datetime(list(quiet_days)))
    quiet_tec = df.loc[qmask, "TEC"]

    mean_q = quiet_tec.mean()
    std_q = quiet_tec.std()

    z = (df["TEC"] - mean_q) / std_q
    z.name = "ZTEC"
    return z


# =====================================================================
# 4. ROTI (Rate of TEC Index)
# =====================================================================

def compute_roti(tec_series: pd.Series, window_minutes: float = 5.0) -> pd.Series:
    """
    Compute ROTI as the standard deviation of TEC differences
    over a sliding window.

    Parameters
    ----------
    tec_series : pandas.Series
        TEC time series with a DatetimeIndex.
    window_minutes : float, optional
        Width of the ROTI window in minutes. The number of samples
        in the rolling window is inferred from the median sampling
        interval of ``tec_series``. Default is 5 minutes.

    Returns
    -------
    roti : pandas.Series
        ROTI values aligned with ``tec_series`` index. The series
        has name ``"ROTI"``.

    Examples
    --------
    Compute ROTI from a TEC time series:

    >>> from tececlipse.tec_tools import read_tec_file, compute_roti
    >>> df = read_tec_file("data/AREQ_May16.csv")
    >>> roti = compute_roti(df["TEC"], window_minutes=5.0)
    >>> roti.name
    'ROTI'
    >>> len(roti) == len(df)
    True
    """
    times = tec_series.index.to_series()
    dt_seconds = times.diff().dt.total_seconds().median()
    if pd.isna(dt_seconds) or dt_seconds <= 0:
        raise ValueError("Cannot infer TEC sampling interval from index.")

    dt_min = dt_seconds / 60.0
    n_samples = max(1, int(round(window_minutes / dt_min)))

    dtec = tec_series.diff()
    roti = dtec.rolling(n_samples).std()
    roti.name = "ROTI"
    return roti


# =====================================================================
# 5. dTEC/dt
# =====================================================================

def compute_dtec_dt(tec_series: pd.Series) -> pd.Series:
    """
    Compute dTEC/dt using first differences, in TECU/min.

    The derivative is approximated as::

        dTEC/dt ≈ ΔTEC / Δt

    where ``Δt`` is the median sampling interval in minutes.

    Parameters
    ----------
    tec_series : pandas.Series
        TEC time series with a DatetimeIndex.

    Returns
    -------
    dtecdt : pandas.Series
        Numerical derivative of TEC vs time in TECU/min. The series
        has name ``"dTEC/dt"``.

    Examples
    --------
    Compute dTEC/dt from a TEC time series:

    >>> from tececlipse.tec_tools import read_tec_file, compute_dtec_dt
    >>> df = read_tec_file("data/AREQ_May16.csv")
    >>> dtecdt = compute_dtec_dt(df["TEC"])
    >>> dtecdt.name
    'dTEC/dt'
    >>> len(dtecdt) == len(df)
    True
    """
    times = tec_series.index.to_series()
    dt_seconds = times.diff().dt.total_seconds().median()
    if pd.isna(dt_seconds) or dt_seconds <= 0:
        raise ValueError("Cannot infer TEC sampling interval from index.")

    dt_min = dt_seconds / 60.0
    dtecdt = tec_series.diff() / dt_min
    dtecdt.name = "dTEC/dt"
    return dtecdt


# =====================================================================
# 6. OMNI READER
# =====================================================================

REQUIRED_OMNI_COLS = ["BZ", "TEMP", "DENS", "SPEED", "E", "KP", "DST", "F107"]

def read_omni_file(path: Path | str) -> pd.DataFrame:
    """
    Read an OMNI ASCII file containing solar wind and geomagnetic parameters.

    The expected format is a space-separated ASCII file with a header row::

        YEAR DOY HR  BZ  TEMP  DENS  SPEED  E  KP  DST  F107

    Parameters
    ----------
    path : str or Path
        Path to the OMNI ASCII file.

    Returns
    -------
    omni_df : pandas.DataFrame
        DataFrame indexed by datetime with the following columns:
        ``"BZ"``, ``"TEMP"``, ``"DENS"``, ``"SPEED"``, ``"E"``,
        ``"KP"``, ``"DST"``, ``"F107"``.

    Raises
    ------
    ValueError
        If any required columns are missing from the file.

    Examples
    --------
    Read an OMNI file and inspect the first few rows:

    >>> from tececlipse.tec_tools import read_omni_file
    >>> omni = read_omni_file("data/omn_parameter.txt")
    >>> sorted(omni.columns)
    ['BZ', 'DENS', 'DST', 'E', 'F107', 'KP', 'SPEED', 'TEMP']
    """
    path = Path(path)

    df = pd.read_csv(
        path,
        delim_whitespace=True,
        header=0
    )

    # Check required columns
    required = ["YEAR", "DOY", "HR"] + REQUIRED_OMNI_COLS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"OMNI file {path} is missing columns: {missing}")

    # Build datetime
    dt = (
        pd.to_datetime(df["YEAR"], format="%Y")
        + pd.to_timedelta(df["DOY"] - 1, unit="D")
        + pd.to_timedelta(df["HR"], unit="H")
    )

    df["datetime"] = dt
    df = df.set_index("datetime").sort_index()

    return df[REQUIRED_OMNI_COLS]


# =====================================================================
# 7. ECLIPSE SHADING HELPER
# =====================================================================

def _shade_eclipse(ax,
                   eclipse_start: pd.Timestamp | None = None,
                   eclipse_max: pd.Timestamp | None = None,
                   eclipse_end: pd.Timestamp | None = None):
    """
    Shade the eclipse interval on a Matplotlib axis and mark key times.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis on which to draw shading and vertical lines.
    eclipse_start : pandas.Timestamp or None, optional
        Eclipse start time. If provided together with ``eclipse_end``,
        the interval is shaded using ``ax.axvspan``.
    eclipse_max : pandas.Timestamp or None, optional
        Eclipse maximum time. If provided, a dotted vertical line is drawn.
    eclipse_end : pandas.Timestamp or None, optional
        Eclipse end time. If provided together with ``eclipse_start``,
        the interval is shaded and a dashed vertical line is drawn.

    Examples
    --------
    Typically used internally by plotting functions, but can be called
    directly:

    >>> import matplotlib.pyplot as plt
    >>> import pandas as pd
    >>> from tececlipse.tec_tools import _shade_eclipse
    >>> fig, ax = plt.subplots()
    >>> t0 = pd.Timestamp("2022-05-16 01:32:08")
    >>> t1 = pd.Timestamp("2022-05-16 06:50:54")
    >>> _ = _shade_eclipse(ax, eclipse_start=t0, eclipse_end=t1)
    """
    if eclipse_start is not None and eclipse_end is not None:
        ax.axvspan(eclipse_start, eclipse_end, color="gray", alpha=0.2)
    if eclipse_start is not None:
        ax.axvline(eclipse_start, color="k", ls="--", lw=1)
    if eclipse_max is not None:
        ax.axvline(eclipse_max,   color="k", ls=":", lw=1)
    if eclipse_end is not None:
        ax.axvline(eclipse_end,   color="k", ls="--", lw=1)


# =====================================================================
# 8. PLOTTING FUNCTIONS (ALL STATIONS)
# =====================================================================

def plot_diurnal_all(station_dict: dict,
                     eclipse_start: pd.Timestamp | None = None,
                     eclipse_max: pd.Timestamp | None = None,
                     eclipse_end: pd.Timestamp | None = None,
                     save: Path | str | None = None):
    """
    Plot diurnal TEC for all stations on a single axis.

    Parameters
    ----------
    station_dict : dict
        Mapping ``station_name -> DataFrame`` where each DataFrame has
        a DatetimeIndex and column ``'TEC'``.
    eclipse_start : pandas.Timestamp or None, optional
        Eclipse start time for shading (see :func:`_shade_eclipse`).
    eclipse_max : pandas.Timestamp or None, optional
        Eclipse maximum time for shading.
    eclipse_end : pandas.Timestamp or None, optional
        Eclipse end time for shading.
    save : str or Path or None, optional
        If provided, path where the figure is saved as a PNG (or other
        Matplotlib-supported format).

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure.
    ax : matplotlib.axes.Axes
        The axis containing the TEC curves.

    Examples
    --------
    Plot diurnal TEC for a single station:

    >>> from tececlipse.tec_tools import read_tec_file, plot_diurnal_all, ECLIPSE_START, ECLIPSE_END
    >>> df_areq = read_tec_file("data/AREQ_May16.csv")
    >>> fig, ax = plot_diurnal_all({"AREQ": df_areq},
    ...                            eclipse_start=ECLIPSE_START,
    ...                            eclipse_end=ECLIPSE_END)
    """
    fig, ax = plt.subplots(figsize=(14, 5))

    for name, df in station_dict.items():
        ax.plot(df.index, df["TEC"], lw=2.0, label=name)

    _shade_eclipse(ax, eclipse_start, eclipse_max, eclipse_end)
    ax.set_title("Diurnal TEC — May 14–17, 2022")
    ax.set_ylabel("TEC (TECU)")
    ax.set_xlabel("UTC")
    ax.grid(alpha=0.3)
    ax.legend()

    if save is not None:
        fig.savefig(save, dpi=300, bbox_inches="tight")

    return fig, ax


def plot_dtec_all(delta_dict: dict,
                  eclipse_start: pd.Timestamp | None = None,
                  eclipse_max: pd.Timestamp | None = None,
                  eclipse_end: pd.Timestamp | None = None,
                  save: Path | str | None = None):
    """
    Plot ΔTEC (%) for all stations on a single axis.

    Parameters
    ----------
    delta_dict : dict
        Mapping ``station_name -> Series`` where each Series contains
        ΔTEC (%) values with a DatetimeIndex.
    eclipse_start : pandas.Timestamp or None, optional
        Eclipse start time for shading.
    eclipse_max : pandas.Timestamp or None, optional
        Eclipse maximum time for shading.
    eclipse_end : pandas.Timestamp or None, optional
        Eclipse end time for shading.
    save : str or Path or None, optional
        If provided, path where the figure is saved.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure.
    ax : matplotlib.axes.Axes
        The axis containing the ΔTEC curves.

    Examples
    --------
    Compute and plot ΔTEC for a single station:

    >>> from tececlipse.tec_tools import read_tec_file, compute_delta_tec, plot_dtec_all
    >>> df = read_tec_file("data/AREQ_May16.csv")
    >>> dtec = compute_delta_tec(df)
    >>> fig, ax = plot_dtec_all({"AREQ": dtec})
    """
    fig, ax = plt.subplots(figsize=(14, 5))

    for name, series in delta_dict.items():
        ax.plot(series.index, series.values, lw=2.0, label=name)

    _shade_eclipse(ax, eclipse_start, eclipse_max, eclipse_end)
    ax.set_title("ΔTEC (%) — May 14–17, 2022")
    ax.set_ylabel("ΔTEC (%)")
    ax.set_xlabel("UTC")
    ax.grid(alpha=0.3)
    ax.legend()

    if save is not None:
        fig.savefig(save, dpi=300, bbox_inches="tight")

    return fig, ax


def plot_ztec_all(ztec_dict: dict,
                  eclipse_start: pd.Timestamp | None = None,
                  eclipse_max: pd.Timestamp | None = None,
                  eclipse_end: pd.Timestamp | None = None,
                  save: Path | str | None = None):
    """
    Plot ZTEC for all stations.

    Parameters
    ----------
    ztec_dict : dict
        Mapping ``station_name -> Series`` where each Series contains
        ZTEC values with a DatetimeIndex.
    eclipse_start : pandas.Timestamp or None, optional
        Eclipse start time for shading.
    eclipse_max : pandas.Timestamp or None, optional
        Eclipse maximum time for shading.
    eclipse_end : pandas.Timestamp or None, optional
        Eclipse end time for shading.
    save : str or Path or None, optional
        If provided, path where the figure is saved.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure.
    ax : matplotlib.axes.Axes
        The axis containing the ZTEC curves.

    Examples
    --------
    Compute and plot ZTEC for two stations:

    >>> from tececlipse.tec_tools import read_tec_file, compute_ztec, plot_ztec_all
    >>> df1 = read_tec_file("data/AREQ_May16.csv")
    >>> df2 = read_tec_file("data/BOGT_May16.csv")
    >>> z1 = compute_ztec(df1)
    >>> z2 = compute_ztec(df2)
    >>> fig, ax = plot_ztec_all({"AREQ": z1, "BOGT": z2})
    """
    fig, ax = plt.subplots(figsize=(14, 5))

    for name, series in ztec_dict.items():
        ax.plot(series.index, series.values, lw=2.0, label=name)

    _shade_eclipse(ax, eclipse_start, eclipse_max, eclipse_end)
    ax.axhline(0.0, color="k", ls="--", lw=1)
    ax.set_title("ZTEC — May 14–17, 2022 (Quiet-normalized)")
    ax.set_ylabel("ZTEC")
    ax.set_xlabel("UTC")
    ax.grid(alpha=0.3)
    ax.legend()

    if save is not None:
        fig.savefig(save, dpi=300, bbox_inches="tight")

    return fig, ax


def plot_roti_all(roti_dict: dict,
                  eclipse_start: pd.Timestamp | None = None,
                  eclipse_max: pd.Timestamp | None = None,
                  eclipse_end: pd.Timestamp | None = None,
                  save: Path | str | None = None):
    """
    Plot ROTI time series for all stations.

    Parameters
    ----------
    roti_dict : dict
        Mapping ``station_name -> Series`` where each Series contains
        ROTI values with a DatetimeIndex.
    eclipse_start : pandas.Timestamp or None, optional
        Eclipse start time for shading.
    eclipse_max : pandas.Timestamp or None, optional
        Eclipse maximum time for shading.
    eclipse_end : pandas.Timestamp or None, optional
        Eclipse end time for shading.
    save : str or Path or None, optional
        If provided, path where the figure is saved.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure.
    ax : matplotlib.axes.Axes
        The axis containing the ROTI curves.

    Examples
    --------
    Compute and plot ROTI for one station:

    >>> from tececlipse.tec_tools import read_tec_file, compute_roti, plot_roti_all
    >>> df = read_tec_file("data/AREQ_May16.csv")
    >>> roti = compute_roti(df["TEC"])
    >>> fig, ax = plot_roti_all({"AREQ": roti})
    """
    fig, ax = plt.subplots(figsize=(14, 5))

    for name, series in roti_dict.items():
        ax.plot(series.index, series.values, lw=1.5, label=name)

    _shade_eclipse(ax, eclipse_start, eclipse_max, eclipse_end)
    ax.set_title("ROTI — May 14–17, 2022")
    ax.set_ylabel("ROTI (TECU/min)")
    ax.set_xlabel("UTC")
    ax.grid(alpha=0.3)
    ax.legend()

    if save is not None:
        fig.savefig(save, dpi=300, bbox_inches="tight")

    return fig, ax


def plot_dtec_dt_all(dtecdt_dict: dict,
                     eclipse_start: pd.Timestamp | None = None,
                     eclipse_max: pd.Timestamp | None = None,
                     eclipse_end: pd.Timestamp | None = None,
                     save: Path | str | None = None):
    """
    Plot dTEC/dt time series for all stations.

    Parameters
    ----------
    dtecdt_dict : dict
        Mapping ``station_name -> Series`` where each Series contains
        dTEC/dt values in TECU/min with a DatetimeIndex.
    eclipse_start : pandas.Timestamp or None, optional
        Eclipse start time for shading.
    eclipse_max : pandas.Timestamp or None, optional
        Eclipse maximum time for shading.
    eclipse_end : pandas.Timestamp or None, optional
        Eclipse end time for shading.
    save : str or Path or None, optional
        If provided, path where the figure is saved.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure.
    ax : matplotlib.axes.Axes
        The axis containing the dTEC/dt curves.

    Examples
    --------
    Compute and plot dTEC/dt for a station:

    >>> from tececlipse.tec_tools import read_tec_file, compute_dtec_dt, plot_dtec_dt_all
    >>> df = read_tec_file("data/AREQ_May16.csv")
    >>> dtecdt = compute_dtec_dt(df["TEC"])
    >>> fig, ax = plot_dtec_dt_all({"AREQ": dtecdt})
    """
    fig, ax = plt.subplots(figsize=(14, 5))

    for name, series in dtecdt_dict.items():
        ax.plot(series.index, series.values, lw=1.5, label=name)

    _shade_eclipse(ax, eclipse_start, eclipse_max, eclipse_end)
    ax.set_title("dTEC/dt — May 14–17, 2022")
    ax.set_ylabel("dTEC/dt (TECU/min)")
    ax.set_xlabel("UTC")
    ax.grid(alpha=0.3)
    ax.legend()

    if save is not None:
        fig.savefig(save, dpi=300, bbox_inches="tight")

    return fig, ax


# =====================================================================
# 9. OMNI PLOTTING
# =====================================================================

def plot_omni(omni_df: pd.DataFrame,
              eclipse_start: pd.Timestamp | None = None,
              eclipse_max: pd.Timestamp | None = None,
              eclipse_end: pd.Timestamp | None = None,
              save: Path | str | None = None):
    """
    Plot all OMNI parameters (BZ, TEMP, DENS, SPEED, E, KP, DST, F107)
    in stacked subplots.

    Parameters
    ----------
    omni_df : pandas.DataFrame
        DataFrame indexed by datetime with columns specified in
        :data:`REQUIRED_OMNI_COLS`.
    eclipse_start : pandas.Timestamp or None, optional
        Eclipse start time for shading.
    eclipse_max : pandas.Timestamp or None, optional
        Eclipse maximum time for shading.
    eclipse_end : pandas.Timestamp or None, optional
        Eclipse end time for shading.
    save : str or Path or None, optional
        If provided, path where the figure is saved.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure.
    axs : numpy.ndarray of matplotlib.axes.Axes
        Array of axes, one per OMNI parameter.

    Examples
    --------
    Plot OMNI parameters over the eclipse interval:

    >>> from tececlipse.tec_tools import read_omni_file, plot_omni, ECLIPSE_START, ECLIPSE_END
    >>> omni = read_omni_file("data/omn_parameter.txt")
    >>> omni_seg = omni.loc["2022-05-14":"2022-05-17"]
    >>> fig, axs = plot_omni(omni_seg,
    ...                      eclipse_start=ECLIPSE_START,
    ...                      eclipse_end=ECLIPSE_END)
    """
    params = REQUIRED_OMNI_COLS
    fig, axs = plt.subplots(len(params), 1, figsize=(12, 16), sharex=True)

    for ax, p in zip(axs, params):
        ax.plot(omni_df.index, omni_df[p], lw=1.5)
        _shade_eclipse(ax, eclipse_start, eclipse_max, eclipse_end)
        ax.set_ylabel(p)
        ax.grid(alpha=0.3)

    axs[0].set_title("OMNI Solar Wind / Geomagnetic Parameters — May 14–17, 2022")
    axs[-1].set_xlabel("UTC")

    if save is not None:
        fig.savefig(save, dpi=300, bbox_inches="tight")

    return fig, axs
