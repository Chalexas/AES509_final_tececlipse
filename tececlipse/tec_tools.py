"""
tec_tools
=========

Tools for analyzing GNSS TEC response to the May 2022 lunar eclipse, and
its relationship to solar wind / geomagnetic parameters.

The module is written to be reasonably generic: most functions accept
time windows and eclipse / quiet intervals as keyword arguments so
you can re-use them for other events.

Main capabilities
-----------------
* Read station TEC files and OMNI-style solar wind files.
* Clean TEC using physical limits and median filtering.
* Define quiet and eclipse days.
* Compute percentage TEC deviation (ΔTEC) and Z-score TEC (ZTEC).
* Make multi-station plots for diurnal TEC, ΔTEC, and ZTEC, with
  eclipse shading and markers.
* Build a regional “South America TEC Index” (SATI) by averaging ZTEC
  across multiple stations.
* Plot solar-wind / geomagnetic parameters with eclipse markers.
* Compute and plot cross-correlations between TEC and selected
  OMNI parameters.
* Build correlation heatmaps between TEC and OMNI parameters.

All plotting functions return the created Matplotlib figure/axes so
they can be further customized in a notebook script.

Example
-------
>>> from tececlipse import tec_tools as tt
>>> areq = tt.read_tec_file("areqecli.txt")
>>> omni = tt.read_omni_file("omn_parameter.txt")
>>> delta, q_areq, e_areq = tt.compute_delta_eclipse(areq)
>>> z_areq = tt.compute_ztec(areq)
>>> sati = tt.compute_sati({"AREQ": z_areq})
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.signal import medfilt, correlate
import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------------------------------------------------------------
# 0. Types and simple containers
# ---------------------------------------------------------------------------

PathLike = Union[str, Path]


@dataclass
class EclipseWindow:
    """
    Simple container for eclipse timing.

    Parameters
    ----------
    start : pandas.Timestamp
        Eclipse start time (UTC).
    maximum : pandas.Timestamp
        Time of maximum eclipse (UTC).
    end : pandas.Timestamp
        Eclipse end time (UTC).
    """

    start: pd.Timestamp
    maximum: pd.Timestamp
    end: pd.Timestamp


# ---------------------------------------------------------------------------
# 1. TEC reader
# ---------------------------------------------------------------------------

def read_tec_file(path: PathLike) -> pd.DataFrame:
    """
    Read a GNSS TEC time series file.

    The expected format is three whitespace-separated columns::

        YYYY-MM-DD  HH:MM:SS  TEC

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the TEC file.

    Returns
    -------
    df : pandas.DataFrame
        DataFrame indexed by ``datetime`` with a single column ``'TEC'``
        in TEC units (TECU). Any non-numeric TEC entries or invalid
        timestamps are dropped.

    Examples
    --------
    >>> df = read_tec_file("areqecli.txt")
    >>> df.head()
    """
    p = Path(path)
    df = pd.read_csv(p, delim_whitespace=True, header=None)
    df.columns = ["date", "time", "TEC"]

    # Build datetime index
    df["datetime"] = pd.to_datetime(
        df["date"] + " " + df["time"],
        errors="coerce"
    )
    df = df.set_index("datetime")[["TEC"]]

    df["TEC"] = pd.to_numeric(df["TEC"], errors="coerce")
    return df.dropna()


# ---------------------------------------------------------------------------
# 2. OMNI reader
# ---------------------------------------------------------------------------

def read_omni_file(path: PathLike) -> pd.DataFrame:
    """
    Read an OMNI-style solar-wind / geomagnetic parameter file.

    The expected file has a single header line::

        YEAR DOY HR BZ TEMP DENS SPEED E KP DST F107

    followed by whitespace-separated numeric columns.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the OMNI file.

    Returns
    -------
    omni : pandas.DataFrame
        DataFrame indexed by ``datetime`` (UTC hours) with the columns

        * ``'BZ'``   – IMF Bz (nT, GSE)
        * ``'TEMP'`` – solar wind plasma temperature (K)
        * ``'DENS'`` – proton density (cm⁻³)
        * ``'SPEED'`` – solar-wind speed (km/s)
        * ``'E'``    – solar-wind electric field proxy
        * ``'KP'``   – Kp index
        * ``'DST'``  – Dst index (nT)
        * ``'F107'`` – F10.7 solar radio flux index

    Notes
    -----
    If additional descriptive lines are present above the header, you
    should pre-clean the file, or adapt the ``read_csv`` call.
    """
    p = Path(path)
    df = pd.read_csv(p, sep=r"\s+", header=0, engine="python")

    # Build datetime index from YEAR, DOY, HR
    dt = (
        pd.to_datetime(df["YEAR"], format="%Y") +
        pd.to_timedelta(df["DOY"] - 1, unit="D") +
        pd.to_timedelta(df["HR"], unit="H")
    )
    df["datetime"] = dt
    df = df.set_index("datetime")

    cols = ["BZ", "TEMP", "DENS", "SPEED", "E", "KP", "DST", "F107"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"OMNI file is missing columns: {missing}")

    return df[cols]


# ---------------------------------------------------------------------------
# 3. TEC cleaning
# ---------------------------------------------------------------------------

def clean_tec(
    series: pd.Series,
    kernel: int = 5,
    tec_min: float = 1.0,
    tec_max: float = 250.0,
) -> pd.Series:
    """
    Clean a TEC time series using physical limits and median filtering.

    Parameters
    ----------
    series : pandas.Series
        Original TEC series indexed by datetime.
    kernel : int, optional
        Median filter kernel size (must be odd). Default is 5.
    tec_min : float, optional
        Minimum physically reasonable TEC value (TECU). Samples below
        this threshold are set to NaN before interpolation.
    tec_max : float, optional
        Maximum physically reasonable TEC value (TECU). Samples above
        this threshold are set to NaN before interpolation.

    Returns
    -------
    cleaned : pandas.Series
        Cleaned TEC series with the same index. Gaps are linearly
        interpolated in time, then smoothed by a median filter.

    Examples
    --------
    >>> clean = clean_tec(df['TEC'])
    >>> clean.plot()
    """
    x = series.copy()

    # Apply physical limits
    mask_bad = (x < tec_min) | (x > tec_max)
    x[mask_bad] = np.nan

    # Interpolate in time
    x = x.interpolate(method="time")

    # Median filter (works on values, preserve index)
    filtered = medfilt(x.values, kernel_size=kernel)
    return pd.Series(filtered, index=x.index, name=series.name)


# ---------------------------------------------------------------------------
# 4. Quiet / eclipse filters
# ---------------------------------------------------------------------------

def _parse_dates(dates: Sequence[Union[str, pd.Timestamp]]) -> List[pd.Timestamp]:
    return [pd.to_datetime(d).normalize() for d in dates]


def extract_quiet_days(
    df: pd.DataFrame,
    quiet_dates: Sequence[Union[str, pd.Timestamp]] = ("2022-05-14", "2022-05-17"),
) -> pd.DataFrame:
    """
    Extract “quiet” reference days from a TEC DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        TEC DataFrame indexed by datetime with a ``'TEC'`` column.
    quiet_dates : sequence of str or pandas.Timestamp, optional
        Dates (UTC) that should be treated as quiet days. Defaults to
        ``('2022-05-14', '2022-05-17')``.

    Returns
    -------
    quiet_df : pandas.DataFrame
        Subset of ``df`` containing only the requested quiet days.
    """
    days = _parse_dates(quiet_dates)
    mask = df.index.normalize().isin(days)
    return df.loc[mask]


def extract_eclipse_days(
    df: pd.DataFrame,
    eclipse_dates: Sequence[Union[str, pd.Timestamp]] = ("2022-05-15", "2022-05-16"),
) -> pd.DataFrame:
    """
    Extract eclipse-day samples from a TEC DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        TEC DataFrame indexed by datetime with a ``'TEC'`` column.
    eclipse_dates : sequence of str or pandas.Timestamp, optional
        Dates (UTC) that comprise the eclipse interval. Defaults to
        ``('2022-05-15', '2022-05-16')``.

    Returns
    -------
    eclipse_df : pandas.DataFrame
        Subset of ``df`` containing only the eclipse days.
    """
    days = _parse_dates(eclipse_dates)
    mask = df.index.normalize().isin(days)
    return df.loc[mask]


# ---------------------------------------------------------------------------
# 5. ΔTEC (%)
# ---------------------------------------------------------------------------

def compute_delta_eclipse(
    df: pd.DataFrame,
    quiet_dates: Sequence[Union[str, pd.Timestamp]] = ("2022-05-14", "2022-05-17"),
    eclipse_dates: Sequence[Union[str, pd.Timestamp]] = ("2022-05-15", "2022-05-16"),
    limit: float = 125.0,
) -> Tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """
    Compute percentage TEC deviation during the eclipse.

    The definition is

    .. math::

        \\Delta TEC(\\%) = \\frac{TEC_{ecl} - \\bar{TEC}_{quiet}}
                               {\\bar{TEC}_{quiet}} \\times 100 .

    Parameters
    ----------
    df : pandas.DataFrame
        TEC DataFrame with column ``'TEC'``.
    quiet_dates : sequence of str or pandas.Timestamp, optional
        Dates used to define the quiet reference days.
    eclipse_dates : sequence of str or pandas.Timestamp, optional
        Dates used to define the eclipse interval.
    limit : float, optional
        Symmetric clipping limit (in percent). Values above ``+limit``
        or below ``-limit`` are set to NaN to avoid pathological spikes.
        Default is 125.

    Returns
    -------
    delta : pandas.Series
        ΔTEC (%) series defined only on the eclipse days.
    quiet_df : pandas.DataFrame
        TEC subset for the quiet days.
    eclipse_df : pandas.DataFrame
        TEC subset for the eclipse days.

    Examples
    --------
    >>> delta, quiet, eclipse = compute_delta_eclipse(areq_df)
    >>> delta.plot()
    """
    quiet_df = extract_quiet_days(df, quiet_dates=quiet_dates)
    eclipse_df = extract_eclipse_days(df, eclipse_dates=eclipse_dates)

    quiet_mean = quiet_df["TEC"].mean()
    delta = (eclipse_df["TEC"] - quiet_mean) / quiet_mean * 100.0

    delta[(delta > limit) | (delta < -limit)] = np.nan
    delta.name = "ΔTEC"
    return delta, quiet_df, eclipse_df


# ---------------------------------------------------------------------------
# 6. ZTEC
# ---------------------------------------------------------------------------

def compute_ztec(
    df: pd.DataFrame,
    quiet_dates: Sequence[Union[str, pd.Timestamp]] = ("2022-05-14", "2022-05-17"),
) -> pd.Series:
    """
    Compute Z-score normalized TEC (ZTEC) relative to quiet days.

    Parameters
    ----------
    df : pandas.DataFrame
        TEC DataFrame with column ``'TEC'``.
    quiet_dates : sequence of str or pandas.Timestamp, optional
        Dates used to define the quiet reference statistics.

    Returns
    -------
    ztec : pandas.Series
        Z-score TEC series on the full time span of ``df``:

        .. math::

            ZTEC = \\frac{TEC - \\mu_{quiet}}{\\sigma_{quiet}} .

    Notes
    -----
    You will typically slice this series to the eclipse interval
    before plotting.
    """
    quiet = extract_quiet_days(df, quiet_dates=quiet_dates)
    mean = quiet["TEC"].mean()
    std = quiet["TEC"].std()

    z = (df["TEC"] - mean) / std
    z.name = "ZTEC"
    return z


# ---------------------------------------------------------------------------
# 7. South America TEC Index (SATI)
# ---------------------------------------------------------------------------

def compute_sati(
    ztec_dict: Mapping[str, pd.Series],
    start: Optional[Union[str, pd.Timestamp]] = None,
    end: Optional[Union[str, pd.Timestamp]] = None,
    min_stations: int = 1,
) -> pd.Series:
    """
    Build a regional 'South America TEC Index' (SATI) by averaging ZTEC.

    Parameters
    ----------
    ztec_dict : mapping
        Mapping of station name → ZTEC series (all with datetime index).
    start, end : str or pandas.Timestamp, optional
        Optional time window to restrict before averaging.
        If ``None``, the union of all series is used.
    min_stations : int, optional
        Minimum number of valid station values required for the average
        at a given time. Samples with fewer contributing stations are
        set to NaN. Default is 1.

    Returns
    -------
    sati : pandas.Series
        Regional index defined as the mean of all available ZTEC series
        at each timestamp.

    Examples
    --------
    >>> ztec_dict = {st: compute_ztec(df) for st, df in tec.items()}
    >>> sati = compute_sati(ztec_dict, "2022-05-15", "2022-05-16")
    """
    # Align into single DataFrame
    z_df = pd.DataFrame(ztec_dict)

    if start is not None or end is not None:
        z_df = z_df.loc[start:end]

    counts = z_df.count(axis=1)
    sati = z_df.mean(axis=1)
    sati[counts < min_stations] = np.nan
    sati.name = "SATI"
    return sati


def plot_sati(
    sati: pd.Series,
    eclipse: Optional[EclipseWindow] = None,
    title: str = "South America TEC Disturbance Index (SATI)",
    save: Optional[PathLike] = None,
):
    """
    Plot the regional South America TEC Index (SATI).

    Parameters
    ----------
    sati : pandas.Series
        SATI series returned by :func:`compute_sati`.
    eclipse : EclipseWindow, optional
        Eclipse start/maximum/end times. If provided, shaded and
        vertical markers are drawn.
    title : str, optional
        Figure title.
    save : str or pathlib.Path, optional
        Optional output path. If provided, the figure is saved
        with ``dpi=300``.

    Returns
    -------
    fig, ax : matplotlib.figure.Figure, matplotlib.axes.Axes
        The created figure and axes.
    """
    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(sati.index, sati.values, lw=2.5, label="SATI")
    ax.axhline(0, color="k", lw=1.0, ls="--", label="ZTEC = 0")

    if eclipse is not None:
        ax.axvspan(eclipse.start, eclipse.end, color="gray", alpha=0.2)
        ax.axvline(eclipse.start, color="k", ls="--")
        ax.axvline(eclipse.maximum, color="k", ls=":")
        ax.axvline(eclipse.end, color="k", ls="--")

    ax.set_ylabel("ZTEC (mean)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()

    if save is not None:
        fig.savefig(save, dpi=300)

    return fig, ax


# ---------------------------------------------------------------------------
# 8. Multi-station plots (diurnal TEC, ΔTEC, ZTEC)
# ---------------------------------------------------------------------------

def plot_diurnal_all(
    stations_dict: Mapping[str, pd.DataFrame],
    start: Union[str, pd.Timestamp],
    end: Union[str, pd.Timestamp],
    eclipse: Optional[EclipseWindow] = None,
    title: str = "Diurnal TEC — May 15–16, 2022",
    save: Optional[PathLike] = None,
):
    """
    Plot diurnal TEC for multiple stations on a single panel.

    Parameters
    ----------
    stations_dict : mapping
        Mapping of station name → TEC DataFrame (with column ``'TEC'``).
    start, end : str or pandas.Timestamp
        Time limits for the x-axis.
    eclipse : EclipseWindow, optional
        Eclipse timing to shade and mark.
    title : str, optional
        Figure title.
    save : str or pathlib.Path, optional
        Optional output path for saving the figure.

    Returns
    -------
    fig, ax : matplotlib.figure.Figure, matplotlib.axes.Axes
    """
    fig, ax = plt.subplots(figsize=(16, 5))

    for name, df in stations_dict.items():
        seg = df.loc[start:end]
        ax.plot(seg.index, seg["TEC"], lw=2.5, label=name)

    if eclipse is not None:
        ax.axvspan(eclipse.start, eclipse.end, color="gray", alpha=0.2)
        ax.axvline(eclipse.start, color="k", ls="--")
        ax.axvline(eclipse.maximum, color="k", ls=":")
        ax.axvline(eclipse.end, color="k", ls="--")

    ax.set_title(title)
    ax.set_ylabel("TEC (TECU)")
    ax.legend()
    ax.grid(alpha=0.3)

    if save is not None:
        fig.savefig(save, dpi=300)

    return fig, ax


def plot_dtec_all(
    dtec_dict: Mapping[str, pd.Series],
    start: Union[str, pd.Timestamp],
    end: Union[str, pd.Timestamp],
    eclipse: Optional[EclipseWindow] = None,
    title: str = "ΔTEC (%) — May 15–16, 2022",
    save: Optional[PathLike] = None,
):
    """
    Plot ΔTEC (%) for multiple stations on a single panel.

    Parameters
    ----------
    dtec_dict : mapping
        Mapping of station name → ΔTEC series.
    start, end : str or pandas.Timestamp
        Time limits for the x-axis (usually eclipse days).
    eclipse : EclipseWindow, optional
        Eclipse timing to shade and mark.
    title : str, optional
        Figure title.
    save : str or pathlib.Path, optional
        If provided, path to save the figure at ``dpi=300``.

    Returns
    -------
    fig, ax : matplotlib.figure.Figure, matplotlib.axes.Axes
    """
    fig, ax = plt.subplots(figsize=(16, 5))

    for name, dtec in dtec_dict.items():
        seg = dtec.loc[start:end].dropna()
        ax.plot(seg.index, seg.values, lw=2.5, label=name)

    if eclipse is not None:
        ax.axvspan(eclipse.start, eclipse.end, color="gray", alpha=0.2)
        ax.axvline(eclipse.start, color="k", ls="--")
        ax.axvline(eclipse.maximum, color="k", ls=":")
        ax.axvline(eclipse.end, color="k", ls="--")

    ax.set_title(title)
    ax.set_ylabel("ΔTEC (%)")
    ax.legend()
    ax.grid(alpha=0.3)

    if save is not None:
        fig.savefig(save, dpi=300)

    return fig, ax


def plot_ztec_all(
    ztec_dict: Mapping[str, pd.Series],
    start: Union[str, pd.Timestamp],
    end: Union[str, pd.Timestamp],
    eclipse: Optional[EclipseWindow] = None,
    title: str = "ZTEC — May 15–16, 2022",
    save: Optional[PathLike] = None,
):
    """
    Plot ZTEC for multiple stations on a single panel.

    Parameters
    ----------
    ztec_dict : mapping
        Mapping of station name → ZTEC series.
    start, end : str or pandas.Timestamp
        Time limits for the x-axis.
    eclipse : EclipseWindow, optional
        Eclipse timing to shade and mark.
    title : str, optional
        Figure title.
    save : str or pathlib.Path, optional
        Optional path to save the figure.

    Returns
    -------
    fig, ax : matplotlib.figure.Figure, matplotlib.axes.Axes
    """
    fig, ax = plt.subplots(figsize=(16, 5))

    for name, z in ztec_dict.items():
        seg = z.loc[start:end].dropna()
        ax.plot(seg.index, seg.values, lw=2.5, label=name)

    if eclipse is not None:
        ax.axvspan(eclipse.start, eclipse.end, color="gray", alpha=0.2)
        ax.axvline(eclipse.start, color="k", ls="--")
        ax.axvline(eclipse.maximum, color="k", ls=":")
        ax.axvline(eclipse.end, color="k", ls="--")

    # Zero line
    ax.axhline(0, color="k", ls="--", lw=1.0)

    ax.set_title(title)
    ax.set_ylabel("ZTEC")
    ax.legend()
    ax.grid(alpha=0.3)

    if save is not None:
        fig.savefig(save, dpi=300)

    return fig, ax


# ---------------------------------------------------------------------------
# 9. OMNI plotting
# ---------------------------------------------------------------------------

def plot_omni_parameters(
    omni: pd.DataFrame,
    start: Union[str, pd.Timestamp],
    end: Union[str, pd.Timestamp],
    eclipse: Optional[EclipseWindow] = None,
    params: Optional[Sequence[str]] = None,
    titles: Optional[Sequence[str]] = None,
    save: Optional[PathLike] = None,
):
    """
    Plot selected OMNI parameters in a stacked multi-panel figure.

    Parameters
    ----------
    omni : pandas.DataFrame
        OMNI DataFrame returned by :func:`read_omni_file`.
    start, end : str or pandas.Timestamp
        Time window for plotting.
    eclipse : EclipseWindow, optional
        Eclipse timing to shade and mark.
    params : sequence of str, optional
        Column names to plot. Defaults to
        ``('BZ', 'TEMP', 'DENS', 'SPEED', 'E', 'KP', 'DST')``.
    titles : sequence of str, optional
        y-axis labels for each parameter. If ``None``, sensible defaults
        are used.
    save : str or pathlib.Path, optional
        Optional output path. If supplied, the figure is saved.

    Returns
    -------
    fig, axs : matplotlib.figure.Figure, numpy.ndarray of Axes
    """
    if params is None:
        params = ("BZ", "TEMP", "DENS", "SPEED", "E", "KP", "DST")

    omni_sub = omni.loc[start:end]

    if titles is None:
        titles = [
            "IMF Bz (nT)",
            "Plasma Temp (K)",
            "Proton Density (cm⁻³)",
            "Solar Wind Speed (km/s)",
            "E-field proxy",
            "Kp index",
            "Dst index (nT)",
        ]

    fig, axs = plt.subplots(len(params), 1, figsize=(14, 2.5 * len(params)), sharex=True)

    for ax, p, lab in zip(axs, params, titles):
        ax.plot(omni_sub.index, omni_sub[p], lw=2.5)

        if eclipse is not None:
            ax.axvspan(eclipse.start, eclipse.end, color="gray", alpha=0.2)
            ax.axvline(eclipse.start, color="k", ls="--")
            ax.axvline(eclipse.maximum, color="k", ls=":")
            ax.axvline(eclipse.end, color="k", ls="--")

        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)

    axs[-1].set_xlabel("UTC Time")
    fig.suptitle("Solar Wind and Geomagnetic Parameters", fontsize=16)
    plt.tight_layout()

    if save is not None:
        fig.savefig(save, dpi=300)

    return fig, axs


# ---------------------------------------------------------------------------
# 10. TEC × OMNI correlation heatmap
# ---------------------------------------------------------------------------

def plot_full_correlation_heatmap(
    tec_dict: Mapping[str, pd.DataFrame],
    omni_df: pd.DataFrame,
    start: Union[str, pd.Timestamp] = "2022-05-15",
    end: Union[str, pd.Timestamp] = "2022-05-16",
    omni_params: Sequence[str] = ("BZ", "SPEED", "KP", "DST"),
    save: Optional[PathLike] = None,
):
    """
    Plot a correlation heatmap between TEC (rows) and OMNI parameters
    (columns) over a given time window.

    Parameters
    ----------
    tec_dict : mapping
        Mapping of station name → TEC DataFrame.
    omni_df : pandas.DataFrame
        OMNI DataFrame returned by :func:`read_omni_file`.
    start, end : str or pandas.Timestamp, optional
        Time window over which to compute the correlations.
    omni_params : sequence of str, optional
        OMNI parameter columns to include as heatmap columns.
    save : str or pathlib.Path, optional
        Optional output path to save the figure.

    Returns
    -------
    corr_sub : pandas.DataFrame
        Correlation matrix with TEC rows and OMNI columns.
    """
    # TEC columns
    tec_cols = {}
    for st, df in tec_dict.items():
        tec_cols[f"TEC_{st}"] = df["TEC"]

    df_corr = pd.DataFrame(tec_cols)
    df_corr = df_corr.join(omni_df, how="inner")
    df_corr = df_corr.loc[start:end]

    corr = df_corr.corr()

    tec_rows = list(tec_cols.keys())
    corr_sub = corr.loc[tec_rows, list(omni_params)]

    plt.figure(figsize=(10, 6))
    sns.heatmap(
        corr_sub,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        vmin=-1,
        vmax=1,
        linewidths=0.5,
    )
    plt.title("Correlation Heatmap: TEC (rows) vs OMNI (columns)")
    plt.tight_layout()

    if save is not None:
        plt.savefig(save, dpi=300)

    plt.show()
    return corr_sub


# ---------------------------------------------------------------------------
# 11. Cross-correlation utilities
# ---------------------------------------------------------------------------

def compute_crosscorr(
    x: np.ndarray,
    y: np.ndarray,
    max_lag: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute normalized cross-correlation between two 1-D arrays.

    Parameters
    ----------
    x, y : array_like
        Input sequences (must have the same length after dropping NaNs).
    max_lag : int, optional
        Maximum lag (in samples) to include in the output. The returned
        lags range from ``-max_lag`` to ``+max_lag``.

    Returns
    -------
    lags : numpy.ndarray
        Array of integer lags (samples).
    corr : numpy.ndarray
        Normalized cross-correlation coefficients for each lag.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    # Remove any remaining NaNs jointly
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if len(x) == 0 or len(y) == 0:
        return np.array([]), np.array([])

    x = x - np.nanmean(x)
    y = y - np.nanmean(y)

    c = correlate(x, y, mode="full")
    c = c / (np.nanstd(x) * np.nanstd(y) * len(x))

    lags = np.arange(-len(x) + 1, len(x))
    mask = (lags >= -max_lag) & (lags <= max_lag)

    return lags[mask], c[mask]


def plot_crosscorr_single(
    tec_df: pd.DataFrame,
    omni_df: pd.DataFrame,
    param: str,
    station: str,
    max_lag: int = 20,
    save: Optional[PathLike] = None,
):
    """
    Cross-correlate TEC with a single OMNI parameter for one station.

    Parameters
    ----------
    tec_df : pandas.DataFrame
        TEC DataFrame for a single station.
    omni_df : pandas.DataFrame
        OMNI DataFrame.
    param : str
        OMNI column to correlate with (e.g. ``'BZ'``, ``'KP'``,
        ``'DST'``, ``'SPEED'``).
    station : str
        Station name (for the plot title).
    max_lag : int, optional
        Maximum lag in samples.
    save : str or pathlib.Path, optional
        Optional path to save the figure.

    Returns
    -------
    fig, ax : matplotlib.figure.Figure, matplotlib.axes.Axes
    """
    eclipse = extract_eclipse_days(tec_df)
    sw = omni_df[param].loc[eclipse.index.min():eclipse.index.max()]

    merged = pd.merge(
        eclipse[["TEC"]],
        sw.rename(param),
        left_index=True,
        right_index=True,
        how="inner",
    ).dropna()

    lags, cc = compute_crosscorr(
        merged["TEC"].values,
        merged[param].values,
        max_lag=max_lag,
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(lags, cc, lw=2.5)
    ax.axvline(0, color="k", ls="--")
    ax.set_title(f"Cross-Correlation: TEC vs {param} ({station})")
    ax.set_xlabel("Lag (samples)")
    ax.set_ylabel("Correlation")
    ax.grid(alpha=0.3)

    if save is not None:
        fig.savefig(save, dpi=300)

    return fig, ax


def plot_crosscorr_all(
    tec_df: pd.DataFrame,
    omni_df: pd.DataFrame,
    station: str,
    params: Sequence[str] = ("BZ", "KP", "DST", "SPEED"),
    max_lag: int = 20,
    save: Optional[PathLike] = None,
):
    """
    Make a 4-panel cross-correlation plot between TEC and several
    OMNI parameters for a single station.

    Parameters
    ----------
    tec_df : pandas.DataFrame
        TEC DataFrame for a single station.
    omni_df : pandas.DataFrame
        OMNI DataFrame.
    station : str
        Station name used in the title.
    params : sequence of str, optional
        List of OMNI parameters to correlate with. Defaults to
        ``('BZ', 'KP', 'DST', 'SPEED')``.
    max_lag : int, optional
        Maximum lag in samples.
    save : str or pathlib.Path, optional
        Optional figure save path.

    Returns
    -------
    fig, axs : matplotlib.figure.Figure, numpy.ndarray of Axes
    """
    eclipse = extract_eclipse_days(tec_df)
    merged = pd.DataFrame(index=eclipse.index)
    merged["TEC"] = eclipse["TEC"]

    for p in params:
        merged[p] = omni_df[p].loc[eclipse.index.min():eclipse.index.max()]

    merged = merged.dropna()

    fig, axs = plt.subplots(len(params), 1, figsize=(12, 3 * len(params)), sharex=True)

    for ax, p in zip(axs, params):
        lags, cc = compute_crosscorr(
            merged["TEC"].values,
            merged[p].values,
            max_lag=max_lag,
        )
        ax.plot(lags, cc, lw=2.5)
        ax.axvline(0, color="k", ls="--")
        ax.set_ylabel(p)
        ax.grid(alpha=0.3)

    axs[0].set_title(f"TEC Cross-Correlations — {station}")
    axs[-1].set_xlabel("Lag (samples)")

    if save is not None:
        fig.savefig(save, dpi=300)

    return fig, axs


# ---------------------------------------------------------------------------
# 12. Simple example / smoke test for module usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # This block is not executed when you ``import tec_tools``, but it
    # can be run directly (``python tec_tools.py``) as a quick example.
    import os

    print("tec_tools: quick smoke test (paths are dummy examples)")

    base = Path(".")
    areq_path = base / "areqecli.txt"
    omni_path = base / "omn_parameter.txt"

    if areq_path.exists() and omni_path.exists():
        areq = read_tec_file(areq_path)
        omni = read_omni_file(omni_path)

        delta, q_areq, e_areq = compute_delta_eclipse(areq)
        z_areq = compute_ztec(areq)

        ztec_dict = {"AREQ": z_areq}
        sati = compute_sati(ztec_dict)

        # Define an example eclipse window (you can change these times)
        eclipse = EclipseWindow(
            start=pd.Timestamp("2022-05-16T01:32:08Z"),
            maximum=pd.Timestamp("2022-05-16T04:11:32Z"),
            end=pd.Timestamp("2022-05-16T06:50:54Z"),
        )

        plot_diurnal_all({"AREQ": areq}, "2022-05-15", "2022-05-16", eclipse=eclipse)
        plot_dtec_all({"AREQ": delta}, "2022-05-15", "2022-05-16", eclipse=eclipse)
        plot_ztec_all({"AREQ": z_areq}, "2022-05-15", "2022-05-16", eclipse=eclipse)
        plot_sati(sati, eclipse=eclipse)

        plot_omni_parameters(omni, "2022-05-15", "2022-05-16", eclipse=eclipse)
        plot_full_correlation_heatmap({"AREQ": areq}, omni)

        plot_crosscorr_all(areq, omni, station="AREQ")

        plt.show()
    else:
        print("Example TEC/OMNI files not found; skipping demo.")
