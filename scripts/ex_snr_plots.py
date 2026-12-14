"""
Every EX variant against the observation, for each S/N rung.

Reads the mock catalogues from scripts/sim_mock_lines.py
(<mock-root>/<suite>/EX_k/[<sub>/]mock_{lines,sightlines}_snr-<rung>.csv) and the observed
spectra and VPFIT fits from data/Obs/, so it needs no simulation files and runs in seconds.

Both sides get the same cuts: H I only, b_err <= 10, logN_err <= 0.5, inside the cos.list
windows, outside the proximity zone, z <= z_max. The absorption path dX comes from the same
windows on both sides, since a mock covers exactly its template's path; the flux pixels come
from the same masks.

Rows are S/N rungs, per resolution element. In the 'data' row every mock carries its
template's observed error array and the observation is the whole sample. In a fixed-S/N row
the observation is the subset of sightlines whose own S/N per resel falls in that rung's bin
(edges at the geometric midpoints between rungs); the mocks are all of them, so only the noise
changes down a column. The full observed sample is drawn dashed for reference. A rung
whose bin holds no observed sightline is drawn with mocks and that reference only.

Bands, 16-84% (1 sigma) and 2.5-97.5% (2 sigma). Simulation: 200 draws, each one survey (one
mock per template) of that EX model plus the offset of a randomly chosen CV box, i.e. that
box's curve over all its mocks minus the mean over boxes, taken in the plotted quantity (log
on log axes). The band then holds survey and box-to-box scatter, with sigma_CV measured at
fiducial physics. CV mocks are read from <mock-root>/<suite>/CV/CV_i/[<sub>/]; IllustrisTNG
leaves out CV_2, CV_8, CV_17, which ran a newer Arepo than EX. A rung without CV mocks gets
the survey band alone, and the legend says which. Observation: bootstrap of sightlines.
The EX models share initial conditions, so the differences between them carry no cosmic
variance; the CV band asks whether one box could tell them apart against data.

With --separate-cv the simulation bands are the survey scatter alone, and the CV set is drawn
on its own, hatched: mean over the boxes +-1 (2) sigma_CV in the plotted quantity.

sigma_CV. A box curve pools all its m mocks per template, so boxes with no cosmic variance
between them would still scatter by the sightline sampling of that pool. Per box, its
variance comes from a bootstrap of the box's mocks within each template, times m / (m - 1);
the mean over boxes is subtracted in quadrature from the variance over boxes. sigma_CV is zero where sampling accounts for all of it, and the box offsets above are
scaled by sigma_CV / (std over boxes) to carry the same width.

Paired test. Within a suite, mock i is the same skewers and noise deviates in every EX model
(shared sightlines; sim_mock_lines seeds each mock by its index), so one survey draw applied
to two models cancels the density field they share. The 16-84% (2.5-97.5%) range of b - a
over those draws, in the plotted quantity, is the scatter of the feedback difference alone;
where it excludes zero, one survey of this field tells the two models apart.

Output, per suite with mocks:
    panel_<suite>.png                rows S/N, columns CDDF | flux PDF | b PDF
    b_N_plane_<suite>.png            rows S/N, columns EX models; every line as a point,
                                     mock 68/95% contours
    <sub>_vs_raw/<stat>_<suite>.png  the panel statistics with and without --sub
    single/<stat>/...                every statistic and rung as its own figure
    2sigma/...                       the band figures above with 2 sigma bands
    cv_vs_ex_<suite>.png             as the panel: (max - min over EX models) / sigma_CV
    overlap_<suite>.csv              per rung, statistic and band: fraction of bins where
                                     one model's curve lies inside another's band
    paired_<suite>.png               as the panel: EX_k - EX_0 with its paired band
    paired_<suite>.csv               per rung, statistic, pair and band: fraction of bins
                                     whose paired band excludes zero
    aod_panel_<suite>.png            systems: f(N_a, X) | saturated fraction | dv90 PDF
    ew_panel_<suite>.png             systems: d2n/dW dX | dn/dX(>W)
    profiles_panel_<suite>.png       mean N_a(v) / N_a of systems in three log N_a bins
    planes/<plane>_<suite>.png       rows S/N, columns EX models: every system as a point, mock
                                     68/95% contours; curve of growth against N_a and against
                                     the fitted column, N_a against the fitted column,
                                     components per system, W against dv90
    ew_quicklook_<suite>.png         per-sightline EW sum and absorber count per dX, from the
                                     mock_sightlines summaries (unpadded runs, no contamination
                                     mask: the observed side still holds metals and Lyb)

Systems (from sim_mock_lines: mock_systems/mock_profiles_snr-<rung>.csv). A system is one
fitting window on the clean pixels, the usable ones minus the contamination mask built from
her VPFIT fit, touching no masked pixel; the observed systems are measured here on the same
pixels with the same code. N_a is the apparent optical depth column (Savage & Sembach 1991),
a lower limit where saturated, on both sides alike. Their path is the clean pixels' dX. The
fitted column of a system sums every H I component of that side's own fit (her VPFIT, the
mock fit) whose Lyman-alpha falls inside it, poorly constrained ones included. A suite or
rung without systems files has these statistics empty.

--obs-style sightlines draws every observed sightline on its own instead of the pooled curve
and its bootstrap band: lines for curves, dots for statistics too sparse for one sightline
(those on coarser bins, empty bins left out). S/N-matched sightlines are black, the rest light
grey; the pooled S/N-matched curve stays as a thin dashed reference. The model bands become
the scatter of single mocks, not of survey means, with the median mock as the line, so the
comparison is one sightline against one sightline. No CV, overlap, paired or plane output.

    python scripts/ex_snr_plots.py                     # uvb_match, compared to raw
    python scripts/ex_snr_plots.py --sub '' --out plots/obs/ex_snr_raw
    python scripts/ex_snr_plots.py --separate-cv --out plots/obs/ex_cv_separate
    python scripts/ex_snr_plots.py --obs-style sightlines --out plots/obs/ex_snr_sightlines
    python scripts/ex_snr_plots.py --self-test
"""

import argparse
import csv
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import observations as obs                                       # noqa: E402
import vpfit_catalog as vp                                       # noqa: E402
from cosmic_variance import CV_2021                              # noqa: E402
import voigt_fit                                                 # noqa: E402
from obs_cddf import absorption_distance, dx_dz, forest_ranges   # noqa: E402
from mock_lines_report import SIMS, MAX_B_ERR, MAX_LOGN_ERR      # noqa: E402
from sim_mock_lines import (FLUX_EDGES, PROFILE_KEYS, Z_MAX,     # noqa: E402
                            load_templates, measure_systems)

SUITES = ['IllustrisTNG', 'SIMBA']
RUNGS = ['data', '10', '20', '40', '80']
# Fixed-order categorical slots that pass the colour-blind separation check; the tab10
# red/green pair used elsewhere does not.
COLOURS = {'EX_0': '#2a78d6', 'EX_1': '#eb6834', 'EX_2': '#1baf7a', 'EX_3': '#eda100'}

LOGN_EDGES = np.round(np.arange(12.0, 17.0 + 1e-9, 0.05), 2)
B_EDGES = np.arange(0.0, 201.0, 1.0)
BN_LOGN = np.arange(12.0, 16.0 + 1e-9, 0.1)
BN_B = np.arange(0.0, 100.0 + 1e-9, 2.0)
BN_EDGES = np.arange(12.5, 15.5 + 1e-9, 0.25)
LOGW_EDGES = np.round(np.arange(0.5, 3.5 + 1e-9, 0.1), 2)       # log10 W_r [mA]
DV90_EDGES = np.arange(0.0, 400.0 + 1e-9, 10.0)
HIST_KEYS = ('logN', 'b', 'bN', 'flux', 'Na', 'Na_sat', 'ew', 'dv90', 'nprof', 'prof',
             'dx_sys')
SYS_KEYS = ('logNa', 'logW', 'dv90', 'saturated', 'logNvp', 'ncomp')
N_DRAWS = 200
LEVELS = {'1sigma': (16, 84), '2sigma': (2.5, 97.5)}
N_SIGMA = {'1sigma': 1, '2sigma': 2}
CV_COLOUR = '#7a3e9d'
CV_SKIP = {'IllustrisTNG': CV_2021}


def unit_hist(unit, values, edges, n_units):
    """Histogram of `values` per unit (one row per mock or per observed sightline)."""
    k = np.digitize(values, edges) - 1
    ok = (k >= 0) & (k < len(edges) - 1)
    out = np.zeros((n_units, len(edges) - 1))
    np.add.at(out, (unit[ok], k[ok]), 1.0)
    return out


def system_units(n, systems=None):
    """Per-unit histograms of the systems, and their per-system values; empty without them.
    `systems`: per-system 'unit' and SYS_KEYS, per-unit 'nprof', 'prof' and 'dx_sys'."""
    if systems is None:
        systems = {k: np.array([]) for k in ('unit', *SYS_KEYS)}
        systems.update(nprof=np.zeros((n, len(PROFILE_KEYS))),
                       prof=np.zeros((n, len(PROFILE_KEYS), obs.PROFILE_V.size)),
                       dx_sys=np.zeros(n))
    u = np.asarray(systems['unit'], int)
    na = np.asarray(systems['logNa'], float)
    sat = np.asarray(systems['saturated'], float) > 0
    return {'Na': unit_hist(u, na, LOGN_EDGES, n),
            'Na_sat': unit_hist(u[sat], na[sat], LOGN_EDGES, n),
            'ew': unit_hist(u, np.asarray(systems['logW'], float), LOGW_EDGES, n),
            'dv90': unit_hist(u, np.asarray(systems['dv90'], float), DV90_EDGES, n),
            'nprof': np.asarray(systems['nprof'], float),
            'prof': np.asarray(systems['prof'], float),
            'dx_sys': np.asarray(systems['dx_sys'], float),
            'systems': {k: np.asarray(systems[k], float) for k in ('unit', *SYS_KEYS)}}


def build_units(names, unit, z, b, logN, flux_counts, dx, b_logn_min, systems=None):
    """Per-unit histograms, rebuilt into every statistic by summing, plus the raw lines."""
    n = len(names)
    unit, b, logN = np.asarray(unit, int), np.asarray(b, float), np.asarray(logN, float)
    strong = logN >= b_logn_min
    bn = np.zeros((n, len(BN_EDGES) - 1, len(B_EDGES) - 1))
    kn, kb = np.digitize(logN, BN_EDGES) - 1, np.digitize(b, B_EDGES) - 1
    ok = (kn >= 0) & (kn < bn.shape[1]) & (kb >= 0) & (kb < bn.shape[2])
    np.add.at(bn, (unit[ok], kn[ok], kb[ok]), 1.0)
    return {'names': np.asarray(names), 'dx': np.asarray(dx, float),
            'logN': unit_hist(unit, logN, LOGN_EDGES, n),
            'b': unit_hist(unit[strong], b[strong], B_EDGES, n),
            'bN': bn,
            'flux': np.asarray(flux_counts, float),
            'lines': (unit, logN, b),
            **system_units(n, systems)}


def _grouped(counts, edges, group):
    c = counts.reshape(*counts.shape[:-1], -1, group).sum(-1)
    e = edges[::group]
    return 0.5 * (e[1:] + e[:-1]), c, np.diff(e)


def _density(counts, edges, group):
    x, c, w = _grouped(counts, edges, group)
    return x, c / np.maximum(c.sum(-1, keepdims=True), 1) / w


def _cdf(counts, edges):
    c = np.cumsum(counts, -1)
    return edges[1:], c / np.maximum(c[..., -1:], 1)


def per_path(h, dx, key, edges, group):
    """log10 of d2n / d(10^x) dX, for h[key] histogrammed in x."""
    x, c, _ = _grouped(h[key], edges, group)
    e = edges[::group]
    with np.errstate(divide='ignore', invalid='ignore'):
        f = c / (np.diff(10.0 ** e) * np.asarray(dx, float)[..., None])
        return x, np.where(c > 0, np.log10(f), np.nan)


def cddf(h, dx):
    """log f(N) = log d2n / dN dX, in 0.25 dex bins."""
    return per_path(h, dx, 'logN', LOGN_EDGES, 5)


def above(h, dx, key, edges):
    """log10 dn/dX above each lower bin edge."""
    c = np.cumsum(h[key][..., ::-1], -1)[..., ::-1]
    with np.errstate(divide='ignore', invalid='ignore'):
        return edges[:-1], np.where(c > 0, np.log10(c / np.asarray(dx, float)[..., None]),
                                    np.nan)


def sat_frac(h, dx, group=5):
    """Fraction of the systems in each log N_a bin flagged saturated."""
    x, c, _ = _grouped(h['Na'], LOGN_EDGES, group)
    s = _grouped(h['Na_sat'], LOGN_EDGES, group)[1]
    with np.errstate(divide='ignore', invalid='ignore'):
        return x, np.where(c > 0, s / c, np.nan)


def mean_profile(h, k):
    """Mean N_a(v) / N_a of the systems in PROFILE_BINS bin k."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return obs.PROFILE_V, h['prof'][..., k, :] / h['nprof'][..., k, None]


def median_b(h, dx):
    """Median b in each log N bin, from the per-unit b-N histograms; NaN below 5 lines."""
    cum = np.cumsum(h['bN'], -1)
    tot = cum[..., -1]
    k = np.argmax(cum >= 0.5 * tot[..., None], axis=-1)
    x = 0.5 * (BN_EDGES[1:] + BN_EDGES[:-1])
    return x, np.where(tot >= 5, B_EDGES[k] + 0.5, np.nan)


NA_LABEL = r'$\log N_a$ [cm$^{-2}$]'
W_LABEL = r'$\log W_r$ [mÅ]'

# name -> (curve, x label, y label, log y, x range)
STATS = {
    'cddf': (cddf, r'$\log N_{\rm HI}$ [cm$^{-2}$]',
             r'$\log f(N_{\rm HI}, X)$', False, (12.0, 17.0)),
    'flux_pdf': (lambda h, dx: _density(h['flux'], FLUX_EDGES, 2),
                 'normalised flux', 'PDF', True, (-0.1, 1.2)),
    'b_pdf': (lambda h, dx: _density(h['b'], B_EDGES, 5),
              r'$b$ [km s$^{-1}$]', 'PDF', False, (0.0, 120.0)),
    'b_cdf': (lambda h, dx: _cdf(h['b'], B_EDGES),
              r'$b$ [km s$^{-1}$]', 'CDF', False, (0.0, 120.0)),
    'b_vs_logN': (median_b, r'$\log N_{\rm HI}$', r'median $b$ [km s$^{-1}$]', False,
                  (12.5, 15.5)),
    'logN_pdf': (lambda h, dx: _density(h['logN'], LOGN_EDGES, 2),
                 r'$\log N_{\rm HI}$', 'PDF', False, (12.0, 16.5)),
    'logN_cdf': (lambda h, dx: _cdf(h['logN'], LOGN_EDGES),
                 r'$\log N_{\rm HI}$', 'CDF', False, (12.0, 16.5)),
    'flux_cdf': (lambda h, dx: _cdf(h['flux'], FLUX_EDGES),
                 'normalised flux', 'CDF', False, (-0.1, 1.2)),
    'aod_cddf': (lambda h, dx: per_path(h, h['dx_sys'], 'Na', LOGN_EDGES, 5),
                 NA_LABEL, r'$\log f(N_a, X)$, systems', False, (12.0, 15.5)),
    'sat_frac': (sat_frac, NA_LABEL, 'fraction saturated', False, (12.0, 15.5)),
    'ew_dist': (lambda h, dx: per_path(h, h['dx_sys'], 'ew', LOGW_EDGES, 2),
                W_LABEL, r'$\log\ d^2n / dW_r\, dX$ [mÅ$^{-1}$]', False, (0.8, 3.2)),
    'ew_cum': (lambda h, dx: above(h, h['dx_sys'], 'ew', LOGW_EDGES),
               W_LABEL, r'$\log\ dn / dX\ (> W_r)$', False, (0.8, 3.2)),
    'dv90_pdf': (lambda h, dx: _density(h['dv90'], DV90_EDGES, 1),
                 r'$\Delta v_{90}$ [km s$^{-1}$]', 'PDF', False, (0.0, 300.0)),
}
for _k, ((_lo, _hi), _key) in enumerate(zip(obs.PROFILE_BINS, PROFILE_KEYS)):
    STATS[f'na_prof_{_key}'] = (lambda h, dx, k=_k: mean_profile(h, k),
                                r'$v$ [km s$^{-1}$]',
                                rf'$N_a(v)/N_a$ [km$^{{-1}}$ s], $\log N_a$ {_lo:g}-{_hi:g}',
                                False, (-150.0, 150.0))
PANEL = ['cddf', 'flux_pdf', 'b_pdf']
PANELS = {'panel': PANEL,
          'aod_panel': ['aod_cddf', 'sat_frac', 'dv90_pdf'],
          'ew_panel': ['ew_dist', 'ew_cum'],
          'profiles_panel': [f'na_prof_{k}' for k in PROFILE_KEYS]}

# One sightline holds too few lines or systems for the panel binning: --obs-style
# sightlines puts these on coarser bins and draws a sightline's values as dots.
SPARSE = {
    'cddf': lambda h, dx: per_path(h, dx, 'logN', LOGN_EDGES, 10),
    'logN_pdf': lambda h, dx: _density(h['logN'], LOGN_EDGES, 10),
    'b_pdf': lambda h, dx: _density(h['b'], B_EDGES, 10),
    'aod_cddf': lambda h, dx: per_path(h, h['dx_sys'], 'Na', LOGN_EDGES, 10),
    'sat_frac': lambda h, dx: sat_frac(h, dx, 10),
    'ew_dist': lambda h, dx: per_path(h, h['dx_sys'], 'ew', LOGW_EDGES, 3),
    'dv90_pdf': lambda h, dx: _density(h['dv90'], DV90_EDGES, 2),
}
DOTS = set(SPARSE) | {'b_vs_logN'}


def curves(units, idx, coarse=False):
    h = {k: units[k][idx].sum(axis=0) for k in HIST_KEYS}
    dx = units['dx'][idx].sum()
    return {s: (SPARSE[s] if coarse and s in SPARSE else spec[0])(h, dx)
            for s, spec in STATS.items()}


def to_plot(name, y):
    """The plotted quantity, in which cosmic-variance offsets add: log10 on log axes."""
    if not STATS[name][3]:
        return y
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(y > 0, np.log10(y), np.nan)


def from_plot(name, y):
    return 10.0 ** y if STATS[name][3] else y


def evaluate(units, central, draws, shifts=None):
    """Central curves over the `central` units and LEVELS bands over the `draws`.
    `shifts`, per statistic one CV box offset per draw, is added to each draw."""
    samples = [curves(units, idx) for idx in draws]
    band = {lev: {} for lev in LEVELS}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for s in STATS:
            v = np.array([c[s][1] for c in samples])
            if shifts is not None:
                v = from_plot(s, to_plot(s, v) + shifts[s])
            for lev, q in LEVELS.items():
                band[lev][s] = np.nanpercentile(v, q, axis=0)
    unit, logN, b = units['lines']
    sel = np.isin(unit, central)
    systems = units['systems']
    sel_sys = np.isin(systems['unit'], central)
    return {'centre': curves(units, central), 'band': band, 'n': len(central),
            'bN': (logN[sel], b[sel]), 'sys': {k: v[sel_sys] for k, v in systems.items()}}


def spread(units, idx):
    """The median and LEVELS bands of single units' curves (sparse statistics on coarse
    bins): how much one sightline scatters, where evaluate gives a survey's."""
    single = [curves(units, [i], coarse=True) for i in idx]
    out = {'centre': {}, 'band': {lev: {} for lev in LEVELS}, 'n': len(idx), 'single': single}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for s in STATS:
            v = np.array([c[s][1] for c in single])
            out['centre'][s] = (single[0][s][0], np.nanmedian(v, axis=0))
            for lev, q in LEVELS.items():
                out['band'][lev][s] = np.nanpercentile(v, q, axis=0)
    return out


def cv_summary(box_curves, box_var=None):
    """Per statistic, in the plotted quantity: the mean over boxes, sigma_box (std over boxes),
    sigma (sigma_box with the mean of box_var, each box curve's sampling variance, removed in
    quadrature) and each box's offset from the mean, scaled by sigma / sigma_box."""
    out = {'n': len(box_curves), 'x': {}, 'mean': {}, 'shift': {}, 'sigma': {}, 'sigma_box': {}}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for s in STATS:
            y = np.array([to_plot(s, c[s][1]) for c in box_curves])
            box = np.nanstd(y, axis=0, ddof=1)
            samp = np.nanmean([v[s] for v in box_var], axis=0) if box_var else 0.0
            sigma = np.sqrt(np.clip(box ** 2 - samp, 0.0, None))
            out['x'][s] = box_curves[0][s][0]
            out['mean'][s] = np.nanmean(y, axis=0)
            out['shift'][s] = (y - out['mean'][s]) * np.divide(
                sigma, box, out=np.zeros_like(box), where=box > 0)
            out['sigma'][s] = sigma
            out['sigma_box'][s] = box
    return out


def sampling_var(units, rng, n=N_DRAWS):
    """Per statistic, the variance of the curve over all mocks from which mocks it holds: a
    bootstrap of the mocks within each template, times m / (m - 1) for m per template.
    Resampling the whole pool keeps the curve at its own line counts, so sparse bins on log
    axes come out right where one-survey draws would overstate them."""
    names = units['names']
    groups = [np.flatnonzero(names == t) for t in np.unique(names)]
    m = names.size / len(groups)
    assert m > 1, 'one mock per template: no sampling variance to measure'
    v = [curves(units, np.concatenate([rng.choice(g, size=g.size) for g in groups]))
         for _ in range(n)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return {s: np.nanvar([to_plot(s, c[s][1]) for c in v], axis=0, ddof=1) * m / (m - 1)
                for s in STATS}


def mock_draws(names, rng, n=N_DRAWS):
    """All mocks, and one-survey draws of one mock per template."""
    groups = [np.flatnonzero(names == t) for t in np.unique(names)]
    return np.arange(names.size), [np.array([rng.choice(g) for g in groups]) for _ in range(n)]


def bootstrap_draws(names, keep, rng, n=N_DRAWS):
    central = np.flatnonzero(np.isin(names, list(keep)))
    return central, [rng.choice(central, size=central.size) for _ in range(n)]


def snr_bin(rung, snr_resel):
    """Observed sightlines matching a fixed rung: S/N per resel between the geometric
    midpoints to the neighbouring rungs."""
    levels = [float(r) for r in RUNGS if r != 'data']
    i = levels.index(float(rung))
    lo = np.sqrt(levels[i - 1] * levels[i]) if i > 0 else 0.0
    hi = np.sqrt(levels[i] * levels[i + 1]) if i + 1 < len(levels) else np.inf
    return (snr_resel >= lo) & (snr_resel < hi)


def hpd_levels(h, fracs=(0.95, 0.68)):
    """Histogram heights above which the densest cells hold each fraction of the counts."""
    s = np.sort(h.ravel())[::-1]
    c = np.cumsum(s) / max(s.sum(), 1)
    return [s[min(np.searchsorted(c, f), s.size - 1)] for f in fracs]


def in_ranges(z, ranges):
    return any(lo <= z <= hi for lo, hi in ranges)


def template_ranges(templates, cos_list, z_max):
    """Usable forest redshift intervals per sightline, the same ones the masks use."""
    meta = obs.load_cos_list(cos_list)
    out = {}
    for t in templates:
        r = forest_ranges(meta[t['name']]) if t['name'] in meta else []
        out[t['name']] = [(lo, min(hi, z_max)) for lo, hi in r if lo < z_max]
        if not out[t['name']]:
            print(f"warning: {t['name']} has no cos.list windows; it adds no path")
    return out


def match_fit(sys_unit, lam_lo, lam_hi, comp_unit, comp_lam, comp_logN):
    """Per system: how many fitted H I components have their Lyman-alpha inside it, and log10
    of their summed column (NaN with none)."""
    key = np.asarray(comp_unit, float) * 1e4 + np.asarray(comp_lam, float)
    order = np.argsort(key)
    key = key[order]
    cum = np.concatenate(([0.0], np.cumsum(10.0 ** np.asarray(comp_logN, float)[order])))
    u = np.asarray(sys_unit, float) * 1e4
    lo = np.searchsorted(key, u + np.asarray(lam_lo, float), 'left')
    hi = np.searchsorted(key, u + np.asarray(lam_hi, float), 'right')
    with np.errstate(divide='ignore', invalid='ignore'):
        return (hi - lo).astype(float), np.where(hi > lo, np.log10(cum[hi] - cum[lo]), np.nan)


def system_arrays(unit, recs, comps):
    """SYS_KEYS per system from records with the system_properties fields; `comps` is
    (unit, Lyman-alpha wavelength, log N) of every H I component of that side's own fit."""
    def get(k):
        return np.array([float(r[k]) for r in recs])
    ncomp, logNvp = match_fit(unit, get('lam_lo'), get('lam_hi'), *comps)
    with np.errstate(divide='ignore', invalid='ignore'):
        logW = np.log10(get('ew'))
    return {'unit': np.asarray(unit, float), 'logNa': get('logNa'), 'logW': logW,
            'dv90': get('dv90'), 'saturated': get('saturated'), 'logNvp': logNvp,
            'ncomp': ncomp}


def observed_units(templates, ranges, dx, dx_sys, b_logn_min):
    names = [t['name'] for t in templates]
    fits = [str(t['fit']) for t in templates]
    unit, z, b, logN = [], [], [], []
    comps = ([], [], [])
    for r in vp.catalogue(fits):
        if r['ion_key'] != 'HI' or r['b'] <= 0:
            continue
        for c, v in zip(comps, (names.index(r['sightline']), obs.LYA * (1 + r['z']),
                                r['logN'])):
            c.append(v)
        if r['b_err'] > MAX_B_ERR or r['logN_err'] > MAX_LOGN_ERR:
            continue
        if not in_ranges(r['z'], ranges[r['sightline']]):
            continue
        unit.append(names.index(r['sightline']))
        z.append(r['z'])
        b.append(r['b'])
        logN.append(r['logN'])
    flux = [np.histogram(t['flux'][t['good']], FLUX_EDGES)[0] for t in templates]

    recs, sys_unit, nprof, prof, ew_sum, n_abs = [], [], [], [], [], []
    for i, t in enumerate(templates):
        found = measure_systems(t['wave'], t['flux'], t['err'], t['clean'])
        recs += found
        sys_unit += [i] * len(found)
        n_p, s_p = obs.profile_sums(found)
        nprof.append(n_p)
        prof.append(s_p)
        ew, _ = obs.equivalent_widths(t['wave'], t['flux'], t['err'], t['good'])
        ew_sum.append(ew.sum())
        n_abs.append(ew.size)
    systems = {**system_arrays(sys_unit, recs, comps), 'nprof': nprof, 'prof': prof,
               'dx_sys': [dx_sys[n] for n in names]}
    units = build_units(names, unit, z, b, logN, flux, [dx[n] for n in names], b_logn_min,
                        systems)
    units['quick'] = {'ew_sum': np.array(ew_sum), 'n_absorbers': np.array(n_abs, float)}
    return units


def mock_systems(sightlines_path, index, comps, n, dx_sys, names):
    """The systems sim_mock_lines wrote next to `sightlines_path`, or None without them."""
    path = Path(str(sightlines_path).replace('mock_sightlines_', 'mock_systems_'))
    prof_path = Path(str(sightlines_path).replace('mock_sightlines_', 'mock_profiles_'))
    if not (path.exists() and prof_path.exists()):
        print(f'no systems: {path}')
        return None
    with open(path) as fh:
        recs = list(csv.DictReader(fh))
    nprof = np.zeros((n, len(PROFILE_KEYS)))
    prof = np.zeros((n, len(PROFILE_KEYS), obs.PROFILE_V.size))
    with open(prof_path) as fh:
        for r in csv.DictReader(fh):
            i = index[r['mock']]
            for k, key in enumerate(PROFILE_KEYS):
                nprof[i, k] = float(r[f'n_{key}'])
                prof[i, k] = np.array(r[f'prof_{key}'].split(), dtype=float)
    unit = [index[r['mock']] for r in recs]
    return {**system_arrays(unit, recs, comps), 'nprof': nprof, 'prof': prof,
            'dx_sys': [dx_sys[t] for t in names]}


def mock_units(lines_path, sightlines_path, ranges, dx, dx_sys, b_logn_min):
    with open(sightlines_path) as fh:
        sl = list(csv.DictReader(fh))
    if sl and 'flux_counts' not in sl[0]:
        raise SystemExit(f'{sightlines_path} predates the flux histograms; rerun sim_mock_lines')
    index = {r['mock']: i for i, r in enumerate(sl)}
    names = [r['template'] for r in sl]
    unit, z, b, logN = [], [], [], []
    comps = ([], [], [])
    with open(lines_path) as fh:
        for r in csv.DictReader(fh):
            if r['ion_key'] != 'HI' or float(r['b']) <= 0:
                continue
            for c, v in zip(comps, (index[r['mock']], obs.LYA * (1 + float(r['z'])),
                                    float(r['logN']))):
                c.append(v)
            if float(r['b_err']) > MAX_B_ERR or float(r['logN_err']) > MAX_LOGN_ERR:
                continue
            if not in_ranges(float(r['z']), ranges[r['template']]):
                continue
            unit.append(index[r['mock']])
            z.append(float(r['z']))
            b.append(float(r['b']))
            logN.append(float(r['logN']))
    flux = [np.array(r['flux_counts'].split(), dtype=float) for r in sl]
    systems = mock_systems(sightlines_path, index, comps, len(sl), dx_sys, names)
    units = build_units(names, unit, z, b, logN, flux, [dx[n] for n in names], b_logn_min,
                        systems)
    units['quick'] = {k: np.array([float(r[k]) for r in sl]) for k in ('ew_sum', 'n_absorbers')}
    return units


def load_cv(root, suite, sub, ranges, dx, dx_sys, b_logn_min, rng):
    """cv_summary per rung over the CV boxes with mocks; rungs with fewer than two left out."""
    boxes = sorted((Path(root) / suite / 'CV').glob('CV_*'), key=lambda d: int(d.name[3:]))
    boxes = [d for d in boxes if d.name not in CV_SKIP.get(suite, ())]
    out = {}
    for rung in RUNGS:
        found, var = [], []
        for d in boxes:
            lines = d / sub / f'mock_lines_snr-{rung}.csv'
            sightlines = d / sub / f'mock_sightlines_snr-{rung}.csv'
            if lines.exists() and sightlines.exists():
                u = mock_units(lines, sightlines, ranges, dx, dx_sys, b_logn_min)
                found.append(curves(u, np.arange(u['names'].size)))
                var.append(sampling_var(u, rng))
        if len(found) >= 2:
            out[rung] = cv_summary(found, var)
    print(f'{suite} {sub or "raw"}: CV boxes per rung: ' +
          ', '.join(f'{r} {out[r]["n"] if r in out else 0}' for r in RUNGS))
    print('  sigma_CV / std over boxes (1: all cosmic variance, 0: all sightline sampling), '
          'median over bins:')
    for rung, c in out.items():
        cells = []
        for s in (*PANEL, 'b_vs_logN'):
            x, xlim = c['x'][s], STATS[s][4]
            with np.errstate(divide='ignore', invalid='ignore'):
                r = c['sigma'][s] / c['sigma_box'][s]
            r = r[(x >= xlim[0]) & (x <= xlim[1]) & np.isfinite(r)]
            cells.append(f'{s} {np.median(r):.2f}' if r.size else f'{s} -')
        print(f'    {rung:4s} ' + '  '.join(cells))
    return out


def load_mocks(root, sub, ranges, dx, dx_sys, b_logn_min, rng, mix_cv=True, per_mock=False):
    """Per (suite, model, rung) the evaluated curves and bands; with per_mock the scatter of
    single mocks (spread) and no CV."""
    mocks, cv = {}, {}
    for suite in SUITES:
        cv[suite] = {} if per_mock else load_cv(root, suite, sub, ranges, dx, dx_sys,
                                                 b_logn_min, rng)
        for sim in SIMS:
            base = Path(root) / suite / sim / sub
            for rung in RUNGS:
                lines = base / f'mock_lines_snr-{rung}.csv'
                sightlines = base / f'mock_sightlines_snr-{rung}.csv'
                if not (lines.exists() and sightlines.exists()):
                    print(f'missing: {lines}')
                    continue
                units = mock_units(lines, sightlines, ranges, dx, dx_sys, b_logn_min)
                if per_mock:
                    mocks[(suite, sim, rung)] = {**spread(units, np.arange(units['names'].size)),
                                                 'units': units}
                    continue
                central, draws = mock_draws(units['names'], rng)
                c = cv[suite].get(rung)
                shifts = None
                if c and mix_cv:
                    pick = rng.integers(c['n'], size=len(draws))
                    shifts = {s: c['shift'][s][pick] for s in STATS}
                mocks[(suite, sim, rung)] = {**evaluate(units, central, draws, shifts),
                                             'units': units}
    return mocks, cv


def paired(mocks, suite, rung, rng, n=N_DRAWS):
    """Per pair of models (a, b) and statistic: x, b - a over all mocks, and the LEVELS
    bands of b - a over one-survey draws shared by both, in the plotted quantity."""
    have = [s for s in SIMS if (suite, s, rung) in mocks]
    if len(have) < 2:
        return {}
    units = {s: mocks[(suite, s, rung)]['units'] for s in have}
    names = units[have[0]]['names']
    assert all(np.array_equal(u['names'], names) for u in units.values()), \
        f'{suite} {rung}: mock order differs between models'
    central, draws = mock_draws(names, rng, n)

    def plotted(u, idx):
        return {s: (x, to_plot(s, y)) for s, (x, y) in curves(u, idx).items()}

    cen = {s: plotted(units[s], central) for s in have}
    smp = {s: [plotted(units[s], d) for d in draws] for s in have}
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for i, a in enumerate(have):
            for b in have[i + 1:]:
                out[(a, b)] = {}
                for s in STATS:
                    x, ya = cen[a][s]
                    d = np.array([pb[s][1] - pa[s][1] for pa, pb in zip(smp[a], smp[b])])
                    out[(a, b)][s] = (x, cen[b][s][1] - ya,
                                      {lev: np.nanpercentile(d, q, axis=0)
                                       for lev, q in LEVELS.items()})
    return out


def noise_label(rung):
    return 'observed errors' if rung == 'data' else f'S/N {rung} per resel'


def title(ax, suite, rung, observed, mocks, sim=None):
    n_mock = next((m['n'] for (su, s, r), m in mocks.items()
                   if su == suite and r == rung and sim in (None, s)), 0)
    head = suite if sim is None else f'{suite} {sim}'
    ax.set_title(f'{head}: {noise_label(rung)}\n{observed[rung]["n"]} observed / '
                 f'{n_mock} mock sightlines', fontsize=8)


def style(ax, name, first_col=True, last_row=True):
    _, xlab, ylab, logy, xlim = STATS[name]
    ax.set_xlim(*xlim)
    if logy:
        ax.set_yscale('log')
    if name.endswith('_cdf'):
        ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.2, lw=0.5)
    if first_col:
        ax.set_ylabel(ylab)
    if last_row:
        ax.set_xlabel(xlab)


def draw_sightlines(ax, name, rung, observed):
    """Every observed sightline on its own, S/N-matched ones black and the rest light grey,
    with the pooled S/N-matched curve dashed."""
    inbin = observed[rung]['idx']
    single = observed['data']['single']
    for grey in (True, False):
        for i, c in enumerate(single):
            if (i in inbin) == grey:
                continue
            colour, z = ('0.75', 2) if grey else ('k', 3)
            if name in DOTS:
                ax.plot(*c[name], '.', color=colour, ms=2.5, alpha=0.7, zorder=z)
            else:
                ax.plot(*c[name], color=colour, lw=0.6, alpha=0.4, zorder=z)
    if observed[rung]['n']:
        ax.plot(*observed[rung]['centre'][name], color='k', lw=1.0, ls='--', zorder=4)


def draw_observed(ax, name, rung, observed, level):
    if 'single' in observed['data']:
        draw_sightlines(ax, name, rung, observed)
        return
    if rung != 'data':
        ax.plot(*observed['data']['centre'][name], color='0.35', lw=1.0, ls='--')
    if not observed[rung]['n']:
        return
    x, y = observed[rung]['centre'][name]
    lo, hi = observed[rung]['band'][level][name]
    ax.fill_between(x, lo, hi, color='0.55', alpha=0.25, lw=0)
    ax.plot(x, y, color='k', lw=1.8)


def draw_cv(ax, name, c, k):
    x, m, s = c['x'][name], c['mean'][name], c['sigma'][name]
    ax.fill_between(x, from_plot(name, m - k * s), from_plot(name, m + k * s),
                    facecolor='none', edgecolor=CV_COLOUR, hatch='////', lw=0)
    ax.plot(x, from_plot(name, m), color=CV_COLOUR, lw=1.2, ls=':')


def shade_saturated(ax, suite, rung, mocks, observed):
    """Grey behind the log N_a bins where most systems are saturated, so N_a is a lower limit
    there; from the observation, or EX_0 where no observed sightline is S/N-matched."""
    ref = observed[rung] if observed[rung]['n'] else mocks.get((suite, 'EX_0', rung))
    if ref is None:
        return
    x, f = ref['centre']['sat_frac']
    half = 0.5 * (x[1] - x[0])
    for xi in x[np.nan_to_num(f) > 0.5]:
        ax.axvspan(xi - half, xi + half, color='0.9', lw=0, zorder=0)


def draw_stat(ax, name, suite, rung, mocks, observed, level, cv_band=None):
    if name == 'aod_cddf':
        shade_saturated(ax, suite, rung, mocks, observed)
    for sim in SIMS:
        r = mocks.get((suite, sim, rung))
        if r is None:
            continue
        x, y = r['centre'][name]
        lo, hi = r['band'][level][name]
        ax.fill_between(x, lo, hi, color=COLOURS[sim], alpha=0.18, lw=0)
        ax.plot(x, y, color=COLOURS[sim], lw=1.5)
    if cv_band and rung in cv_band:
        draw_cv(ax, name, cv_band[rung], N_SIGMA[level])
    draw_observed(ax, name, rung, observed, level)


def draw_compare(ax, name, suite, sim, rung, mocks, raw, observed, level):
    for m, ls in ((raw, '-'), (mocks, '--')):
        r = m.get((suite, sim, rung))
        if r is not None:
            x, y = r['centre'][name]
            ax.fill_between(x, *r['band'][level][name], color=COLOURS[sim], alpha=0.12, lw=0)
            ax.plot(x, y, color=COLOURS[sim], lw=1.5, ls=ls)
    draw_observed(ax, name, rung, observed, level)


def draw_cloud(ax, mock_xy, obs_xy, colour, xedges, yedges):
    """Mock points with their 68/95% contours, observed points on top."""
    if mock_xy is not None:
        x, y = (np.asarray(v, float) for v in mock_xy)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        if x.size:
            h = np.histogram2d(x, y, [xedges, yedges])[0]
            ax.plot(x, y, '.', color=colour, ms=1.0, alpha=0.15, rasterized=True)
            l95, l68 = hpd_levels(h)
            if l68 > l95:
                ax.contour(0.5 * (xedges[1:] + xedges[:-1]), 0.5 * (yedges[1:] + yedges[:-1]),
                           h.T, levels=[l95, l68], colors=[colour], linewidths=(0.9, 1.6))
    if obs_xy is not None:
        ax.plot(*obs_xy, '.', color='k', ms=2.5)
    ax.set_xlim(xedges[0], xedges[-1])
    ax.set_ylim(yedges[0], yedges[-1])
    ax.grid(alpha=0.2, lw=0.5)


def draw_bn(ax, suite, sim, rung, mocks, observed):
    r = mocks.get((suite, sim, rung))
    draw_cloud(ax, r['bN'] if r else None,
               observed[rung]['bN'] if observed[rung]['n'] else None,
               COLOURS[sim], BN_LOGN, BN_B)


@lru_cache(maxsize=None)
def cog_curves(bs=(10.0, 20.0, 30.0, 50.0)):
    """Single-component Lyman-alpha curves of growth: log N, and log W_r [mA] per b."""
    logN = np.arange(12.0, 17.0 + 1e-9, 0.05)
    lam = voigt_fit.LYA + np.linspace(-8.0, 8.0, 32001)
    dlam = lam[1] - lam[0]
    return logN, {b: np.log10([1e3 * dlam * np.sum(1.0 - np.exp(-voigt_fit.voigt_tau(lam, 0.0, b, n)))
                               for n in logN]) for b in bs}


N_VP_LABEL = r'$\log N_{\rm VP}$, components summed over the system'
LOGNA_PLANE = np.arange(12.0, 15.5 + 1e-9, 0.1)
LOGNVP_PLANE = np.arange(12.0, 17.0 + 1e-9, 0.1)
LOGW_PLANE = np.arange(0.8, 3.2 + 1e-9, 0.05)
# name -> (x, y, x label, y label, x edges, y edges, overlay)
PLANES = {
    'cog_Na': ('logNa', 'logW', NA_LABEL, W_LABEL, LOGNA_PLANE, LOGW_PLANE, 'cog'),
    'cog_Nvp': ('logNvp', 'logW', N_VP_LABEL, W_LABEL, LOGNVP_PLANE, LOGW_PLANE, 'cog'),
    'Na_vs_Nvp': ('logNvp', 'logNa', N_VP_LABEL, NA_LABEL, LOGNVP_PLANE, LOGNA_PLANE,
                  'diagonal'),
    'ncomp_vs_Na': ('logNa', 'ncomp', NA_LABEL, 'fitted H I components', LOGNA_PLANE,
                    np.arange(-0.5, 12.5, 1.0), None),
    'W_vs_dv90': ('dv90', 'logW', r'$\Delta v_{90}$ [km s$^{-1}$]', W_LABEL,
                  np.arange(0.0, 300.0 + 1e-9, 5.0), LOGW_PLANE, None),
}
PLANE_NOTE = {'cog': 'dotted: single-line curves of growth, b = 10, 20, 30, 50 km/s '
                     '(bottom to top)',
              'diagonal': r'dotted: $N_a = N_{\rm VP}$'}


def draw_plane(ax, plane, suite, sim, rung, mocks, observed):
    xk, yk, _, _, xe, ye, overlay = PLANES[plane]
    r, o = mocks.get((suite, sim, rung)), observed[rung]
    draw_cloud(ax, (r['sys'][xk], r['sys'][yk]) if r else None,
               (o['sys'][xk], o['sys'][yk]) if o['n'] else None, COLOURS[sim], xe, ye)
    if overlay == 'cog':
        logN, w = cog_curves()
        for y in w.values():
            ax.plot(logN, y, color='0.4', lw=0.8, ls=':')
    elif overlay == 'diagonal':
        ax.plot(xe[[0, -1]], xe[[0, -1]], color='0.4', lw=0.8, ls=':')


def plot_planes(suite, mocks, observed, out):
    last = len(RUNGS) - 1
    for plane, (_, _, xlab, ylab, _, _, overlay) in PLANES.items():
        handles = [Line2D([], [], color=COLOURS[s], marker='.', lw=1.2,
                          label=f'{s} {SIMS[s]}: systems, 68/95%') for s in SIMS]
        handles.append(Line2D([], [], ls='', marker='.', color='k',
                              label='observed systems, S/N-matched'))
        if overlay:
            handles.append(Line2D([], [], color='0.4', lw=0.8, ls=':',
                                  label=PLANE_NOTE[overlay]))
        fig, axes = grid(len(SIMS), 3.2 * len(SIMS))
        for i, rung in enumerate(RUNGS):
            for j, sim in enumerate(SIMS):
                ax = axes[i, j]
                draw_plane(ax, plane, suite, sim, rung, mocks, observed)
                title(ax, suite, rung, observed, mocks, sim)
                if j == 0:
                    ax.set_ylabel(ylab)
                if i == last:
                    ax.set_xlabel(xlab)
        save(fig, out / 'planes' / f'{plane}_{suite}.png', handles, ncol=3)


def plot_quicklook(suite, mocks, observed, obs_units, out):
    """Per-sightline EW sum and absorber count per dX, from the mock_sightlines summaries:
    ECDFs per model and the observation, and each observed sightline against the mean of the
    mocks built on it."""
    last = len(RUNGS) - 1
    labels = {'ew_sum': r'$\sum W_r\, /\, \Delta X$ [mÅ]', 'n_absorbers': r'absorbers / $\Delta X$'}
    per_dx = {k: obs_units['quick'][k] / obs_units['dx'] for k in labels}
    fig, axes = grid(3, 12.0)
    for i, rung in enumerate(RUNGS):
        idx = sorted(observed[rung]['idx'])
        for j, key in enumerate(labels):
            ax = axes[i, j]
            for sim in SIMS:
                r = mocks.get((suite, sim, rung))
                if r is not None:
                    v = np.sort(r['units']['quick'][key] / r['units']['dx'])
                    ax.step(v, np.arange(1, v.size + 1) / v.size, where='post',
                            color=COLOURS[sim], lw=1.3)
            if idx:
                v = np.sort(per_dx[key][idx])
                ax.step(v, np.arange(1, v.size + 1) / v.size, where='post', color='k', lw=1.8)
            ax.set_xscale('log')
            ax.set_ylim(0.0, 1.0)
            ax.grid(alpha=0.2, lw=0.5)
            ax.set_title(f'{suite}: {noise_label(rung)}', fontsize=8)
            ax.set_ylabel('ECDF over sightlines')
            if i == last:
                ax.set_xlabel(labels[key])
        ax = axes[i, 2]
        names = obs_units['names']
        for sim in SIMS:
            r = mocks.get((suite, sim, rung))
            if r is None or not idx:
                continue
            u = r['units']
            v = u['quick']['ew_sum'] / u['dx']
            mean = np.array([v[u['names'] == names[k]].mean() for k in idx])
            ax.plot(per_dx['ew_sum'][idx], mean, '.', color=COLOURS[sim], ms=4)
        lim = ax.get_xlim() if idx else (1.0, 10.0)
        ax.plot(lim, lim, color='0.4', lw=0.8, ls=':')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.grid(alpha=0.2, lw=0.5)
        ax.set_title(f'{suite}: {noise_label(rung)}, paired by template', fontsize=8)
        ax.set_ylabel(r'mean of its mocks')
        if i == last:
            ax.set_xlabel(r'observed ' + labels['ew_sum'])
    handles = [Line2D([], [], color=COLOURS[s], lw=1.3, label=f'{s} {SIMS[s]}') for s in SIMS]
    handles += [Line2D([], [], color='k', lw=1.8, label='observed, S/N-matched'),
                Patch(color='0.9', label='quick look: unpadded absorber runs, no contamination '
                                         'mask; the observed side still holds metals and Lyb')]
    save(fig, out / f'ew_quicklook_{suite}.png', handles, ncol=3)


def band_note(cv, suite, level, separate=False, sightlines=False):
    lo, hi = LEVELS[level]
    have = cv.get(suite, {})
    if sightlines:
        what = 'scatter of single mocks'
    elif separate:
        what = 'survey only'
    elif have:
        n = '/'.join(sorted({str(c['n']) for c in have.values()}))
        what = f'survey + cosmic variance ({n} CV boxes)'
        missing = [r for r in RUNGS if r not in have]
        if missing:
            what += f'; survey only at {", ".join(missing)}'
    else:
        what = 'survey only (no CV mocks)'
    return f'shaded: {what}, {lo:g}-{hi:g}%'


def cv_handles(cv, suite, level):
    n = '/'.join(sorted({str(c['n']) for c in cv.get(suite, {}).values()}))
    return [Line2D([], [], color=CV_COLOUR, lw=1.2, ls=':', label=f'CV mean, {n} boxes'),
            Patch(facecolor='none', edgecolor=CV_COLOUR, hatch='////',
                  label=rf'hatched: CV mean $\pm{N_SIGMA[level]}\sigma_{{\rm CV}}$, '
                        'sightline sampling removed')]


def stat_handles(note=None, extra=(), sightlines=False):
    suffix = ', median mock' if sightlines else ''
    h = [Line2D([], [], color=COLOURS[s], lw=1.5, label=f'{s} {SIMS[s]}{suffix}') for s in SIMS]
    if sightlines:
        h += [Line2D([], [], color='k', lw=0.6, marker='.', ms=4,
                     label='observed sightlines, S/N-matched'),
              Line2D([], [], color='0.75', lw=0.6, marker='.', ms=4,
                     label='other observed sightlines'),
              Line2D([], [], color='k', lw=1.0, ls='--', label='observed, S/N-matched, pooled')]
    else:
        h += [Line2D([], [], color='k', lw=1.8, label='observed, S/N-matched'),
              Line2D([], [], color='0.35', lw=1.0, ls='--', label='observed, all')]
    if note:
        h.append(Patch(color='0.6', alpha=0.4, label=note))
    return h + list(extra)


def save(fig, path, handles=None, ncol=3):
    fig.tight_layout()
    if handles:
        # Above the figure, whatever its height; bbox_inches='tight' grows the canvas to fit.
        fig.legend(handles=handles, loc='lower center', ncol=ncol, fontsize=8, frameon=False,
                   bbox_to_anchor=(0.5, 1.0))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved {path}')


def grid(ncols, width):
    return plt.subplots(len(RUNGS), ncols, figsize=(width, 2.5 * len(RUNGS)), squeeze=False)


def plot_suite(suite, mocks, raw, observed, out, sub, cv, level, separate=False,
               sightlines=False):
    """The band figures at one LEVELS width; the b-N plane and the system planes, which have
    no band, only at 1 sigma and not with sightlines."""
    last = len(RUNGS) - 1
    note = band_note(cv, suite, level, separate, sightlines)
    with_bn = level == '1sigma' and not sightlines
    cv_band = cv.get(suite) if separate else None
    band_handles = stat_handles(note, cv_handles(cv, suite, level) if cv_band else (),
                                sightlines)

    for fname, panel in PANELS.items():
        fig, axes = grid(len(panel), 4.0 * len(panel))
        for i, rung in enumerate(RUNGS):
            for j, name in enumerate(panel):
                draw_stat(axes[i, j], name, suite, rung, mocks, observed, level, cv_band)
                title(axes[i, j], suite, rung, observed, mocks)
                style(axes[i, j], name, True, i == last)
        save(fig, out / f'{fname}_{suite}.png', band_handles)

    if with_bn:
        bn_handles = [Line2D([], [], color=COLOURS[s], marker='.', lw=1.2,
                             label=f'{s} {SIMS[s]}: lines, 68/95%') for s in SIMS]
        bn_handles.append(Line2D([], [], ls='', marker='.', color='k',
                                 label='observed lines, S/N-matched'))
        fig, axes = grid(len(SIMS), 3.2 * len(SIMS))
        for i, rung in enumerate(RUNGS):
            for j, sim in enumerate(SIMS):
                ax = axes[i, j]
                draw_bn(ax, suite, sim, rung, mocks, observed)
                title(ax, suite, rung, observed, mocks, sim)
                if j == 0:
                    ax.set_ylabel(r'$b$ [km s$^{-1}$]')
                if i == last:
                    ax.set_xlabel(r'$\log N_{\rm HI}$')
        save(fig, out / f'b_N_plane_{suite}.png', bn_handles, ncol=5)
        plot_planes(suite, mocks, observed, out)

    if raw:
        handles = [Line2D([], [], color='0.3', lw=1.5, label='raw'),
                   Line2D([], [], color='0.3', lw=1.5, ls='--', label=sub)]
        handles += stat_handles(note, (), sightlines)[len(SIMS):]
        for name in (n for panel in PANELS.values() for n in panel):
            fig, axes = grid(len(SIMS), 3.2 * len(SIMS))
            for i, rung in enumerate(RUNGS):
                for j, sim in enumerate(SIMS):
                    draw_compare(axes[i, j], name, suite, sim, rung, mocks, raw, observed, level)
                    title(axes[i, j], suite, rung, observed, mocks, sim)
                    style(axes[i, j], name, j == 0, i == last)
            save(fig, out / f'{sub}_vs_raw' / f'{name}_{suite}.png', handles, ncol=4)

    single = out / 'single'
    for rung in RUNGS:
        for name in STATS:
            fig, ax = plt.subplots(figsize=(5.0, 3.6))
            draw_stat(ax, name, suite, rung, mocks, observed, level, cv_band)
            title(ax, suite, rung, observed, mocks)
            style(ax, name)
            save(fig, single / name / f'{suite}_snr-{rung}.png', band_handles, ncol=2)
        if not with_bn:
            continue
        for sim in SIMS:
            fig, ax = plt.subplots(figsize=(5.0, 3.6))
            draw_bn(ax, suite, sim, rung, mocks, observed)
            title(ax, suite, rung, observed, mocks, sim)
            ax.set_xlabel(r'$\log N_{\rm HI}$')
            ax.set_ylabel(r'$b$ [km s$^{-1}$]')
            save(fig, single / 'b_N' / f'{suite}_{sim}_snr-{rung}.png')


def cv_ratio(mocks, cv, suite, rung, name):
    """(max - min over the EX models) / sigma_CV per bin, in the plotted quantity; NaN where
    sigma_CV is zero, i.e. not resolved above the sightline sampling."""
    c = cv.get(suite, {}).get(rung)
    ys = [to_plot(name, mocks[(suite, s, rung)]['centre'][name][1])
          for s in SIMS if (suite, s, rung) in mocks]
    if c is None or len(ys) < 2:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        ys = np.array(ys)
        sigma = np.where(c['sigma'][name] > 0, c['sigma'][name], np.nan)
        return c['x'][name], (np.nanmax(ys, axis=0) - np.nanmin(ys, axis=0)) / sigma


def plot_cv_ratio(suite, sets, out):
    """sets: (label, line style, mocks, cv) per mock flavour (uvb_match, raw)."""
    if not any(cv.get(suite) for _, _, _, cv in sets):
        print(f'{suite}: no CV mocks, no cv_vs_ex figure')
        return
    last = len(RUNGS) - 1
    fig, axes = grid(len(PANEL), 4.0 * len(PANEL))
    for i, rung in enumerate(RUNGS):
        for j, name in enumerate(PANEL):
            ax = axes[i, j]
            for _, ls, m, c in sets:
                r = cv_ratio(m, c, suite, rung, name)
                if r is not None:
                    ax.plot(*r, color='k', lw=1.3, ls=ls)
            ax.axhline(1.0, color='0.5', lw=0.8, ls=':')
            ax.set_title(f'{suite}: {noise_label(rung)}', fontsize=8)
            style(ax, name, j == 0, i == last)
            ax.set_yscale('log')
            if j == 0:
                ax.set_ylabel(r'EX range / $\sigma_{\rm CV}$')
    handles = [Line2D([], [], color='k', lw=1.3, ls=ls, label=label) for label, ls, _, _ in sets]
    handles.append(Line2D([], [], color='0.5', lw=0.8, ls=':',
                          label=r'range = $\sigma_{\rm CV}$ (CDDF and flux PDF in dex)'))
    save(fig, out / f'cv_vs_ex_{suite}.png', handles, ncol=3)


def frac_inside(x, y, lo, hi, xlim):
    """Fraction of the bins inside xlim, finite in y and the band, where y is in [lo, hi]."""
    ok = (x >= xlim[0]) & (x <= xlim[1]) & np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    n = int(ok.sum())
    return (float((ok & (y >= lo) & (y <= hi)).sum()) / n if n else np.nan), n


def overlap_rows(suite, label, mocks, cv):
    rows = []
    for rung in RUNGS:
        n_cv = cv.get(suite, {}).get(rung, {}).get('n', 0)
        for name, spec in STATS.items():
            for a in SIMS:
                ra = mocks.get((suite, a, rung))
                for b in SIMS:
                    rb = mocks.get((suite, b, rung))
                    if b == a or ra is None or rb is None:
                        continue
                    x, y = rb['centre'][name]
                    for lev in LEVELS:
                        f, n = frac_inside(x, y, *ra['band'][lev][name], spec[4])
                        rows.append({'mocks': label, 'rung': rung, 'statistic': name,
                                     'band': lev, 'band_of': a, 'curve_of': b,
                                     'frac_inside': round(f, 3), 'n_bins': n,
                                     'cv_boxes': n_cv})
    return rows


def plot_paired(suite, pairs, out, level, panel=PANEL, fname='paired'):
    """EX_k - EX_0 per rung with its paired band; a band clear of zero is a difference one
    survey of this field detects."""
    last = len(RUNGS) - 1
    fig, axes = grid(len(panel), 4.0 * len(panel))
    for i, rung in enumerate(RUNGS):
        for j, name in enumerate(panel):
            ax = axes[i, j]
            for (a, b), stats in pairs.get(rung, {}).items():
                if a != 'EX_0':
                    continue
                x, y, band = stats[name]
                ax.fill_between(x, *band[level], color=COLOURS[b], alpha=0.18, lw=0)
                ax.plot(x, y, color=COLOURS[b], lw=1.5)
            ax.axhline(0.0, color='k', lw=0.8)
            _, xlab, ylab, logy, xlim = STATS[name]
            ax.set_xlim(*xlim)
            ax.grid(alpha=0.2, lw=0.5)
            ax.set_title(f'{suite}: {noise_label(rung)}', fontsize=8)
            ax.set_ylabel(r'$\Delta$ ' + ('log ' if logy else '') + ylab)
            if i == last:
                ax.set_xlabel(xlab)
    lo, hi = LEVELS[level]
    handles = [Line2D([], [], color=COLOURS[s], lw=1.5, label=f'{s} {SIMS[s]} $-$ EX_0')
               for s in SIMS if s != 'EX_0']
    handles.append(Patch(color='0.6', alpha=0.4,
                         label=f'shaded: paired survey scatter, {lo:g}-{hi:g}%'))
    save(fig, out / f'{fname}_{suite}.png', handles, ncol=4)


def paired_rows(label, pairs):
    """pairs: per rung, the output of paired()."""
    rows = []
    for rung, by_pair in pairs.items():
        for (a, b), stats in by_pair.items():
            for name, (x, _, band) in stats.items():
                for lev, (lo, hi) in band.items():
                    f, n = frac_inside(x, np.zeros_like(x), lo, hi, STATS[name][4])
                    rows.append({'mocks': label, 'rung': rung, 'statistic': name, 'band': lev,
                                 'pair': f'{b} - {a}', 'frac_zero_excluded': round(1.0 - f, 3),
                                 'n_bins': n})
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'  saved {path}')


def write_paired(path, rows, suite):
    if not rows:
        return
    write_csv(path, rows)
    print(f'  {suite} {rows[0]["mocks"]}, observed errors: fraction of bins whose paired band '
          'excludes zero, 1 sigma / 2 sigma')
    for name in PANEL:
        got = {}
        for r in rows:
            if r['rung'] == 'data' and r['statistic'] == name:
                got.setdefault(r['pair'], {})[r['band']] = r['frac_zero_excluded']
        print(f'    {name:9s} ' + '  '.join(f"{p} {v['1sigma']:.2f}/{v['2sigma']:.2f}"
                                           for p, v in got.items()))


def write_overlap(path, rows, suite):
    if not rows:
        return
    write_csv(path, rows)
    first = rows[0]['mocks']
    print(f'  {suite} {first}, observed errors, 1 sigma: fraction of bins inside the band of')
    for name in PANEL:
        for a in SIMS:
            got = [f"{r['curve_of']} {r['frac_inside']:.2f}" for r in rows
                   if r['mocks'] == first and r['rung'] == 'data' and r['band'] == '1sigma'
                   and r['statistic'] == name and r['band_of'] == a]
            if got:
                print(f'    {name:9s} {a}: ' + '  '.join(got))


def self_test():
    rng = np.random.default_rng(0)

    h = unit_hist(np.array([0, 0, 1, 1, 1]), np.array([0.5, 1.5, 1.5, 9.0, 1.2]),
                  np.array([0.0, 1.0, 2.0]), 2)
    assert h.tolist() == [[1, 1], [0, 2]], h

    # Ten lines in one 0.25 dex bin over dX = 2.
    u = build_units(['a'], np.zeros(10), np.zeros(10), np.full(10, 25.0), np.full(10, 13.6),
                    [np.zeros(FLUX_EDGES.size - 1)], [2.0], 13.2)
    x, f = cddf({k: u[k][0] for k in HIST_KEYS}, 2.0)
    k = np.argmin(np.abs(x - 13.625))
    assert abs(10 ** f[k] - 10 / ((10 ** 13.75 - 10 ** 13.5) * 2.0)) < 1e-6 * 10 ** f[k]
    assert np.isnan(f[0])

    # Medians from the histograms land within a bin of the true median; lines below the
    # b floor still count.
    u = build_units(['a'], np.zeros(5), np.zeros(5), np.array([10.0, 20.0, 30.0, 40.0, 50.0]),
                    np.full(5, 13.1), [np.zeros(FLUX_EDGES.size - 1)], [1.0], 13.2)
    x, m = median_b({k: u[k][0] for k in HIST_KEYS}, 1.0)
    assert abs(m[np.argmin(np.abs(x - 13.125))] - 30.0) <= 1.0, m
    assert np.isnan(m[0])

    # Lines below the b floor stay out of the b histograms but stay in the b-N plane.
    u = build_units(['a', 'b'], np.array([0, 0, 1]), np.zeros(3), np.array([20.0, 30.0, 40.0]),
                    np.array([12.5, 13.5, 13.5]), [np.zeros(FLUX_EDGES.size - 1)] * 2,
                    [1.0, 1.0], 13.2)
    assert u['b'].sum() == 2
    r = evaluate(u, np.array([0]), [np.array([0])])
    assert r['n'] == 1 and r['bN'][1].tolist() == [20.0, 30.0]

    # Every mock is central, and one-survey draws take exactly one mock per template.
    names = np.array(['p', 'q', 'p', 'q', 'r'])
    central, draws = mock_draws(names, rng, n=20)
    assert central.tolist() == [0, 1, 2, 3, 4]
    assert all(sorted(names[d]) == ['p', 'q', 'r'] for d in draws)

    # Rung bins meet at the geometric midpoints and cover every S/N once.
    s = np.array([5.0, 14.0, 14.2, 28.0, 30.0, 56.0, 57.0, 200.0])
    hits = np.array([snr_bin(r, s) for r in RUNGS[1:]])
    assert (hits.sum(axis=0) == 1).all() and hits[0].tolist()[:2] == [True, True]
    assert hits[3].tolist()[-2:] == [True, True]

    # Contour levels enclose at least the requested fractions, the inner one higher.
    h = np.array([[10.0, 5.0], [3.0, 2.0]])
    l95, l68 = hpd_levels(h)
    assert h[h >= l68].sum() >= 0.68 * h.sum() and h[h >= l95].sum() >= 0.95 * h.sum()
    assert l68 > l95

    # CDFs end at 1 and densities integrate to 1.
    counts = rng.integers(0, 10, size=FLUX_EDGES.size - 1).astype(float)
    assert abs(_cdf(counts, FLUX_EDGES)[1][-1] - 1.0) < 1e-12
    xx, d = _density(counts, FLUX_EDGES, 2)
    assert abs(np.sum(d * np.diff(FLUX_EDGES[::2])) - 1.0) < 1e-9

    # A zero CV offset leaves the survey band alone; a constant one moves it by that much,
    # multiplicatively on log axes.
    u = build_units(['p', 'q'], np.array([0, 1]), np.zeros(2), np.array([20.0, 30.0]),
                    np.full(2, 13.6), [np.arange(FLUX_EDGES.size - 1) + 1.0] * 2,
                    [1.0, 1.0], 13.2)
    both = np.array([0, 1])
    draws = [np.array([0]), np.array([1]), both]
    plain = evaluate(u, both, draws)
    zero = {s: np.zeros((len(draws), plain['centre'][s][1].size)) for s in STATS}
    same = evaluate(u, both, draws, zero)
    up = evaluate(u, both, draws, {s: v + 0.1 for s, v in zero.items()})
    for lev in LEVELS:
        for s in ('cddf', 'flux_pdf', 'b_cdf'):
            a = plain['band'][lev][s]
            assert np.allclose(same['band'][lev][s], a, equal_nan=True)
            want = a * 10 ** 0.1 if STATS[s][3] else a + 0.1
            assert np.allclose(up['band'][lev][s], want, equal_nan=True), s
    assert (plain['band']['2sigma']['cddf'][0] <= plain['band']['1sigma']['cddf'][0] + 1e-12)[
        np.isfinite(plain['band']['1sigma']['cddf'][0])].all()

    # Box offsets average to zero; sigma is the std over boxes, in dex on log axes.
    boxes = [{s: (np.arange(3.0), np.full(3, v)) for s in STATS} for v in (1.0, 2.0, 3.0)]
    c = cv_summary(boxes)
    assert c['n'] == 3 and np.allclose(c['shift']['cddf'][:, 0], [-1.0, 0.0, 1.0])
    assert np.allclose(c['mean']['cddf'], 2.0)
    assert np.allclose(c['mean']['flux_pdf'], np.mean(np.log10([1.0, 2.0, 3.0])))
    assert np.allclose(c['sigma']['cddf'], 1.0)
    assert np.allclose(c['sigma']['flux_pdf'], np.std(np.log10([1.0, 2.0, 3.0]), ddof=1))

    # Each box's own sampling variance comes out in quadrature and the offsets shrink to
    # match; where sampling explains all of the scatter, sigma and the offsets are zero.
    c = cv_summary(boxes, [{s: 0.75 for s in STATS}] * 3)
    assert np.allclose(c['sigma']['cddf'], 0.5) and np.allclose(c['sigma_box']['cddf'], 1.0)
    assert np.allclose(c['shift']['cddf'][:, 0], [-0.5, 0.0, 0.5])
    c = cv_summary(boxes, [{s: 2.0 for s in STATS}] * 3)
    assert np.allclose(c['sigma']['cddf'], 0.0) and np.allclose(c['shift']['cddf'], 0.0)

    # Two mocks of one template with 10 and 20 lines in one bin: their log CDDFs differ by
    # log10(2), so the pooled curve varies by log10(2)^2 / 4 (1.4% more from the log).
    u = build_units(['a', 'a'], np.repeat([0, 1], [10, 20]), np.zeros(30), np.full(30, 25.0),
                    np.full(30, 13.6), [np.ones(FLUX_EDGES.size - 1)] * 2, [1.0, 1.0], 13.2)
    v = sampling_var(u, rng, n=2000)['cddf']
    k = np.argmin(np.abs(cddf({h: u[h][0] for h in HIST_KEYS}, 1.0)[0] - 13.625))
    assert abs(v[k] / (np.log10(2.0) ** 2 / 4) - 1) < 0.15, v[k]

    # Overlap counts only bins in range and finite on both sides.
    f, n = frac_inside(np.arange(4.0), np.array([0.5, 2.0, np.nan, 0.5]), np.zeros(4),
                       np.ones(4), (0.0, 2.0))
    assert n == 2 and f == 0.5

    # Paired draws take the same mocks in both models: doubling every mock's lines gives
    # log10(2) in the CDDF in every draw, so the band collapses onto it; an identical model
    # gives zero, and only the first pair's band excludes zero.
    def model(scale):
        unit = np.repeat(np.arange(4), scale * (np.arange(4) + 1))
        return build_units(['p', 'q', 'p', 'q'], unit, np.zeros(unit.size),
                           np.full(unit.size, 25.0), np.full(unit.size, 13.6),
                           [np.ones(FLUX_EDGES.size - 1)] * 4, [1.0] * 4, 13.2)

    fake = {('S', s, 'data'): {'units': model(k)} for s, k in (('EX_0', 1), ('EX_1', 2),
                                                               ('EX_2', 1))}
    pairs = paired(fake, 'S', 'data', rng, n=20)
    x, y, band = pairs[('EX_0', 'EX_1')]['cddf']
    k = np.argmin(np.abs(x - 13.625))
    assert np.isclose(y[k], np.log10(2.0))
    assert np.allclose(band['1sigma'][:, k], np.log10(2.0)), band['1sigma'][:, k]
    assert np.allclose(np.nan_to_num(pairs[('EX_0', 'EX_2')]['cddf'][1]), 0.0)
    ex = {(r['pair'], r['band']): r['frac_zero_excluded']
          for r in paired_rows('t', {'data': pairs}) if r['statistic'] == 'cddf'}
    assert ex[('EX_1 - EX_0', '1sigma')] == 1.0 and ex[('EX_2 - EX_0', '2sigma')] == 0.0

    # Systems: f(N_a) is per clean path, the saturated fraction counts flagged systems, the
    # cumulative EW count only falls, and a profile is the mean over its bin's systems.
    prof = np.zeros((2, 3, obs.PROFILE_V.size))
    prof[:, 1] = [[2.0], [4.0]]
    systems = {'unit': [0, 0, 1], 'logNa': [13.6, 13.6, 13.6], 'logW': [2.0, 2.4, 1.5],
               'dv90': [40.0, 60.0, 50.0], 'saturated': [1, 0, 0], 'logNvp': [np.nan] * 3,
               'ncomp': [1, 1, 1], 'nprof': [[0, 2, 0], [0, 1, 0]],
               'prof': prof, 'dx_sys': [0.5, 1.0]}
    u = build_units(['a', 'b'], [], [], [], [], [np.zeros(FLUX_EDGES.size - 1)] * 2,
                    [1.0, 1.0], 13.2, systems)
    c = curves(u, np.array([0, 1]))
    x, f = c['aod_cddf']
    k = np.argmin(np.abs(x - 13.625))
    assert np.isclose(10 ** f[k], 3 / ((10 ** 13.75 - 10 ** 13.5) * 1.5))
    assert np.isclose(c['sat_frac'][1][k], 1 / 3)
    y = c['ew_cum'][1]
    assert np.all(np.diff(y[np.isfinite(y)]) <= 0) and np.isclose(10 ** y[0], 3 / 1.5)
    assert np.allclose(c[f'na_prof_{PROFILE_KEYS[1]}'][1], 2.0)
    assert np.isnan(c[f'na_prof_{PROFILE_KEYS[0]}'][1]).all()
    assert evaluate(u, np.array([1]), [np.array([1])])['sys']['logW'].tolist() == [1.5]

    # The fit matched into systems: components inside each window, per unit only.
    n, logn = match_fit([0, 0, 1], [1300.0, 1310.0, 1300.0], [1301.0, 1311.0, 1301.0],
                        [0, 0, 1, 1], [1300.5, 1300.7, 1305.0, 1300.2],
                        [13.0, 13.0, 14.0, 12.0])
    assert n.tolist() == [2, 0, 1] and np.isclose(logn[0], np.log10(2e13))
    assert np.isnan(logn[1]) and np.isclose(logn[2], 12.0)

    # Single-mock scatter: identical units give a band of zero width on their own curve, and
    # sparse statistics come on the coarse bins.
    u = build_units(['p', 'q'], [0, 1], [0, 0], [25.0, 25.0], [13.6, 13.6],
                    [np.ones(FLUX_EDGES.size - 1)] * 2, [1.0, 1.0], 13.2)
    sp = spread(u, np.arange(2))
    lo, hi = sp['band']['1sigma']['flux_pdf']
    assert np.allclose(lo, hi) and np.allclose(sp['centre']['flux_pdf'][1], lo)
    assert sp['centre']['cddf'][0].size == 10 and c['cddf'][0].size == 20

    # Curves of growth: linear for weak lines, W = 8.85e-21 N f lambda^2 A with lambda in A,
    # and wider lines grow more once saturated.
    logN, w = cog_curves()
    weak = 1e3 * 8.85e-21 * 10 ** logN[0] * obs.LYA_F * obs.LYA ** 2
    assert abs(10 ** w[30.0][0] / weak - 1) < 0.05, (10 ** w[30.0][0], weak)
    assert w[50.0][60] > w[10.0][60]

    print('ex_snr_plots self-test passed')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mock-root', default='output/obs/mock_lines')
    p.add_argument('--sub', default='uvb_match',
                   help="mock subdirectory, '' for raw tau; anything else is also drawn "
                        "against raw")
    p.add_argument('--templates', default='data/Obs/*_all.dat')
    p.add_argument('--cos-list', default='data/Obs/cos.list')
    p.add_argument('--z-max', type=float, default=Z_MAX, help='must match the mocks')
    p.add_argument('--b-logn-min', type=float, default=13.2,
                   help='log N floor for the b PDF and CDF')
    p.add_argument('--out', default='plots/obs/ex_snr')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--separate-cv', action='store_true',
                   help='survey-only model bands, CV scatter drawn as its own band')
    p.add_argument('--obs-style', choices=['pooled', 'sightlines'], default='pooled',
                   help='sightlines: every observed sightline on its own, against the scatter '
                        'of single mocks; band figures only')
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()

    if args.self_test:
        self_test()
        return 0

    rng = np.random.default_rng(args.seed)
    templates = load_templates(args.templates, args.cos_list, args.z_max)
    ranges = template_ranges(templates, args.cos_list, args.z_max)
    dx = {n: sum(absorption_distance(lo, hi) for lo, hi in r) for n, r in ranges.items()}
    names = np.array([t['name'] for t in templates])
    snr = np.array([t['snr_resel'] for t in templates])
    print(f'{len(templates)} observed sightlines, total dX = {sum(dx.values()):.2f} '
          f'at z <= {args.z_max}')
    dx_sys = {t['name']: float(np.sum((dx_dz(t['wave'] / obs.LYA - 1.0)
                                       * np.gradient(t['wave']) / obs.LYA)[t['clean']]))
              for t in templates}
    n_good = sum(t['good'].sum() for t in templates)
    print(f"systems: contamination mask keeps {sum(t['clean'].sum() for t in templates) / n_good:.1%}"
          f' of the usable pixels, dX = {sum(dx_sys.values()):.2f}')

    sightlines = args.obs_style == 'sightlines'
    obs_units = observed_units(templates, ranges, dx, dx_sys, args.b_logn_min)
    observed = {}
    for rung in RUNGS:
        keep = names if rung == 'data' else names[snr_bin(rung, snr)]
        idx = np.flatnonzero(np.isin(obs_units['names'], keep))
        if not keep.size:
            print(f'S/N {rung} per resel: no observed sightline in the bin; mocks only')
            observed[rung] = {'n': 0, 'idx': set()}
            continue
        if rung != 'data':
            print(f'S/N {rung} per resel: {", ".join(keep)}')
        observed[rung] = ({'centre': curves(obs_units, idx)} if sightlines else
                          evaluate(obs_units, *bootstrap_draws(obs_units['names'], keep, rng)))
        observed[rung].update(n=len(keep), idx=set(idx.tolist()))
    if sightlines:
        observed['data']['single'] = [curves(obs_units, [i], coarse=True)
                                      for i in range(obs_units['names'].size)]

    mix = not args.separate_cv
    mocks, cv = load_mocks(args.mock_root, args.sub, ranges, dx, dx_sys, args.b_logn_min, rng,
                           mix, sightlines)
    raw, raw_cv = (load_mocks(args.mock_root, '', ranges, dx, dx_sys, args.b_logn_min, rng,
                              mix, sightlines) if args.sub else ({}, {}))
    out = Path(args.out)
    for suite in SUITES:
        if not any(k[0] == suite for k in mocks):
            print(f'{suite}: no mocks, skipped')
            continue
        for level in LEVELS:
            plot_suite(suite, mocks, raw, observed, out if level == '1sigma' else out / level,
                       args.sub, cv, level, args.separate_cv, sightlines)
        if sightlines:
            continue
        plot_quicklook(suite, mocks, observed, obs_units, out)
        sets = [(args.sub or 'raw', '-', mocks, cv)]
        if raw:
            sets.append(('raw', '--', raw, raw_cv))
        plot_cv_ratio(suite, sets, out)
        write_overlap(out / f'overlap_{suite}.csv',
                      [r for label, _, m, c in sets for r in overlap_rows(suite, label, m, c)],
                      suite)
        pairs = {rung: paired(mocks, suite, rung, rng) for rung in RUNGS}
        for level in LEVELS:
            for fname, panel in PANELS.items():
                plot_paired(suite, pairs, out if level == '1sigma' else out / level, level,
                            panel, 'paired' if fname == 'panel' else f'paired_{fname}')
        write_paired(out / f'paired_{suite}.csv', paired_rows(args.sub or 'raw', pairs), suite)
    return 0


if __name__ == '__main__':
    sys.exit(main())
