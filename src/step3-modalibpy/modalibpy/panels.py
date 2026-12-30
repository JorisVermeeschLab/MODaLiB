from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.text import Text
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, NullLocator
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import precision_recall_curve, roc_curve

from . import analysis, plotting, stats
from .end_motifs import REFERENCE_GENOME_END_MOTIF_FREQS, cgnngc_ratios, uint8_motif_to_str
from .msi_motifs import excess_deletions, motif_label
from .plotting import BEST_COLOR, GROUP_COLORS, STAGE_COLORS, lighten


# Width of the figures in inches, for a printed width of 7.2 inches: 8 pt here is about 5 pt in print
WIDTH = 12.

DARK = '#1B1B3A'
RED = '#C8423C'
BLUE = '#3A6EA5'
GREEN = '#4C9A8E'
ORANGE = '#E07B39'
GREY = '#8A8A8A'
NAVY = '#1F4E79'

# Nucleosomes of the drawing in panel A of Figure 1
MAGENTA = '#A8459B'

# Base pairs per turn of the DNA helix: on nucleosomes [Hayes et al. PNAS 1990] and free in solution [Wang, PNAS 1979]
HELICAL_REPEAT = (10.2, 10.5)

BASE_COLORS = {'A': GREEN, 'C': BLUE, 'G': '#D4A017', 'T': RED}

NUCLEASE_FEATURE_LABELS = {
    'CGN/NCG ratio': 'CGN/NCG ratio',
    '(A/G)NN(C/T) ends': '(A/G)NN(C/T) ends',
    '(CG+TG)NN ends': '(CG+TG)NN ends',
    'CCNN ends': 'CCNN ends',
    'Jag index': 'Jag index',
    'Subnucleosomal (<150 bp)': 'Fragments < 150 bp',
    'Nucleosomal (150-189 bp)': 'Fragments 150-189 bp',
    'Oligonucleosomal (>=190 bp)': 'Fragments ≥ 190 bp',
    'CpG methylation': 'CpG methylation',
}


# Panel letter at a fixed distance (points) from the top left corner of the axes
def letter(ax, label: str, dx: float = 34, dy: float = 8) -> None:
    ax.annotate(
        label,
        xy=(0, 1),
        xycoords='axes fraction',
        xytext=(-dx, dy),
        textcoords='offset points',
        fontsize=15,
        fontweight='bold',
        va='bottom',
        ha='right',
        annotation_clip=False
    )


# Panel letter at a fixed distance (inches) from the top left corner of the axes
def _inch_letter(ax, label: str, left: float = 0.62, up: float = 0.12) -> None:
    box = ax.get_position()
    width, height = ax.figure.get_size_inches()
    x = -left / (box.width * width)
    y = 1 + up / (box.height * height)
    ax.text(x, y, label, transform=ax.transAxes, fontsize=17, fontweight='bold')


# Axes whose position is given in inches from the top left corner of the figure
def _inch_axes(fig, left: float, top: float, width: float, height: float):
    fig_width, fig_height = fig.get_size_inches()
    return fig.add_axes([
        left / fig_width,
        1 - (top + height) / fig_height,
        width / fig_width,
        height / fig_height
    ])


def _bold_title(ax, title: str, fontsize: float = 13, pad: float = 8) -> None:
    ax.set_title(title, fontsize=fontsize, fontweight='bold', pad=pad)


# Increase the size of the smallest texts
def finish(fig, min_size: float = 8.) -> None:
    for text in fig.findobj(Text):
        if text.get_fontsize() < min_size:
            text.set_fontsize(min_size)


# Point estimates with 95% CIs, several series per row (first row at the top)
def _points(ax, rows: Sequence[str], series: List[dict], xlabel: str, title: str,
            reference: Optional[float] = None) -> None:
    n = len(series)
    centers = np.arange(len(rows))[::-1]
    for k, s in enumerate(series):
        ys = centers + 0.17 * (n - 1) - 0.34 * k
        ax.hlines(ys, s['lb'], s['ub'], color=s['color'], lw=1.6)
        ax.scatter(
            np.asarray(s['x'], dtype=float), ys,
            s=34,
            color=s['color'],
            marker=s.get('marker', 'o'),
            zorder=3,
            edgecolor='white',
            lw=0.6,
            label=s.get('label')
        )
        for y, text in zip(ys, s.get('text', [])):
            ax.text(1.01, y, text, transform=ax.get_yaxis_transform(), va='center', fontsize=8, color=s['color'])
    ax.set_yticks(centers)
    ax.set_yticklabels(rows, fontsize=8.5)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    if reference is not None:
        ax.axvline(reference, ls='--', color='#AAAAAA', lw=0.8)
    ax.grid(axis='y', visible=False)
    ax.set(xlabel=xlabel, title=title)


# Centered moving average; fewer points are averaged near the ends
def _moving_average(y: np.ndarray, width: int = 9) -> np.ndarray:
    window = np.ones(width)
    counts = np.convolve(np.ones(len(y)), window, mode='same')
    return np.convolve(y, window, mode='same') / counts


# Horizontal offsets (data units) so that points of this diameter (typographic points) do not overlap.
# The limits of the axes must be set before.
def _swarm_offsets(ax, values: np.ndarray, diameter: float) -> np.ndarray:

    # Typographic points per data unit
    window = ax.get_window_extent()
    x_unit = window.width / ax.figure.dpi * 72 / np.ptp(ax.get_xlim())
    y_unit = window.height / ax.figure.dpi * 72 / np.ptp(ax.get_ylim())

    y = np.asarray(values) * y_unit
    x = np.zeros(len(values))
    placed: List[int] = []
    for i in np.argsort(y):

        # Minimum horizontal distance to each of the points already placed nearby
        near = [j for j in placed if y[i] - y[j] < diameter]
        gaps = [np.sqrt(diameter ** 2 - (y[i] - y[j]) ** 2) for j in near]

        # Free position closest to the center
        candidates = [0.]
        for j, gap in zip(near, gaps):
            candidates.append(x[j] - gap)
            candidates.append(x[j] + gap)
        free = []
        for candidate in candidates:
            if all(abs(candidate - x[j]) >= gap - 1e-6 for j, gap in zip(near, gaps)):
                free.append(candidate)
        x[i] = min(free, key=abs)
        placed.append(i)
    return x / x_unit


# One point per sample over the density of the group, with the median and quartiles on the left
def _draw_swarm(ax, i: int, v: np.ndarray, color: str, density_color: tuple, diameter: float, size: float) -> None:
    for body in ax.violinplot([v], positions=[i], widths=0.8, showextrema=False)['bodies']:
        body.set(facecolor=density_color, edgecolor='none', alpha=1, zorder=1)
    x = i + _swarm_offsets(ax, v, diameter)
    ax.scatter(x, v, s=size, color=color, edgecolor='white', lw=0.45, zorder=3)
    q1, median, q3 = np.quantile(v, [0.25, 0.5, 0.75])
    ax.plot([i - 0.47, i - 0.47], [q1, q3], color=DARK, lw=3, solid_capstyle='round', zorder=4)
    ax.plot(i - 0.47, median, 'o', ms=6.5, color='white', mec=DARK, mew=1.6, zorder=5)


# Controls and cancers, with the Mann-Whitney U test (or the given p-value)
def _score_swarm(ax, values: np.ndarray, groups: np.ndarray, title: str, p: Optional[float] = None) -> None:
    data = [np.asarray(values)[groups == g] for g in ('Control', 'Cancer')]
    lo = min(v.min() for v in data)
    hi = max(v.max() for v in data)
    span = hi - lo
    ax.set(xlim=(-0.55, 1.55), ylim=(lo - 0.06 * span, hi + 0.22 * span), title=title)
    for i, (g, v) in enumerate(zip(('Control', 'Cancer'), data)):
        color = GROUP_COLORS[g]
        _draw_swarm(ax, i, v, color, lighten(color, 0.8), diameter=4.3, size=17)
    if p is None:
        p = scipy.stats.mannwhitneyu(*data).pvalue
    plotting.add_bracket(ax, 0, 1, hi + 0.07 * span, stats.format_p(p), h=0.02 * span, fontsize=10)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f'{g}\n(n = {len(v)})' for g, v in zip(('Controls', 'Colorectal cancer'), data)], fontsize=10)
    ax.tick_params(axis='x', length=0)
    ax.grid(axis='x', visible=False)
    ax.yaxis.set_major_locator(MaxNLocator(6))


# Drawing of the score, on a rounded card of the same color
def _draw_card(ax, drawing: np.ndarray) -> None:
    ax.axis('off')
    card = FancyBboxPatch(
        (0.02, 0.02), 0.96, 0.96,
        boxstyle='round,pad=0.02,rounding_size=0.035',
        transform=ax.transAxes,
        facecolor=drawing[8, 8, :3],
        edgecolor='#DCCFE3',
        lw=1
    )
    ax.add_patch(card)
    inset = ax.inset_axes([0.02, 0.02, 0.96, 0.96])
    inset.imshow(drawing, interpolation='lanczos')
    inset.axis('off')


# Figure 1
def nucleosome_figure(patients, drawing_filepath: str):
    ctrl = patients.group == 'Control'
    key = 'Nucleosome score histogram'
    fig = plt.figure(figsize=(WIDTH, 9.4))

    # A: drawing of the score (see paper/assets/extract_panel_a.py)
    ax = fig.add_axes([0.045, 0.545, 0.415, 0.405])
    _draw_card(ax, plt.imread(drawing_filepath))
    _bold_title(ax, 'Nucleosome positioning score of a fragment', pad=10)
    ax.text(-0.075, 1.035, 'A', transform=ax.transAxes, fontsize=17, fontweight='bold')

    # B: distribution of the fragment scores in controls
    ax = fig.add_axes([0.555, 0.575, 0.425, 0.375])
    regions = [
        ('Whole genome', '', DARK, 2),
        ('Gene bodies', ' | genebodies', BLUE, 2),
        ('TSS', ' | tss', ORANGE, 2),
        ('CTCF-binding sites', ' | ctcf', MAGENTA, 2.6),
    ]
    for name, suffix, color, lw in regions:
        xs, p = analysis.nucleosome_score_distribution(patients.data[key + suffix][ctrl])
        ax.plot(xs, p, color=color, lw=0.7, alpha=0.3)
        ax.plot(xs, _moving_average(p), color=color, lw=lw, label=f'{name} (mean {np.sum(xs * p):.3f})')
    ax.axvline(0.5, ls=(0, (4, 3)), color='#777777', lw=1)
    ax.set(xlim=(0, 1), ylim=(0, None), xlabel='Nucleosome positioning score', ylabel='Frequency')
    ax.text(
        0.51, 0.02, 'Mean if fragmentation is random',
        transform=ax.get_xaxis_transform(),
        fontsize=9,
        color='#555555'
    )
    _bold_title(ax, f'Scores of the fragments in healthy controls (n = {ctrl.sum()})', pad=10)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], fontsize=9.5, loc='upper left', bbox_to_anchor=(0.01, 1))
    ax.text(-0.15, 1.035, 'B', transform=ax.transAxes, fontsize=17, fontweight='bold')

    # C-E: average score of each sample
    regions = [('CTCF-binding sites', ' | ctcf'), ('Gene promoters', ' | promoters'), ('Whole genome', '')]
    for k, (name, suffix) in enumerate(regions):
        ax = fig.add_axes([0.075 + 0.3245 * k, 0.065, 0.256, 0.375])
        _score_swarm(ax, analysis.mean_nucleosome_scores(patients.data[key + suffix]), patients.group, name)
        _bold_title(ax, name, pad=10)
        if k == 0:
            ax.set_ylabel('Average nucleosome positioning score')
        ax.text(-0.19, 1.035, 'CDE'[k], transform=ax.transAxes, fontsize=17, fontweight='bold')
    finish(fig)
    return fig


# Feature against age, with the two parallel lines of the linear model with cancer and age
def _age_scatter(ax, age: np.ndarray, values: np.ndarray, groups: np.ndarray, slopes: dict,
                 correlation: pd.DataFrame) -> None:
    for g, label in (('Control', 'Controls'), ('Cancer', 'Colorectal cancer')):
        mask = groups == g
        r = correlation[correlation['group'] == g].iloc[0]
        ax.scatter(
            age[mask], values[mask],
            s=17,
            color=GROUP_COLORS[g],
            edgecolor='white',
            lw=0.45,
            alpha=0.9,
            zorder=2,
            label=f'{label} (\u03c1 = {r["rho"]:.2f}, {stats.format_p(r["p"])})'
        )
        xs = np.asarray([age[mask].min(), age[mask].max()])
        ys = slopes[g] + slopes['slope'] * xs
        ax.plot(xs, ys, color='white', lw=4, zorder=3)
        ax.plot(xs, ys, color=GROUP_COLORS[g], lw=2.2, zorder=4)
    lo, hi = values.min(), values.max()
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.27 * (hi - lo))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.set_xlabel('Age (years)')
    ax.legend(loc='upper left', fontsize=8.5, handletextpad=0.2, borderpad=0.2, labelspacing=0.3)


# AUROC within each age group. The AUROC is that of the opposite of the feature if it is lower in cancer.
def _age_strata(ax, strata: pd.DataFrame, higher: bool) -> None:
    n = len(strata)
    auroc = strata['auroc'].to_numpy()
    lb = strata['lb'].to_numpy()
    ub = strata['ub'].to_numpy()
    if not higher:
        auroc, lb, ub = 1 - auroc, 1 - ub, 1 - lb

    ys = np.arange(n)[::-1] + np.where(strata['age_group'] == 'Same age group', -0.25, 0.)
    labels = []
    for i, (_, r) in enumerate(strata.iterrows()):
        if r['age_group'] == 'Same age group':
            color, marker, size, weight = DARK, 'D', 52, 'bold'
            text = f'{auroc[i]:.2f}'
            labels.append('All pairs of the\nsame age group')
        else:
            color, marker, size, weight = BLUE, 'o', 38, 'normal'
            text = f'{auroc[i]:.2f}  {stats.format_p(r["p_holm"])}'
            labels.append(f'{r["age_group"]} y\n({r["n_cancer"]} vs {r["n_control"]})')
        ax.hlines(ys[i], lb[i], ub[i], color=color, lw=1.8)
        ax.scatter(auroc[i], ys[i], s=size, marker=marker, color=color, edgecolor='white', lw=0.7, zorder=3)
        ax.text(1.02, ys[i], text, transform=ax.get_yaxis_transform(), va='center', fontsize=8.5, fontweight=weight)
    ax.axvline(0.5, ls=(0, (4, 3)), color='#777777', lw=1)
    ax.axhline(0.4, color='#CCCCCC', lw=0.8)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set(xlim=(min(0.3, lb.min() - 0.02), 1), ylim=(-0.8, n - 0.5), xlabel='AUROC (95% CI)')
    ax.grid(axis='y', visible=False)


# Axes with a title and a panel letter at a fixed distance of the left side
def _panel(fig, rect: Sequence[float], label: str, title: str, inches: float = 0.62):
    ax = fig.add_axes(rect)
    _bold_title(ax, title, fontsize=12, pad=9)
    width, height = fig.get_size_inches()
    x = -inches / (rect[2] * width)
    y = 1 + 0.12 / (rect[3] * height)
    ax.text(x, y, label, transform=ax.transAxes, fontsize=17, fontweight='bold')
    return ax


def _age_adjusted_swarm(ax, name: str, groups: np.ndarray, result: Dict[str, object]) -> None:
    effects = result['effects'].set_index(['feature', 'adjustment'])
    title = ax.get_title()
    _score_swarm(ax, result['adjusted'][name].to_numpy(), groups, '', p=effects.loc[(name, 'Age'), 'p'])
    _bold_title(ax, title, fontsize=12, pad=9)


# Odds ratios of the logistic regression of cancer on the feature, age and sex
def _age_odds_ratios(ax, odds: pd.DataFrame, name: str) -> None:
    term_labels = {
        name: 'SEMFaR\n(per SD)',
        'Age (per 10 years)': 'Age\n(per 10 years)',
        'Sex (male vs female)': 'Sex\n(male vs female)',
    }
    ys = np.arange(len(odds))[::-1]
    for y, (_, r) in zip(ys, odds.iterrows()):
        color = RED if r['term'] == name else GREY
        ax.hlines(y, r['lb'], r['ub'], color=color, lw=2)
        ax.scatter(r['odds_ratio'], y, s=52, color=color, edgecolor='white', lw=0.7, zorder=3)
        text = f'{r["odds_ratio"]:.2f}  {stats.format_p(r["p"])}'
        ax.text(1.02, y, text, transform=ax.get_yaxis_transform(), va='center', fontsize=8.5)
    ax.axvline(1, ls=(0, (4, 3)), color='#777777', lw=1)
    ax.set_xscale('log')
    ax.set_xticks([0.5, 1, 2, 5, 10])
    ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(ys)
    ax.set_yticklabels([term_labels[term] for term in odds['term']], fontsize=9.5)
    ax.set(ylim=(-0.6, len(odds) - 0.4), xlabel='Odds ratio of colorectal cancer (95% CI)')
    ax.grid(axis='y', visible=False)


# SEMFaR score and age (result: output of analysis.age_adjustment, with a column called name)
def semfar_age_figure(patients, values: np.ndarray, age: np.ndarray, result: Dict[str, object], name: str = 'SEMFaR'):
    known = result['known']
    groups = patients.group[known]
    correlation = result['correlation'][result['correlation']['feature'] == name]
    odds = result['odds'][result['odds']['feature'] == name]
    strata = result['strata'][result['strata']['feature'] == name]
    effects = result['effects'][result['effects']['feature'] == name]
    fig = plt.figure(figsize=(WIDTH, 9.2))

    ax = _panel(fig, [0.075, 0.57, 0.385, 0.37], 'A', 'SEMFaR score and age')
    _age_scatter(ax, np.asarray(age)[known], np.asarray(values)[known], groups, result['slopes'][name], correlation)
    ax.set_ylabel('SEMFaR score')

    ax = _panel(fig, [0.60, 0.57, 0.36, 0.37], 'B', 'SEMFaR score adjusted for age')
    _age_adjusted_swarm(ax, name, groups, result)
    ax.set_ylabel('Age-adjusted SEMFaR score')

    ax = _panel(fig, [0.135, 0.075, 0.245, 0.37], 'C', 'Multivariable logistic regression', inches=1.34)
    _age_odds_ratios(ax, odds, name)

    ax = _panel(fig, [0.625, 0.075, 0.245, 0.37], 'D', 'Detection of cancer within age groups', inches=1.0)
    _age_strata(ax, strata, higher=effects['effect'].iloc[0] > 0)
    finish(fig)
    return fig


# Panels C-E of Figure 1 after adjustment for age, one column per feature
def nucleosome_age_figure(patients, values: pd.DataFrame, age: np.ndarray, result: Dict[str, object]):
    known = result['known']
    groups = patients.group[known]
    fig = plt.figure(figsize=(WIDTH, 15.2))
    for k, name in enumerate(values):
        left = 0.075 + 0.3245 * k
        correlation = result['correlation'][result['correlation']['feature'] == name]
        strata = result['strata'][result['strata']['feature'] == name]
        effects = result['effects'][result['effects']['feature'] == name]

        ax = _panel(fig, [left, 0.715, 0.256, 0.25], 'ABC'[k], name)
        x = values[name].to_numpy()[known]
        _age_scatter(ax, np.asarray(age)[known], x, groups, result['slopes'][name], correlation)
        if k == 0:
            ax.set_ylabel('Average nucleosome positioning score')

        ax = _panel(fig, [left, 0.385, 0.256, 0.25], 'DEF'[k], f'{name}, adjusted for age')
        _age_adjusted_swarm(ax, name, groups, result)
        if k == 0:
            ax.set_ylabel('Age-adjusted nucleosome positioning score')

        ax = _panel(fig, [left + 0.02, 0.045, 0.152, 0.25], 'GHI'[k], 'Detection within age groups', inches=0.86)
        _age_strata(ax, strata, higher=effects['effect'].iloc[0] > 0)
    finish(fig)
    return fig


# Frequencies of the 256 end motifs, grouped by their first two bases
def _motif_profile(ax, profile: np.ndarray, motifs: Sequence[str], title: str) -> None:
    ax.bar(np.arange(256), 100 * profile, color=[BASE_COLORS[motif[0]] for motif in motifs], width=0.85)
    ax.axhline(100 / 256, ls=(0, (4, 3)), color='#555555', lw=0.9)
    for x in range(0, 257, 16):
        if x % 64 == 0:
            ax.axvline(x - 0.5, color='#B5B5B5', lw=0.9, zorder=0)
        else:
            ax.axvline(x - 0.5, color='#E3E3E3', lw=0.7, zorder=0)
    ax.set(xlim=(-0.5, 255.5), ylabel='Frequency (%)')
    _bold_title(ax, title)
    ax.grid(axis='x', visible=False)
    ax.set_xticks(np.arange(7.5, 256, 16))
    ax.set_xticklabels([f'{motifs[k][:2]}NN' for k in range(0, 256, 16)], fontsize=8)
    for tick in ax.get_xticklabels():
        tick.set_color(BASE_COLORS[tick.get_text()[0]])
        tick.set_fontweight('bold')
    ax.tick_params(axis='x', length=0, pad=3)


# Controls and cancers, with one regression line and Pearson correlation for all samples
def _two_groups_one_line(ax, x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> None:
    for g, name in (('Control', 'Controls'), ('Cancer', 'Colorectal cancer')):
        mask = np.asarray(groups) == g
        ax.scatter(
            x[mask], y[mask],
            s=18,
            color=GROUP_COLORS[g],
            alpha=0.8,
            edgecolor='white',
            lw=0.4,
            label=f'{name} (n = {mask.sum()})',
            zorder=3
        )
    r, p = scipy.stats.pearsonr(x, y)
    xs = np.asarray([x.min(), x.max()])
    ys = np.polyval(np.polyfit(x, y, 1), xs)
    ax.plot(xs, ys, color=DARK, lw=2.2, zorder=4, label=f'All samples: r = {r:.2f}, ' + stats.format_p(p))


# Histograms of x in controls and cancers, above the scatter plot of the same variable, with the medians and
# the two-sided Mann-Whitney U test
def _marginal_histogram(ax, below, x: np.ndarray, groups: np.ndarray) -> None:
    data = {g: x[np.asarray(groups) == g] for g in ('Control', 'Cancer')}
    bins = np.linspace(x.min(), x.max(), 31)
    for g, v in data.items():
        ax.hist(v, bins=bins, color=GROUP_COLORS[g], alpha=0.45, lw=0)
        ax.hist(v, bins=bins, histtype='step', color=GROUP_COLORS[g], lw=1.1)
        ax.axvline(np.median(v), color=GROUP_COLORS[g], lw=1.4, ls=(0, (3, 2)))
    ax.set(xlim=below.get_xlim(), ylim=(0, 1.1 * ax.get_ylim()[1]), ylabel='Samples')
    ax.tick_params(axis='x', labelbottom=False, length=0)
    ax.yaxis.set_major_locator(MaxNLocator(2, integer=True))
    p = scipy.stats.mannwhitneyu(*data.values()).pvalue
    ax.text(0.02, 0.93, stats.format_p(p), transform=ax.transAxes, va='top', fontsize=9.5)


# ROC and precision-recall curves of the end motif diversity metrics (legends: position of the two legends)
def end_motif_curves(ax_roc, ax_pr, y: np.ndarray, metrics: pd.DataFrame,
                     legends: Sequence[str] = ('lower right', 'lower left')) -> None:
    scores = {name: metrics[name].to_numpy() for name in metrics}
    plotting.roc_pr_curves(ax_roc, ax_pr, y, scores, highlight='SEMFaR score')
    ax_roc.set(xlabel='1 - specificity', ylabel='Sensitivity')
    ax_pr.set(xlabel='Recall', ylabel='Precision')
    settings = [
        (ax_roc, 'ROC curves', legends[0], 'AUROC'),
        (ax_pr, 'Precision-recall curves', legends[1], 'AUPR'),
    ]
    for ax, title, loc, unit in settings:

        # Sort the metrics by decreasing performance
        handles, labels = ax.get_legend_handles_labels()
        values = [float(label.split('  ')[1].split()[0]) for label in labels]
        order = np.argsort(values)[::-1]
        labels = [label.replace(' [', ' (').replace(']', ')') for label in labels]
        ax.legend(
            [handles[i] for i in order],
            [labels[i] for i in order],
            loc=loc,
            fontsize=8,
            handlelength=1.4,
            labelspacing=0.3,
            borderpad=0.1,
            title=f'{unit} (95% CI)',
            title_fontsize=8.5,
            alignment='left'
        )
        _bold_title(ax, title, fontsize=12)


# Fourier amplitude of the WW and SS dinucleotides (res: output of analysis.dinucleotide_periodicity)
def _periodicity_curves(ax, res: Dict[str, np.ndarray]) -> None:
    period, ww, ss = res['period'], res['WW'], res['SS']
    ax.axvspan(*HELICAL_REPEAT, color=lighten('#8C5FBF', 0.6), lw=0, zorder=0)
    ax.plot(period, ss, color=BASE_COLORS['G'], lw=1.7, label='SS (G/C-rich)')
    ax.plot(period, ww, color=GREEN, lw=1.7, label='WW (A/T-rich)')
    ax.set(
        xlim=(2, 24),
        ylim=(0, 1.22 * max(ww.max(), ss.max())),
        xlabel='Period (bp)',
        ylabel='Fourier amplitude (percentage points)'
    )

    # Peak of the WW dinucleotides near 10 bp
    near = np.flatnonzero((period > 9) & (period < 11))
    peak = near[np.argmax(ww[near])]
    ax.scatter(period[peak], ww[peak], s=34, color=GREEN, edgecolor='white', lw=0.8, zorder=5)
    ax.annotate(
        f'Peak: {period[peak]:.1f} bp',
        (period[peak], ww[peak]),
        xytext=(-9, 2),
        textcoords='offset points',
        ha='right',
        fontsize=9,
        color='#2F6F65'
    )
    low, high = HELICAL_REPEAT
    ax.annotate(
        f'Shaded: one turn of the DNA helix,\n{low:.1f} bp (on nucleosomes) to\n{high:.1f} bp (free DNA)',
        (high, 0.955),
        xytext=(13, 0),
        xycoords=ax.get_xaxis_transform(),
        textcoords='offset points',
        fontsize=9,
        color='#5B3A6B',
        va='center',
        linespacing=1.25,
        arrowprops=dict(arrowstyle='-', color='#8C5FBF', lw=0.9)
    )
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc='upper right', bbox_to_anchor=(1, 0.87), fontsize=9.5)


# Figure 2 (periodicity: for each sample, its title and the output of analysis.dinucleotide_periodicity)
def end_motif_figure(patients, periodicity: Dict[str, dict], metrics: pd.DataFrame):
    ctrl = patients.group == 'Control'
    fig = plt.figure(figsize=(WIDTH, 9.8))
    letters = iter('ABCDEFG')

    # Periodicity of the nucleotide composition (left), one panel per sample
    low, high, gap = 0.475, 0.955, 0.095
    n = len(periodicity)
    height = (high - low - gap * (n - 1)) / n
    for k, (name, res) in enumerate(periodicity.items()):
        ax = fig.add_axes([0.062, high - (k + 1) * height - k * gap, 0.285, height])
        _periodicity_curves(ax, res)
        _bold_title(ax, name)
        _inch_letter(ax, next(letters), up=0.09)

    # End motifs (right), with the same scale
    raw = patients.data['End-motif probability (5 prime)']
    E = raw / raw.sum(axis=1, keepdims=True)
    motifs = [uint8_motif_to_str(k) for k in range(256)]
    profiles = [
        (E[ctrl].mean(axis=0), f"5' end motifs of cfDNA in healthy controls (n = {ctrl.sum()})"),
        (REFERENCE_GENOME_END_MOTIF_FREQS, 'Expected from random fragmentation (4-mers of the reference genome)'),
    ]
    y_max = 105 * max(profile.max() for profile, _ in profiles)
    for k, (profile, name) in enumerate(profiles):
        ax = fig.add_axes([0.425, 0.762 - 0.287 * k, 0.565, 0.193])
        _motif_profile(ax, profile, motifs, name)
        ax.set_ylim(0, y_max)
        _inch_letter(ax, next(letters), up=0.09)

    # Link with methylation
    axs = [fig.add_axes([0.062 + 0.3385 * k, 0.06, 0.2515, 0.318]) for k in range(3)]
    ax = axs[0]
    ratio = cgnngc_ratios(raw)
    methylation = 100 * analysis.global_cpg_methylation(patients.data)
    box = ax.get_position()
    ax.set_position([box.x0, box.y0, box.width, 0.76 * box.height])
    ax_top = fig.add_axes([box.x0, box.y0 + 0.785 * box.height, box.width, 0.215 * box.height])
    _two_groups_one_line(ax, ratio, methylation, patients.group)
    ax.set(xlabel='CGN/NCG end motif ratio', ylabel='Average CpG methylation (%)')
    ax.legend(loc='lower right', fontsize=9, handletextpad=0.2, borderpad=0.1)
    _marginal_histogram(ax_top, ax, ratio, patients.group)
    _bold_title(ax_top, 'End motifs reflect methylation')
    _inch_letter(ax_top, next(letters), up=0.09)

    # Detection of cancer
    end_motif_curves(axs[1], axs[2], patients.y, metrics)
    for ax in axs[1:]:
        _inch_letter(ax, next(letters), up=0.09)
    finish(fig)
    return fig


# Jag index (top) and proportion of fragments (bottom) at each fragment length
def _jaggedness_by_length(ax, ax_low, J: np.ndarray, counts: np.ndarray, lengths: np.ndarray,
                          groups: np.ndarray) -> None:
    for g, name in (('Control', 'Controls'), ('Cancer', 'Colorectal cancer')):
        mask = groups == g
        color = GROUP_COLORS[g]

        # Average jag index and its 95% CI
        mu = np.mean(J[mask], axis=0)
        se = np.std(J[mask], axis=0) / np.sqrt(mask.sum())
        ax.fill_between(lengths, mu - 1.96 * se, mu + 1.96 * se, color=color, alpha=0.2, lw=0)
        ax.plot(lengths, mu, color=color, lw=2, label=f'{name} (n = {mask.sum()})')

        # Average length distribution
        freqs = counts[mask] / np.sum(counts[mask], axis=1, keepdims=True)
        percentages = 100 * np.mean(freqs, axis=0)
        ax_low.fill_between(lengths, 0, percentages, color=color, alpha=0.18, lw=0)
        ax_low.plot(lengths, percentages, color=color, lw=1.5)
    ax.set(ylabel='Jag index (%)', xlim=(lengths[0], lengths[-1]))
    ax.tick_params(labelbottom=False)
    ax.legend(loc='upper left', fontsize=9.5)
    ax_low.set(xlabel='Fragment length (bp)', ylabel='Fragments\n(%)', ylim=(0, None))
    ax_low.yaxis.set_major_locator(MaxNLocator(2))


# AUROC of each definition of the jag index
def _jaggedness_performance(ax, performance: pd.DataFrame) -> None:
    labels = {
        'JI (M-bias)': 'JI\n(M-bias)',
        'JI pooled (70-200 bp)': 'JI pooled\n(70-200 bp)',
        'S-jag (SEMFaR-corrected)': 'S-jag',
        'Length-standardized JI': 'Length-\nstandardized JI',
    }
    t = performance.iloc[::-1]
    for i, (_, r) in enumerate(t.iterrows()):
        color = DARK if r['p'] < 0.05 else GREY
        ax.plot([r['lb'], r['ub']], [i, i], color=color, lw=2.2, solid_capstyle='round')
        ax.scatter(r['auroc'], i, s=70, color=color, edgecolor='white', lw=1, zorder=3)
        text = f'{r["auroc"]:.2f}\n' + stats.format_p(r['p'])
        ax.text(1.03, i, text, transform=ax.get_yaxis_transform(), va='center', fontsize=8.5, color=color)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([labels.get(name, name) for name in t.index], fontsize=9)
    ax.axvline(0.5, color='#333333', lw=0.8)
    ax.set(
        xlim=(min(0.45, t['lb'].min() - 0.03), max(0.55, t['ub'].max() + 0.03)),
        ylim=(-0.6, len(t) - 0.4),
        xlabel='AUROC (95% CI)\n(< 0.5: lower in cancer)'
    )
    ax.grid(axis='y', visible=False)


# Effect of cancer on the jag index in each linear model
def _jaggedness_effects(ax, effects: pd.DataFrame) -> None:
    colors = {'JI pooled': BLUE, 'Length-std. JI': DARK, 'S-jag': GREY}
    t = effects.iloc[::-1]
    row_colors = [colors[name.split(' ~')[0]] for name in t.index]
    for i, (_, r) in enumerate(t.iterrows()):
        color = row_colors[i]
        alpha = 1 if r['p'] < 0.05 else 0.45
        ax.plot([r['lb'], r['ub']], [i, i], color=color, lw=2.2, alpha=alpha, solid_capstyle='round')
        ax.scatter(r['effect'], i, s=46, color=color, alpha=alpha, edgecolor='white', lw=0.8, zorder=3)
        ax.text(
            1.03, i, f'p = {r["p"]:.2g}',
            transform=ax.get_yaxis_transform(),
            va='center',
            fontsize=8.5,
            color=color,
            alpha=max(alpha, 0.7)
        )
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([name.replace('~ cancer + ', '+ ').replace(' ~ cancer', '') for name in t.index], fontsize=8.5)
    for tick, color in zip(ax.get_yticklabels(), row_colors):
        tick.set_color(color)
    ax.axvline(0, color='#333333', lw=0.8)
    ax.set(ylim=(-0.6, len(t) - 0.4), xlabel='Effect of cancer (SD, 95% CI)')
    ax.grid(axis='y', visible=False)


# Figure 3 (performance: AUROC of each definition of the jag index, with its CI and Mann-Whitney p-value)
def jaggedness_figure(patients, J: np.ndarray, lengths: np.ndarray, jag_df: pd.DataFrame, performance: pd.DataFrame,
                      effects: pd.DataFrame):
    fig = plt.figure(figsize=(WIDTH, 7.9))

    # A: jag index and length distribution at each length
    ax = fig.add_axes([0.065, 0.69, 0.44, 0.255])
    ax_low = fig.add_axes([0.065, 0.575, 0.44, 0.095], sharex=ax)
    counts = patients.data['Fragment length counts'][:, lengths[0]:lengths[-1] + 1]
    _jaggedness_by_length(ax, ax_low, J, counts, lengths, patients.group)
    _bold_title(ax, 'Jaggedness depends on fragment length')
    _inch_letter(ax, 'A')

    # B: AUROC of each definition
    ax = fig.add_axes([0.72, 0.575, 0.195, 0.37])
    _jaggedness_performance(ax, performance)
    _bold_title(ax, 'Cancers vs controls')
    _inch_letter(ax, 'B', left=1.25)

    # C: fragment length and the jag index
    ax = fig.add_axes([0.065, 0.085, 0.36, 0.345])
    _two_groups_one_line(ax, jag_df['mean_length'].to_numpy(), jag_df['JI (M-bias)'].to_numpy(), patients.group)
    ax.set(xlabel='Average fragment length (bp)', ylabel='Jag index, whole sample (%)')
    ax.legend(loc='best', fontsize=9, handletextpad=0.2, borderpad=0.1)
    _bold_title(ax, 'Jag index and fragment length')
    _inch_letter(ax, 'C')

    # D: effect of cancer after adjustment
    ax = fig.add_axes([0.715, 0.085, 0.2, 0.345])
    _jaggedness_effects(ax, effects)
    _bold_title(ax, 'Effect of cancer after adjustment')
    _inch_letter(ax, 'D', left=2.35)
    finish(fig)
    return fig


# Any number of groups, with Mann-Whitney U tests (include: value that the vertical axis must reach)
def _group_swarm(ax, values: np.ndarray, groups: np.ndarray, order: Sequence[str], labels: Sequence[str],
                 colors: Sequence[str], comparisons: Sequence[tuple] = (), diameter: float = 4.3,
                 include: Optional[float] = None) -> None:
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    data = [values[(groups == g) & np.isfinite(values)] for g in order]

    # Limits of the axes
    lo = min(v.min() for v in data)
    hi = max(v.max() for v in data)
    span = hi - lo
    top = hi + (0.08 + 0.11 * len(comparisons)) * span
    if include is not None:
        top = max(top, include + 0.16 * span)
    ax.set(xlim=(-0.6, len(order) - 0.4), ylim=(lo - 0.06 * span, top))

    for i, (v, color) in enumerate(zip(data, colors)):
        _draw_swarm(ax, i, v, color, lighten(color, 0.82), diameter=diameter, size=diameter ** 2 * 0.92)
    for k, (a, b) in enumerate(comparisons):
        p = scipy.stats.mannwhitneyu(data[a], data[b]).pvalue
        y = hi + (0.07 + 0.11 * k) * span
        plotting.add_bracket(ax, a, b, y, stats.format_p(p), h=0.02 * span, fontsize=9.5)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f'{label}\n(n = {len(v)})' for label, v in zip(labels, data)], fontsize=9.5)
    ax.tick_params(axis='x', length=0)
    ax.grid(axis='x', visible=False)
    ax.yaxis.set_major_locator(MaxNLocator(5))


# Scatter plot with its Spearman correlation, and its least-squares line or its isotonic regression
# (best monotonic step function: like the Spearman correlation, it assumes no linear relation)
def _correlation(ax, x: np.ndarray, y: np.ndarray, color: str, label: str, xlabel: str, ylabel: str, title: str,
                 isotonic: bool = False) -> None:
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    rho, p = scipy.stats.spearmanr(x, y)
    ax.scatter(x, y, s=22, color=color, alpha=0.85, edgecolor='white', lw=0.5, zorder=3)
    if isotonic:
        xs = np.sort(x)
        ys = IsotonicRegression(increasing='auto').fit(x, y).predict(xs)
        ax.plot(xs, ys, color=DARK, lw=2, zorder=4, label='Isotonic regression')
        ax.legend(loc='lower right', fontsize=8.5, handlelength=1.4)
    else:
        xs = np.linspace(x.min(), x.max(), 2)
        ax.plot(xs, np.polyval(np.polyfit(x, y, 1), xs), color=color, lw=2, zorder=4)
    ax.text(
        0.03, 0.97, rf'{label}: $\rho$ = {rho:.2f}' + '\n' + stats.format_p(p),
        transform=ax.transAxes,
        va='top',
        fontsize=9.5,
        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='none', alpha=0.85)
    )
    ax.set(xlabel=xlabel, ylabel=ylabel)
    _bold_title(ax, title)


# AUROC of each lineage proportion in each comparison (highlight: lineage with a colored background)
def _lineage_aurocs(ax, summary: pd.DataFrame, highlight: str) -> None:
    aurocs = summary.xs('auroc', axis=1, level=1)
    p_values = summary.xs('p_value', axis=1, level=1)
    order = aurocs.index[np.argsort(aurocs.iloc[:, -1].to_numpy())]
    pregnant = GROUP_COLORS['Pregnant']
    styles = {
        'Pregnant vs controls': (pregnant, 'o', 'Pregnant vs controls'),
        'Cancer vs controls': (RED, 's', 'Cancer vs controls (cross-validation)'),
    }

    offsets = np.linspace(-0.24, 0.24, aurocs.shape[1])
    for k, name in enumerate(aurocs.columns):
        color, marker, _ = styles.get(name, (GREY, 'o', name))
        ys = np.arange(len(order)) + offsets[k]
        auroc = aurocs.loc[order, name].to_numpy()
        p = p_values.loc[order, name].to_numpy()
        ax.hlines(ys, 0.5, auroc, color=color, lw=1.4, alpha=0.6)
        ax.scatter(
            auroc, ys,
            s=np.where(p < 0.05, 58, 30),
            marker=marker,
            color=[color if q < 0.05 else 'white' for q in p],
            edgecolor=[color] * len(p),
            lw=1.3,
            zorder=3
        )
    for i, name in enumerate(order):
        if name == highlight:
            ax.axhspan(i - 0.45, i + 0.45, color=lighten(pregnant, 0.88), zorder=0, lw=0)
    ax.axvline(0.5, color='#333333', lw=0.8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=9.5)
    ax.set(
        ylim=(-0.6, len(order) - 0.4),
        xlim=(min(0.15, aurocs.min().min() - 0.04), max(0.85, aurocs.max().max() + 0.04)),
        xlabel='AUROC of the lineage proportion\n(filled: p < 0.05, Mann-Whitney U test)'
    )
    ax.grid(axis='y', visible=False)

    handles = []
    for color, marker, text in styles.values():
        handles.append(Line2D([], [], marker=marker, ls='', mfc='white', mec=color, mew=1.3, ms=7, label=text))
    ax.legend(
        handles=handles,
        loc='lower right',
        fontsize=9,
        frameon=True,
        framealpha=0.95,
        edgecolor='none',
        handletextpad=0.3
    )


# Proportions (%) from methylation (x) and from fragmentation (y) in controls and cancers
def _deconvolution_agreement(ax, x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> None:
    for g, label in (('Control', 'Controls'), ('Cancer', 'Cancers')):
        mask = np.asarray(groups == g)
        ax.scatter(
            x[mask], y[mask],
            s=12,
            color=GROUP_COLORS[g],
            alpha=0.75,
            edgecolor='white',
            lw=0.3,
            label=label
        )
    xs = np.asarray([x.min(), x.max()])
    ax.plot(xs, np.polyval(np.polyfit(x, y, 1), xs), color=DARK, lw=2, zorder=4)
    rho, p = scipy.stats.spearmanr(x, y)
    ax.set_title(rf'$\rho$ = {rho:.2f}, ' + stats.format_p(p), fontsize=10.5)
    ax.xaxis.set_major_locator(MaxNLocator(4))


# Figure 4, with a last row comparing with methylation-based deconvolution if meth_props and pairs are given.
# tissue_scores, tissue_scores_patients: proportion of each lineage, shown in %.
# fetal: output of fetal_fraction.estimate_fetal_fraction with a column "trophoblast", one row per pregnant woman.
def deconvolution_figure(non_cancer, summary: pd.DataFrame, tissue_scores: pd.DataFrame, patients,
                         tissue_scores_patients: pd.DataFrame, fetal: pd.DataFrame,
                         meth_props: Optional[pd.DataFrame] = None, pairs: Sequence[tuple] = ()):
    placenta = 'Placenta (trophoblast)'
    color = GROUP_COLORS['Pregnant']
    pregnant = np.asarray(non_cancer.group == 'Pregnant')
    trophoblast = 100 * tissue_scores[placenta].to_numpy()
    extra_row = meth_props is not None and len(pairs) > 0
    H = 12.1
    if extra_row:
        H = H + 4.2
    fig = plt.figure(figsize=(WIDTH, H))

    # A: pregnancy as ground truth
    ax = _inch_axes(fig, 2.05, 0.55, 5.0, 3.0)
    _group_swarm(
        ax, trophoblast, np.where(pregnant, 'Pregnant', 'Control'),
        order=['Control', 'Pregnant'],
        labels=['Controls', 'Pregnant'],
        colors=[BLUE, color],
        comparisons=[(0, 1)],
        diameter=3.6
    )
    ax.set_ylabel('Trophoblast proportion (%)')
    _bold_title(ax, 'Trophoblast in pregnancy')
    _inch_letter(ax, 'A', left=1.95)

    # B: fetal fraction
    ax = _inch_axes(fig, 8.75, 0.55, 3.05, 3.0)
    male = np.asarray(fetal['fetal_sex'] == 'male')
    _correlation(
        ax, 100 * fetal['FF_Y'].to_numpy()[male], 100 * fetal['trophoblast'].to_numpy()[male],
        color=color,
        label=f'Male fetuses (n = {male.sum()})',
        xlabel='Fetal fraction, chromosome Y (%)',
        ylabel='Trophoblast proportion (%)',
        title='Trophoblast and fetal fraction'
    )
    ax.set_ylim(top=1.25 * ax.get_ylim()[1])
    _inch_letter(ax, 'B')

    # C: each lineage proportion between groups
    ax = _inch_axes(fig, 2.05, 4.75, 5.0, 6.65)
    _lineage_aurocs(ax, summary, highlight=placenta)
    _bold_title(ax, 'Which lineages differ between groups?')
    _inch_letter(ax, 'C', left=1.95)

    # D: gestational age
    ax = _inch_axes(fig, 8.75, 4.75, 3.05, 2.75)
    _correlation(
        ax, np.asarray(non_cancer.GA, dtype=float)[pregnant], trophoblast[pregnant],
        color=color,
        label=f'Pregnant (n = {pregnant.sum()})',
        xlabel='Gestational age (weeks)',
        ylabel='Trophoblast proportion (%)',
        title='Trophoblast and gestation',
        isotonic=True
    )
    ax.set_ylim(top=1.25 * ax.get_ylim()[1])
    _inch_letter(ax, 'D')

    # E: colon epithelium and tumor fraction
    ax = _inch_axes(fig, 8.75, 8.65, 3.05, 2.75)
    tf = np.asarray(patients.tf, dtype=float)
    mask = np.asarray(patients.group == 'Cancer') & np.isfinite(tf)
    _correlation(
        ax, 100 * tf[mask], 100 * tissue_scores_patients['Colon epithelium'].to_numpy()[mask],
        color=RED,
        label='Cancers',
        xlabel='ichorCNA tumour fraction (%)',
        ylabel='Colon epithelium (%)',
        title='Colon and tumour fraction',
        isotonic=True
    )
    ax.set_ylim(top=1.25 * ax.get_ylim()[1])
    _inch_letter(ax, 'E')

    # F-I: methylation-based (MetDecode) vs fragmentation-based estimates
    if extra_row:
        for k, (cell_type, lineage) in enumerate(pairs):
            ax = fig.add_axes([(0.75 + 2.95 * k) / WIDTH, 0.5 / H, 2.25 / WIDTH, 2.55 / H])
            x = 100 * meth_props[cell_type].to_numpy()
            y = 100 * tissue_scores_patients[lineage].to_numpy()
            _deconvolution_agreement(ax, x, y, patients.group)
            ax.set_xlabel(f'{cell_type}s, methylation (%)')
            if k == 0:
                ax.set_ylabel(f'{lineage}, fragmentation (%)')
                ax.legend(loc='upper left', fontsize=8.5, handletextpad=0.1, borderpad=0.1, markerscale=1.3)
            else:
                ax.set_ylabel(f'{lineage} (%)')
            _inch_letter(ax, 'FGHI'[k], left=0.72)
        fig.text(
            0.5, (0.5 + 2.55 + 0.55) / H, 'Fragmentation-based vs methylation-based proportions (MetDecode)',
            ha='center',
            fontsize=13,
            fontweight='bold'
        )
    finish(fig)
    return fig


# Fetal fraction (%) of each pregnancy with its CI (low, high), and background of women who are not pregnant
def _fetal_fraction_points(ax, ff: np.ndarray, low: np.ndarray, high: np.ndarray, male: np.ndarray,
                           women: np.ndarray) -> None:
    order = np.argsort(ff)
    for i, j in enumerate(order):
        color = GROUP_COLORS['Pregnant'] if male[j] else GREY
        ax.plot([i, i], [low[j], high[j]], color=color, lw=1.4)
        ax.scatter(i, ff[j], color=color, s=32, zorder=3)
    x0 = len(order) + 2.5
    xs = x0 + np.random.default_rng(0).uniform(-1.2, 1.2, len(women))
    ax.scatter(xs, women, s=12, color=lighten(GREY, 0.4), lw=0)
    ax.set_xticks([np.mean(np.where(~male[order])[0]), np.mean(np.where(male[order])[0]), x0])
    ax.set_xticklabels([
        f'Female fetus\n(n = {np.sum(~male)})',
        f'Male fetus\n(n = {np.sum(male)})',
        f'Women, not\npregnant (n = {len(women)})'
    ])


# A: chrY-based fetal fraction of each pregnancy and background of adult women; B: chrY vs chrX;
# C: trophoblast proportion vs fetal fraction (male fetuses); D: fetal fraction vs gestational age (male fetuses)
def fetal_fraction_figure(table: pd.DataFrame, background: dict, trophoblast: np.ndarray, gestational_age: np.ndarray):
    male_color = GROUP_COLORS['Pregnant']
    male = (table['fetal_sex'] == 'male').to_numpy()
    ff = 100 * table['FF_Y'].to_numpy()
    ffx = 100 * table['FF_X'].to_numpy()
    fig, axs = plt.subplots(2, 2, figsize=(10, 8.4))

    ax = axs[0, 0]
    low = 100 * table['FF_Y_low'].to_numpy()
    high = 100 * table['FF_Y_high'].to_numpy()
    _fetal_fraction_points(ax, ff, low, high, male, 100 * background['women'])
    ax.set(ylabel='Fetal fraction, chromosome Y (%)', title='Fetal fraction of each pregnancy')

    ax = axs[0, 1]
    ax.scatter(ff[~male], ffx[~male], color=GREY, s=32, label='Female fetus')
    ax.scatter(ff[male], ffx[male], color=male_color, s=32, label='Male fetus')
    lim = [min(ffx.min(), 0) - 1, max(ff.max(), ffx.max()) + 1]
    ax.plot(lim, lim, color='#333333', lw=0.8, ls='--')
    ax.set(
        xlabel='Fetal fraction, chromosome Y (%)',
        ylabel='Fetal fraction, chromosome X (%)',
        title='Two independent estimates'
    )
    ax.legend(loc='upper left', frameon=False)

    axs[1, 0].set(xlabel='Fetal fraction, chromosome Y (%)', ylabel='Trophoblast proportion,\nfragmentation (%)')
    axs[1, 1].set(xlabel='Gestational age (weeks)', ylabel='Fetal fraction, chromosome Y (%)')
    correlations = [
        (axs[1, 0], ff, 100 * np.asarray(trophoblast), 'Deconvolution and fetal fraction'),
        (axs[1, 1], np.asarray(gestational_age, dtype=float), ff, 'Fetal fraction and gestation'),
    ]
    for ax, x, y, title in correlations:
        x, y = x[male], y[male]
        ax.scatter(x, y, color=male_color, s=32)
        r, p = scipy.stats.spearmanr(x, y)
        ax.set_title(f'{title}\n' + rf'$\rho$ = {r:.2f}, ' + stats.format_p(p) + f', n = {male.sum()}')
        if p < 0.05:
            slope, intercept = np.polyfit(x, y, 1)
            xs = np.array([x.min(), x.max()])
            ax.plot(xs, slope * xs + intercept, color=male_color, lw=1.2, alpha=0.6)

    for ax, label in zip(axs.ravel(), 'ABCD'):
        ax.spines[['top', 'right']].set_visible(False)
        letter(ax, label)
    fig.tight_layout()
    return fig


# Observed correlations between features of different data sources (lines), and effects of the nucleases expected from
# the literature (signs under each feature)
def _nuclease_network(ax, pairs: pd.DataFrame, signs: pd.DataFrame, min_r: float = 0.3) -> None:
    labels = {
        'CGN/NCG ratio': 'CGN/NCG ratio',
        '(CG+TG)NN ends': '(CG+TG)NN\nends',
        'CCNN ends': 'CCNN ends',
        '(A/G)NN(C/T) ends': '(A/G)NN(C/T)\nends',
        'Oligonucleosomal (>=190 bp)': 'Fragments\n≥ 190 bp',
        'Nucleosomal (150-189 bp)': 'Fragments\n150-189 bp',
        'Subnucleosomal (<150 bp)': 'Fragments\n< 150 bp',
        'Jag index': 'Jag index',
        'CpG methylation': 'CpG\nmethylation',
    }
    positive, negative = '#3E8E5A', '#B2182B'

    # Features on an ellipse, clockwise from the top
    angles = np.pi / 2 - 2 * np.pi * np.arange(len(labels)) / len(labels)
    positions = {}
    for name, angle in zip(labels, angles):
        positions[name] = (1.45 * np.cos(angle), np.sin(angle))

    # Significant correlations
    for _, r in pairs.iterrows():
        if abs(r['r']) < min_r or r['p'] >= 0.05:
            continue
        x1, y1 = positions[r['feature_1']]
        x2, y2 = positions[r['feature_2']]
        color = positive if r['r'] > 0 else negative
        ax.plot([x1, x2], [y1, y2], color=color, lw=0.8 + 6 * (abs(r['r']) - min_r), alpha=0.75, zorder=1)

    for name, (x, y) in positions.items():
        ax.text(
            x, y + 0.05, labels[name],
            ha='center',
            va='center',
            fontsize=8,
            zorder=3,
            linespacing=0.95,
            bbox=dict(boxstyle='round,pad=0.35', facecolor='#EEF3FA', edgecolor='#8FA9CC', lw=0.9)
        )

        # Expected effect of each nuclease
        for k, nuclease in enumerate(signs.index):
            sign = signs.loc[nuclease, name]
            if sign > 0:
                color, symbol = positive, '+'
            elif sign < 0:
                color, symbol = negative, '−'
            else:
                color, symbol = '#AAAAAA', '0'
            x_dot = x + 0.17 * (k - 1)
            y_dot = y - 0.19
            ax.scatter(x_dot, y_dot, s=62, color=color, zorder=4, edgecolor='white', lw=0.6)
            ax.text(
                x_dot, y_dot - 0.004, symbol,
                color='white',
                ha='center',
                va='center',
                fontsize=8,
                fontweight='bold',
                zorder=5
            )
    ax.legend(
        handles=[
            Line2D([], [], color=positive, lw=2, label='positive'),
            Line2D([], [], color=negative, lw=2, label='negative'),
        ],
        loc='lower right',
        bbox_to_anchor=(1.02, -0.12),
        fontsize=8,
        title=f'Observed correlation\n(|ρ| > {min_r:g}, p < 0.05)',
        title_fontsize=8
    )
    ax.text(
        0.0, -0.09, 'Dots: effect expected for\n' + ', '.join(signs.index) + '\n(from left to right)',
        transform=ax.transAxes,
        fontsize=8,
        va='bottom'
    )
    ax.set(xlim=(-1.85, 1.85), ylim=(-1.42, 1.2))
    ax.axis('off')


def _significance_stars(p: float) -> str:
    if p < 1e-3:
        return '***'
    if p < 1e-2:
        return '**'
    if p < 0.05:
        return '*'
    return ''


# Heatmap of correlations or loadings (nucleases in rows), with the sign expected from the literature in a corner of
# each cell
def _signed_heatmap(ax, M: pd.DataFrame, P: Optional[pd.DataFrame], signs: pd.DataFrame, vmax: float,
                    cbar_label: str) -> None:
    symbols = {1: '+', -1: '−', 0: '0'}
    symbol_colors = {1: '#1E6B3A', -1: '#8E1B22', 0: '#888888'}
    im = ax.imshow(M.to_numpy(dtype=float), cmap=plotting.DIVERGING, vmin=-vmax, vmax=vmax, aspect='auto')
    for i, nuclease in enumerate(M.index):
        for j, feature in enumerate(M.columns):

            # Value and significance
            v = M.iat[i, j]
            star = '' if P is None else _significance_stars(P.iat[i, j])
            color = 'white' if abs(v) > 0.62 * vmax else '#222222'
            if star:
                ax.text(j, i - 0.1, f'{v:.2f}', ha='center', va='center', fontsize=8.5, color=color)
                ax.text(j, i + 0.27, star, ha='center', va='center', fontsize=8, color=color)
            else:
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8.5, color=color)

            # Expected sign
            sign = int(signs.loc[nuclease, feature])
            ax.text(
                j + 0.47, i - 0.47, symbols[sign],
                ha='right',
                va='top',
                fontsize=9,
                fontweight='bold',
                color=symbol_colors[sign]
            )
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels([NUCLEASE_FEATURE_LABELS.get(c, c) for c in M.columns], rotation=35, ha='right', fontsize=9)
    ax.set_yticks(range(M.shape[0]))
    ax.tick_params(length=0)
    ax.grid(False)

    # White lines between the cells
    for x in np.arange(M.shape[1] - 1) + 0.5:
        ax.axvline(x, color='white', lw=1.2)
    for y in np.arange(M.shape[0] - 1) + 0.5:
        ax.axhline(y, color='white', lw=1.2)

    cb = ax.figure.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(cbar_label, fontsize=9)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)


# Correlation of each pair of features from different sources. Color: sign as predicted by the literature or not
def _cross_source_pairs(ax, pairs: pd.DataFrame) -> None:
    agree, disagree, none = '#3E8E5A', '#B2182B', '#AAAAAA'
    labels = []
    for a, b in zip(pairs.feature_1, pairs.feature_2):
        labels.append(f'{NUCLEASE_FEATURE_LABELS[a]} · {NUCLEASE_FEATURE_LABELS[b]}')
    t = pairs.assign(label=labels).sort_values('r').reset_index(drop=True)
    for i, r in t.iterrows():
        if not r['significant'] or r['predicted_sign'] == 0:
            color = none
        elif np.sign(r['r']) == r['predicted_sign']:
            color = agree
        else:
            color = disagree
        ax.plot([0, r['r']], [i, i], color=color, lw=1.4, alpha=0.7)
        face_color = color if r['significant'] else 'white'
        ax.scatter(r['r'], i, s=34, color=face_color, edgecolor=color, lw=1.2, zorder=3)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t['label'], fontsize=8)
    ax.axvline(0, color='#333333', lw=0.8)
    ax.set(ylim=(-0.7, len(t) - 0.3), xlabel='Partial Spearman correlation')
    ax.grid(axis='y', visible=False)
    ax.legend(
        handles=[
            Line2D([], [], marker='o', ls='', color=agree, label='As expected'),
            Line2D([], [], marker='o', ls='', color=disagree, label='Opposite'),
            Line2D([], [], marker='o', ls='', color=none, label='No prediction'),
            Line2D([], [], marker='o', ls='', mfc='white', mec=none, label='p ≥ 0.05'),
        ],
        loc='upper left',
        fontsize=8,
        handletextpad=0.1,
        borderpad=0.3,
        title='Sign of the\ncorrelation',
        title_fontsize=8
    )


# Figure 6 (figure7-nucleases in the notebook)
def nuclease_figure(patients, pairs: pd.DataFrame, concordance: dict, loadings: pd.DataFrame, fa_summary: dict,
                    signs: pd.DataFrame, validation: pd.DataFrame, activities: pd.DataFrame):
    H = 13.4
    fig = plt.figure(figsize=(WIDTH, H))

    # A: each pair of features from different sources
    ax = _inch_axes(fig, 2.75, 0.55, 2.45, 5.6)
    _cross_source_pairs(ax, pairs)
    title = (
        f'Cross-source correlations:\n{concordance["concordance"]:.0%} as expected\n'
        f'({concordance["null_mean"]:.0%} by chance, p = {concordance["p_value"]:.2g})'
    )
    _bold_title(ax, title, fontsize=10)
    _inch_letter(ax, 'A', left=2.6)

    # B: factors found without the literature, and the expected signs
    ax = _inch_axes(fig, 6.6, 0.55, 5.3, 2.05)
    L = loadings.copy()
    names = []
    for name in L.index:
        if '(' in name:
            name = name.split('(')[-1].rstrip('?)')
        names.append(name)
    L.index = names
    L = L.loc[[nuclease for nuclease in signs.index if nuclease in L.index]]
    _signed_heatmap(ax, L, None, signs, 1, 'Loading')
    ax.set_yticklabels([f'Factor ~ {nuclease}' for nuclease in L.index], fontsize=9.5)
    title = (
        f'Factors found in controls, without the literature:\n{fa_summary["agreement"]:.0%} agreement with the '
        f'expected signs ({fa_summary["null_mean"]:.0%} by chance, p = {fa_summary["p_value"]:.2g})'
    )
    _bold_title(ax, title, fontsize=11)
    _inch_letter(ax, 'B', left=1.3)

    # C: activities estimated from end motifs only, against the other modalities
    ax = _inch_axes(fig, 6.6, 4.35, 3.3, 1.8)
    r = validation.pivot(index='nuclease', columns='feature', values='r').loc[signs.index]
    p = validation.pivot(index='nuclease', columns='feature', values='p').loc[signs.index]
    _signed_heatmap(ax, r, p, signs, 0.6, 'Partial ρ')
    ax.set_yticklabels(r.index, fontsize=9.5)
    significant = (validation.expected_sign != 0) & (validation.p < 0.05)
    n_concordant = int(validation.loc[significant, 'concordant'].sum())
    title = (
        'Activities from end motifs vs other\n'
        f'modalities: {n_concordant}/{int(significant.sum())} significant signs as expected'
    )
    _bold_title(ax, title, fontsize=11)
    _inch_letter(ax, 'C', left=1.0)
    fig.text(
        6.6 / WIDTH, 1 - 7.45 / H, 'Corner of each cell: expected sign (literature)',
        fontsize=8.5,
        color='#555555'
    )

    # D-F: activities in cancers and controls
    for k, nuclease in enumerate(['DNASE1L3', 'DNASE1', 'DFFB']):
        ax = _inch_axes(fig, 0.85 + 3.85 * k, 8.45, 3.1, 3.0)
        _score_swarm(ax, activities[nuclease].to_numpy(), np.asarray(patients.group), '')
        _bold_title(ax, nuclease, fontsize=12.5)
        if k == 0:
            ax.set_ylabel('Activity (%, F-profile)')
        _inch_letter(ax, 'DEF'[k])
    fig.text(
        0.5, 1 - 7.95 / H, 'Nuclease activities estimated from end motifs',
        ha='center',
        fontsize=12.5,
        fontweight='bold'
    )
    finish(fig)
    return fig


# Spearman correlations between modalities of the number of outlying features per sample (lower triangle)
def _outlier_correlations(ax, n_outliers: pd.DataFrame) -> None:
    names = list(n_outliers.columns)
    R = n_outliers.corr(method='spearman')
    P = np.ones(R.shape)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            P[i, j] = scipy.stats.spearmanr(n_outliers[a], n_outliers[b]).pvalue

    triangle = np.tril(np.ones(R.shape, dtype=bool), k=-1)
    ax.imshow(np.where(triangle, R, np.nan), cmap=plotting.DIVERGING, vmin=-1, vmax=1, aspect='auto')
    for i, j in zip(*np.where(triangle)):
        r = R.iat[i, j]
        significant = P[i, j] < 0.05
        if abs(r) > 0.6:
            color = 'white'
        elif significant:
            color = '#222222'
        else:
            color = '#999999'
        ax.text(j, i, f'{r:.2f}' if significant else 'ns', ha='center', va='center', fontsize=8, color=color)
    ax.set_xticks(range(len(R) - 1))
    ax.set_xticklabels(R.columns[:-1], rotation=40, ha='right', fontsize=8)
    ax.set_yticks(range(1, len(R)))
    ax.set_yticklabels(R.index[1:], fontsize=8)
    ax.set(xlim=(-0.5, len(R) - 1.5), ylim=(len(R) - 0.5, 0.5), title='Co-occurrence of outliers (Spearman ρ)')
    ax.grid(False)


# Partial correlations of the nuclease activities with the other modalities, with the expected signs
def _validation_heatmap(ax, validation: pd.DataFrame, signs: pd.DataFrame) -> None:
    r = validation.pivot(index='nuclease', columns='feature', values='r')
    p = validation.pivot(index='nuclease', columns='feature', values='p')
    plotting.annotated_heatmap(ax, r, p, vmin=-0.6, vmax=0.6, cbar_label='Partial ρ')
    for i, nuclease in enumerate(r.index):
        for j, feature in enumerate(r.columns):
            sign = signs.loc[nuclease, feature]
            if sign == 0:
                continue
            ax.text(
                j + 0.4, i - 0.33, '+' if sign > 0 else '−',
                fontsize=11,
                fontweight='bold',
                color='#222222',
                ha='center',
                va='center'
            )
    ax.set_xticklabels([tick.get_text() for tick in ax.get_xticklabels()], rotation=15, ha='right', fontsize=8)


# Heatmap of all modalities (heatmap_args, heatmap_kwargs: arguments of plotting.multimodal_heatmap) and nucleases
def correlation_figure(heatmap_args: tuple, heatmap_kwargs: dict, pairs: pd.DataFrame, signs: pd.DataFrame,
                       concordance: dict, validation: pd.DataFrame, patients, activities: pd.DataFrame):
    fig = plt.figure(figsize=(WIDTH, 16.2))
    upper, lower = fig.subfigures(2, 1, height_ratios=[8.4, 7.8])

    # A: multimodal heatmap
    _, n_outliers = plotting.multimodal_heatmap(
        *heatmap_args,
        **heatmap_kwargs,
        fig=upper,
        bottom=0.36,
        legend_y=0.215,
        top=0.93,
        min_fontsize=8,
        max_fontsize=9
    )
    upper.text(0.006, 0.965, 'A', fontsize=15, fontweight='bold')

    # B: co-occurrence of outliers
    gs = lower.add_gridspec(2, 1, hspace=0.62, height_ratios=[1.35, 1], left=0.04, right=0.99, top=0.95, bottom=0.12)
    row = gs[0].subgridspec(1, 2, wspace=0.08, width_ratios=[1, 1.15])
    ax = lower.add_subplot(row[0].subgridspec(1, 2, width_ratios=[0.36, 1], wspace=0)[1])
    _outlier_correlations(ax, pd.DataFrame(n_outliers))
    letter(ax, 'B', dx=125)

    # C: correlations and nucleases
    ax = lower.add_subplot(row[1])
    _nuclease_network(ax, pairs, signs)
    title = (
        f'Correlations and nucleases: {concordance["concordance"]:.0%} of signs as expected\n'
        f'({concordance["null_mean"]:.0%} by chance, p = {concordance["p_value"]:.2g})'
    )
    ax.set_title(title, fontsize=10)
    letter(ax, 'C', dx=0)

    # D: activities estimated from end motifs only, against the other modalities
    row = gs[1].subgridspec(1, 2, wspace=0.25, width_ratios=[1.9, 1])
    ax = lower.add_subplot(row[0].subgridspec(1, 2, width_ratios=[0.09, 1], wspace=0)[1])
    _validation_heatmap(ax, validation, signs)
    ax.set_title('Activities from end motifs vs other modalities (corner: expected sign)', fontsize=10)
    letter(ax, 'D', dx=50)

    # E: activities in cancers and controls
    ax = lower.add_subplot(row[1])
    for g in ['Control', 'Cancer']:
        t = activities.loc[patients.group == g]
        ax.scatter(
            t['DNASE1L3'], t['DNASE1'],
            s=16,
            color=GROUP_COLORS[g],
            alpha=0.7,
            edgecolor='white',
            lw=0.3,
            label=g
        )
    cancer = patients.group == 'Cancer'
    p_values = {}
    for name in ('DNASE1', 'DNASE1L3'):
        test = scipy.stats.mannwhitneyu(activities.loc[cancer, name], activities.loc[~cancer, name])
        p_values[name] = stats.format_p(test.pvalue)
    ax.set(xlabel='DNASE1L3 activity (%)', ylabel='DNASE1 activity (%)')
    ax.set_title(
        f'Cancer vs control:\nDNASE1 {p_values["DNASE1"]}; DNASE1L3 {p_values["DNASE1L3"]}',
        fontsize=9.5
    )
    ax.legend(fontsize=8, handletextpad=0.2)
    letter(ax, 'E')
    finish(fig)
    return fig


# Mean AUROC of the subsets of modalities of each size, with the 5th-95th percentiles
def _subset_curve(ax, curves: Dict[str, pd.DataFrame], colors: Sequence[str]) -> None:
    for (name, t), color in zip(curves.items(), colors):
        groups = t.groupby('n_modalities')['pooled']
        mean = groups.mean()
        ax.fill_between(mean.index, groups.quantile(0.05), groups.quantile(0.95), color=color, alpha=0.12, lw=0)
        ax.plot(mean.index, mean, '-o', ms=4, color=color, label=name)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set(xlabel='Number of combined modalities', ylabel='AUROC')


def _forest(ax, table: pd.DataFrame, reference: str, title: str) -> None:
    plotting.forest_plot(ax, table, metric='auroc', reference=reference, p_column='delong_p', xlabel='AUROC (95% CI)')
    ax.tick_params(axis='y', labelsize=8.5)
    ax.set_title(title)


# Decision function by cancer stage, with the AUROC and the Kendall correlation with stage
def _stage_swarm(ax, dataset, scores: np.ndarray, name: str) -> None:
    stage = dataset.stage.astype(float)
    labels = []
    for g, s in zip(dataset.group, stage):
        if g == 'Control':
            labels.append('Controls')
        elif np.isfinite(s):
            labels.append(f'Stage {plotting.stage_label(s)}')
        else:
            labels.append('Unknown')

    colors = {
        'Controls': BLUE,
        'Stage I': STAGE_COLORS['I'],
        'Stage II': STAGE_COLORS['II'],
        'Stage III': STAGE_COLORS['III'],
        'Stage IV': STAGE_COLORS['IV'],
        'Unknown': STAGE_COLORS['Unknown'],
    }
    order = [label for label in colors if label in labels]
    _group_swarm(
        ax, scores, labels, order,
        labels=[label.replace('Stage ', '') for label in order],
        colors=[colors[label] for label in order],
        diameter=4.6 if len(scores) < 100 else 3.4
    )

    # Room for the text
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, top + 0.06 * (top - bottom))

    tau, p = analysis.kendall_by_stage(scores, stage, dataset.y == 1)
    ax.axhline(np.median(scores[dataset.group == 'Control']), color=BLUE, lw=0.8, ls=':', zorder=0)
    ax.set_ylabel('Decision function')
    auroc, _, _ = stats.auroc_ci(dataset.y, scores)
    _bold_title(ax, f'{name}: AUROC {auroc:.3f}', fontsize=12)
    ax.text(
        0.02, 0.98, rf'Trend with stage (cancers): $\tau_B$ = {tau:.2f}, ' + stats.format_p(p),
        transform=ax.transAxes,
        va='top',
        fontsize=9,
        color='#444444'
    )


# ROC curves over the samples scored by each method (order: color and line width of each method).
# The methods without scores are listed as missing in the legend.
def _roc(ax, y: np.ndarray, scores: Dict[str, np.ndarray], order: Dict[str, tuple], title: str) -> None:
    for name, (color, width) in order.items():
        s = scores.get(name)
        if s is None or not np.any(np.isfinite(s)):
            ax.plot([], [], color=color, lw=width, alpha=0.35, label=f'{name}: not computed yet')
            continue
        mask = np.isfinite(s)
        auroc, lb, ub = stats.auroc_ci(y[mask], s[mask])
        label = f'{name}: {auroc:.3f} ({lb:.2f}-{ub:.2f})'
        if not np.all(mask):
            label += f', n = {mask.sum()}'
        fpr, tpr, _ = roc_curve(y[mask], s[mask])
        ax.plot(fpr, tpr, color=color, lw=width, zorder=4 if width > 2 else 3, label=label)
    ax.plot([0, 1], [0, 1], ls=':', color='#AAAAAA', lw=1)
    ax.legend(
        loc='lower right',
        fontsize=8,
        title='AUROC (95% CI)',
        title_fontsize=8.5,
        alignment='left',
        handlelength=1.4,
        borderpad=0.3
    )
    ax.set(xlabel='1 − specificity', ylabel='Sensitivity', xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    _bold_title(ax, title, fontsize=12.5)


# Color and line width of our model and of the two reference methods
def roc_styles(name: str) -> Dict[str, tuple]:
    return {name: (DARK, 2.8), 'DELFI': (ORANGE, 1.7), 'ichorCNA': (BLUE, 1.7)}


# t-SNE of the samples, colored by stage, with circles around the MSI-H cancers
def _embedding_plot(ax, dataset, embedding: np.ndarray) -> None:
    x, y = embedding[:, 0], embedding[:, 1]
    control = np.asarray(dataset.group == 'Control')
    stage = dataset.stage.astype(float)
    msi_high = np.asarray(dataset.msi) == 'MSI-H'
    handles = []

    ax.scatter(x[control], y[control], s=20, color=BLUE, alpha=0.85, edgecolor='white', lw=0.4, zorder=2)
    handles.append(Line2D([], [], marker='o', ls='', color=BLUE, label=f'Controls (n = {control.sum()})'))
    for s, label in plotting.STAGE_LABELS.items():
        mask = ~control & (stage == s)
        color = STAGE_COLORS[label]
        ax.scatter(x[mask], y[mask], s=26, color=color, edgecolor='white', lw=0.4, zorder=3)
        handles.append(Line2D([], [], marker='o', ls='', color=color, label=f'Stage {label} (n = {np.sum(mask)})'))
    mask = ~control & ~np.isfinite(stage)
    color = STAGE_COLORS['Unknown']
    ax.scatter(x[mask], y[mask], s=26, color=color, edgecolor='white', lw=0.4, zorder=3)
    handles.append(Line2D([], [], marker='o', ls='', color=color, label=f'Stage unknown (n = {mask.sum()})'))
    ax.scatter(x[msi_high], y[msi_high], s=85, facecolor='none', edgecolor='#111111', lw=1.2, zorder=4)
    handles.append(Line2D(
        [], [],
        marker='o',
        ls='',
        mfc='none',
        mec='#111111',
        mew=1.2,
        ms=9,
        label=f'MSI-H (n = {msi_high.sum()})'
    ))

    ax.legend(
        handles=handles,
        loc='upper left',
        bbox_to_anchor=(1.0, 1.0),
        fontsize=8.5,
        handletextpad=0.2,
        labelspacing=0.5,
        borderaxespad=0
    )
    for side in ('top', 'right', 'left', 'bottom'):
        ax.spines[side].set_visible(False)
    ax.set(xticks=[], yticks=[], xlabel='t-SNE 1', ylabel='t-SNE 2')


# AUROC of our model and of each modality, in cross-validation (filled) and on the independent set (empty)
def _modality_aurocs(ax, cv_table: pd.DataFrame, test_table: pd.DataFrame, modalities: Sequence[str],
                     name: str) -> None:
    rows = list(cv_table.loc[[name, *modalities]].sort_values('auroc').index)
    best = cv_table.loc[rows, 'auroc'].idxmax()
    for i, row in enumerate(rows):
        color = BEST_COLOR if row == best else DARK
        weight = 'bold' if row == best else 'normal'
        for k, (table, dy, filled) in enumerate([(cv_table, 0.17, True), (test_table, -0.17, False)]):
            r = table.loc[row]
            alpha = 0.75 if filled else 0.5
            face_color = color if filled else 'white'
            ax.plot([r['auroc_lb'], r['auroc_ub']], [i + dy, i + dy], color=color, lw=1.6, alpha=alpha)
            ax.scatter(r['auroc'], i + dy, s=34, color=face_color, edgecolor=color, lw=1.3, zorder=3)
            ax.text(
                1.03 + 0.15 * k, i, f'{r["auroc"]:.3f}',
                transform=ax.get_yaxis_transform(),
                va='center',
                fontsize=8.5,
                color=color,
                fontweight=weight
            )
    for k, text in enumerate(('CV', 'Indep.')):
        ax.text(
            1.03 + 0.15 * k, len(rows) - 0.25, text,
            transform=ax.get_yaxis_transform(),
            fontsize=8.5,
            fontweight='bold'
        )
    ax.axvline(0.5, color='#999999', lw=0.8, ls='--')

    # Highlight the best row
    i = rows.index(best)
    ax.axhspan(i - 0.5, i + 0.5, color=lighten(BEST_COLOR, 0.88), zorder=0, lw=0)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([row.replace(' (', '\n(') if row == name else row for row in rows], fontsize=9)
    ax.get_yticklabels()[i].set(color=BEST_COLOR, fontweight='bold')

    ax.set(ylim=(-0.6, len(rows) - 0.4), xlabel='AUROC (95% CI)')
    ax.grid(axis='y', visible=False)
    ax.legend(
        handles=[
            Line2D([], [], marker='o', ls='-', color=DARK, label='Cross-validation'),
            Line2D([], [], marker='o', ls='-', color=DARK, mfc='white', label='Independent set'),
        ],
        loc='upper center',
        bbox_to_anchor=(0.4, -0.1),
        ncol=2,
        fontsize=8.5,
        borderpad=0.3
    )


# Figure 7 (figure8-cancer-detection in the notebook).
# cv_scores, test_scores: scores of our model (name) and of the reference methods.
# cv_table, test_table: performance of our model and of each of the modalities.
def detection_figure(train, test, embedding: np.ndarray, cv_scores: Dict[str, np.ndarray],
                     test_scores: Dict[str, np.ndarray], cv_table: pd.DataFrame, test_table: pd.DataFrame,
                     modalities: Sequence[str], name: str):
    fig = plt.figure(figsize=(WIDTH, 14.0))

    # A: t-SNE of the average kernel
    ax = _inch_axes(fig, 0.3, 0.55, 4.0, 3.7)
    _embedding_plot(ax, train, embedding)
    _bold_title(ax, 'In-house samples (average kernel)', fontsize=12.5)
    _inch_letter(ax, 'A', left=0.25)

    # B-C: ROC curves in cross-validation and on the independent test set
    cohorts = [(train, cv_scores, 'Cross-validation'), (test, test_scores, 'Independent set')]
    for k, (dataset, scores, text) in enumerate(cohorts):
        ax = _inch_axes(fig, 7.75, 0.55 + 4.6 * k, 3.7, 3.7)
        n_cancers = int(np.sum(dataset.y))
        n_controls = int(np.sum(dataset.y == 0))
        _roc(ax, dataset.y, scores, roc_styles(name), f'{text} ({n_cancers} cancers, {n_controls} controls)')
        _inch_letter(ax, 'BC'[k])

    # D: our model and each modality
    ax = _inch_axes(fig, 2.2, 5.15, 3.35, 4.45)
    _modality_aurocs(ax, cv_table, test_table, modalities, name)
    _bold_title(ax, 'MKL vs each individual modality', fontsize=12.5)
    _inch_letter(ax, 'D', left=2.05)

    # E: predictions by stage
    ax = _inch_axes(fig, 0.85, 10.75, 10.6, 2.65)
    _stage_swarm(ax, train, cv_scores[name], f'Multi-stage SVM, cross-validation (n = {len(train.y)})')
    _inch_letter(ax, 'E')
    finish(fig)
    return fig


# Decision function by stage of one model on one cohort
def stage_figure(dataset, scores: np.ndarray, name: str):
    fig = plt.figure(figsize=(7.6, 4.4))
    ax = fig.add_axes([0.1, 0.14, 0.88, 0.75])
    _stage_swarm(ax, dataset, scores, name)
    finish(fig)
    return fig


def _draw_box(ax, x: float, y: float, w: float, h: float, text: str, face: str = '#EEF3FA', edge: str = '#8FA9CC',
              size: float = 9.5, weight: str = 'normal', color: str = '#1A1A1A', ha: str = 'center') -> None:
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle='round,pad=0,rounding_size=0.12',
        facecolor=face,
        edgecolor=edge,
        lw=1.1,
        zorder=2
    ))
    ax.text(
        x + w / 2 if ha == 'center' else x + 0.12, y + h / 2, text,
        ha=ha,
        va='center',
        fontsize=size,
        fontweight=weight,
        color=color,
        zorder=3,
        linespacing=1.3
    )


def _draw_header(ax, x: float, y: float, w: float, text: str, color: str = NAVY) -> None:
    ax.add_patch(FancyBboxPatch(
        (x, y), w, 0.34,
        boxstyle='round,pad=0,rounding_size=0.06',
        facecolor=color,
        edgecolor='none',
        zorder=2
    ))
    ax.text(
        x + w / 2, y + 0.17, text,
        ha='center',
        va='center',
        fontsize=10.5,
        fontweight='bold',
        color='white',
        zorder=3
    )


def _draw_arrow(ax, x1: float, y1: float, x2: float, y2: float) -> None:
    arrowprops = dict(
        arrowstyle='-|>',
        color='#333333',
        lw=1.4,
        mutation_scale=13,
        connectionstyle='arc3,rad=0.0',
        shrinkA=0,
        shrinkB=0
    )
    ax.annotate('', (x2, y2), (x1, y1), arrowprops=arrowprops, zorder=1)


# Samples, processing and reference data
def _draw_inputs(ax) -> None:
    _draw_header(ax, 0.25, 0.25, 3.6, 'In-house samples')
    text = (
        'Plasma cfDNA, enzymatic methyl-seq\n\n149 controls, 149 colorectal cancers\n'
        '26 pregnant women (validation of tissue scores)'
    )
    _draw_box(ax, 0.25, 0.65, 3.6, 1.45, text, size=9)
    _draw_header(ax, 4.45, 0.25, 3.0, 'Processing')
    _draw_box(ax, 4.45, 0.65, 3.0, 0.62, 'Alignment (bwa-meth)\nGC bias weights (GCparagon)', size=9)
    _draw_box(ax, 4.45, 1.45, 3.0, 0.65, 'Features from fragments\nweighted by their GC weight', size=9)
    _draw_arrow(ax, 3.85, 1.38, 4.45, 1.38)
    _draw_arrow(ax, 5.95, 1.27, 5.95, 1.45)
    _draw_header(ax, 8.05, 0.25, 3.7, 'Reference data', GREEN)
    text = (
        'Nucleosome map (Snyder et al. 2016)\n4-mers of the reference genome (hg38)\n'
        'MethMarkerDB regions, methylation atlas\nExpression atlas (tissue marker genes)\n'
        'Panel of normals: in-house controls'
    )
    _draw_box(ax, 8.05, 0.65, 3.7, 1.45, text, face='#E8F4F1', edge='#8CC3B7', size=9, ha='left')


# Modalities, by source of information
def _draw_modalities(ax) -> None:
    ax.text(0.25, 2.55, 'Twelve modalities', fontsize=12, fontweight='bold', color=NAVY)
    _draw_arrow(ax, 5.95, 2.1, 5.95, 2.66)
    fragmentation = [
        'Coverage\nprofile',
        'CAFF',
        'Long\nfragment\nratios',
        'Fragment\nlengths',
        'Nucleo-\nsome\npositioning*',
        'End motifs\n(SEMFaR)*',
        'Tissue\ncontri-\nbutions*',
        'MSI\n(micro-\nsatellites)*',
    ]
    methylation = ['CpG\nmethylation*', 'Fully\nmethylated\nfragments*', 'Cell type\ndeconvo-\nlution*']
    groups = [
        ('Fragmentation', BLUE, fragmentation),
        ('Methylation', '#B5651D', methylation),
        ('Both', '#7A4FA0', ['Jaggedness\n(per length)']),
    ]
    x = 0.66
    y = 3.62
    radius = 0.41
    for name, color, items in groups:
        left = x - radius - 0.08
        for item in items:
            ax.add_patch(Circle((x, y), radius, facecolor=lighten(color, 0.82), edgecolor=color, lw=1.6, zorder=2))
            ax.text(
                x, y, item,
                ha='center',
                va='center',
                fontsize=7.3,
                color=color,
                fontweight='bold',
                zorder=3,
                linespacing=1.1
            )
            x += 2 * radius + 0.1

        # Line and name above the modalities of the group
        right = x - radius - 0.04
        y_line = y - radius - 0.14
        ax.plot([left, right - 0.1], [y_line, y_line], color=color, lw=2.2, solid_capstyle='round')
        ax.text(
            (left + right - 0.1) / 2, y - radius - 0.22, name,
            ha='center',
            va='bottom',
            fontsize=10,
            color=color,
            fontweight='bold'
        )
        x += 0.2
    ax.text(11.75, 4.28, '* uses reference data', ha='right', va='top', fontsize=8.5, color=GREEN, style='italic')


# One SVM per modality
def _draw_classifiers(ax) -> None:
    title = 'One classifier per modality (same settings for all modalities)'
    ax.text(0.25, 5.05, title, fontsize=12, fontweight='bold', color=NAVY)
    _draw_arrow(ax, 5.95, 4.6, 5.95, 5.2)
    steps = [
        ('Harmonization', 'shifts between groups of controls\nremoved'),
        ('Control-referenced kernel', 'z-scores vs training controls,\nwide RBF kernel'),
        ('SVM', 'balanced sample weights, C = 1\nregular or multi-stage (cancer stage)'),
    ]
    for k, (head, text) in enumerate(steps):
        x = 0.25 + k * 3.95

        # Stack of three boxes
        for d in (0.1, 0.05):
            ax.add_patch(FancyBboxPatch(
                (x + d, 5.4 - d), 3.3, 0.95,
                boxstyle='round,pad=0,rounding_size=0.12',
                facecolor='white',
                edgecolor='#C9D6E8',
                lw=0.8,
                zorder=1
            ))
        _draw_box(ax, x, 5.4, 3.3, 0.95, '', size=9)
        ax.text(
            x + 1.65, 5.62, head,
            ha='center',
            va='center',
            fontsize=10,
            fontweight='bold',
            color='#1A1A1A',
            zorder=3
        )
        ax.text(
            x + 1.65, 6.03, text,
            ha='center',
            va='center',
            fontsize=8.5,
            color='#333333',
            zorder=3,
            linespacing=1.2
        )
        if k < 2:
            _draw_arrow(ax, x + 3.3, 5.87, x + 3.95, 5.87)
    ax.text(11.75, 6.62, '× 12 modalities', ha='right', fontsize=9, color='#555555', style='italic')


# Fusion and evaluation
def _draw_fusion(ax) -> None:
    ax.plot([9.85, 9.85, 5.95], [6.35, 6.72, 6.72], color='#333333', lw=1.4, zorder=1)
    _draw_arrow(ax, 5.95, 6.71, 5.95, 7.0)
    text = (
        'Additive fusion: decision functions standardized on the\n'
        'training controls, then averaged with equal weights'
    )
    _draw_box(ax, 3.2, 7.0, 5.5, 0.8, text, face='#FBEDEC', edge='#D98C86')
    _draw_arrow(ax, 5.95, 7.8, 5.95, 8.25)
    _draw_box(
        ax, 4.45, 8.25, 3.0, 0.6, 'Cancer score',
        face=lighten(RED, 0.25),
        edge=RED,
        size=11,
        weight='bold',
        color='white'
    )
    evaluations = [
        (0.25, 'Cross-validation', '14 folds, samples processed\ntogether left out together,\nin-house samples'),
        (9.3, 'Independent test', 'Trained on all in-house\nsamples, applied to\nGSE186007\n(32 cancers, 16 controls)'),
    ]
    for x, head, text in evaluations:
        _draw_box(ax, x, 7.0, 2.45, 1.85, '', face='#F4F4F4', edge='#BBBBBB')
        ax.text(x + 1.225, 7.28, head, ha='center', va='center', fontsize=10, fontweight='bold', zorder=3)
        ax.text(x + 1.225, 8.0, text, ha='center', va='center', fontsize=9, zorder=3, linespacing=1.3)


# Figure 8: overview of the method (no data), in inches from the top left corner
def methods_figure():
    fig = plt.figure(figsize=(WIDTH, 9.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, WIDTH), ylim=(9.3, 0))
    ax.axis('off')
    _draw_inputs(ax)
    _draw_modalities(ax)
    _draw_classifiers(ax)
    _draw_fusion(ax)
    finish(fig)
    return fig


# AUROC of cancer detection with and without the MSI features, by MSI status of the cancers
def _msi_contribution(ax, contribution: pd.DataFrame) -> None:
    names = {
        'MSI-H cancers': 'MSI-H',
        'MSS cancers': 'MSS',
        'Cancers, MSI status unknown': 'Unknown',
        'All cancers': 'All cancers',
    }
    t = contribution.iloc[::-1]
    labels = []
    for i, (name, r) in enumerate(t.iterrows()):
        before, after = r['without MSI'], r['with MSI']
        ax.plot([before, after], [i, i], color='#BBBBBB', lw=2, zorder=1)
        ax.scatter(before, i, s=42, color=GREY, zorder=2, label='without MSI' if i == 0 else None)
        ax.scatter(after, i, s=42, color=RED, zorder=3, label='with MSI' if i == 0 else None)
        ax.text(0.5 * (before + after), i + 0.16, f'p = {r["p (with vs without)"]:.2g}', ha='center', fontsize=8)
        labels.append(f'{names.get(name, name)}\n(n={int(r["n"])})')
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set(xlabel='AUROC (CV)', title='Cancer detection', ylim=(-0.6, len(t) - 0.2))
    ax.margins(x=0.15)
    ax.grid(axis='y', visible=False)
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.45, -0.16), ncol=2, handletextpad=0.1)


# AUROC of each modality for the MSI-H and the MSS cancers
def _modalities_by_subtype(ax, by_subtype: pd.DataFrame) -> None:
    t = by_subtype.sort_values('p', ascending=False)
    for i, (_, r) in enumerate(t.iterrows()):
        ax.plot([r['MSS'], r['MSI-H']], [i, i], color='#CCCCCC', lw=2, zorder=1)
        ax.text(
            1.01, i, f'p = {r["p"]:.2g}',
            transform=ax.get_yaxis_transform(),
            va='center',
            fontsize=8,
            fontweight='bold' if r['p'] < 0.05 else 'normal'
        )
    for status in ('MSS', 'MSI-H'):
        ax.scatter(t[status], np.arange(len(t)), s=34, color=GROUP_COLORS[status], zorder=3, label=status)
    ax.axvline(0.5, ls='--', color='#AAAAAA', lw=0.8)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t.index, fontsize=8)
    ax.set(xlabel='AUROC (CV)', title='Single modalities, by MSI status')
    ax.grid(axis='y', visible=False)
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.45, -0.16), ncol=2, handletextpad=0.1)


# msi_perf: labels (1: MSI-H, 0: MSS) and MSI scores of each cohort.
# by_subtype: one row per modality, columns MSI-H, MSS (AUROC vs controls) and p (label permutation).
def msi_figure(meta: pd.DataFrame, msi_perf: Dict[str, tuple], contribution: pd.DataFrame, by_subtype: pd.DataFrame):
    fig = plt.figure(figsize=(WIDTH, 9.2))
    gs = fig.add_gridspec(2, 1, hspace=0.36)

    # A: MSI score by group
    row = gs[0].subgridspec(1, 3, wspace=0.3, width_ratios=[1.7, 1, 1])
    ax = fig.add_subplot(row[0])
    status = np.where(meta.msi == '', 'MSI unknown', meta.msi)
    colors = dict(GROUP_COLORS)
    colors['MSI unknown'] = '#D9A0A0'
    plotting.group_comparison(
        ax,
        meta['msi_score'].to_numpy(),
        np.where(meta.group == 'Cancer', status, meta.group),
        order=['Control', 'Pregnant', 'MSS', 'MSI unknown', 'MSI-H'],
        colors=colors,
        ylabel='MSI score',
        comparisons=[('MSS', 'MSI-H'), ('Control', 'MSI-H')]
    )
    ax.tick_params(axis='x', labelsize=8.5)
    ax.set_title('MSI score by group')
    letter(ax, 'A')

    # B: ROC curve
    y = np.concatenate([labels for labels, _ in msi_perf.values()])
    scores = np.concatenate([values for _, values in msi_perf.values()])
    title = f'MSI-H ({int(np.sum(y))}) vs MSS ({int(np.sum(1 - y))})'
    ax = fig.add_subplot(row[1])
    auroc, lb, ub = stats.auroc_ci(y, scores)
    fpr, tpr, _ = roc_curve(y, scores)
    ax.plot(fpr, tpr, color=DARK, lw=2, label=f'AUROC = {auroc:.2f} [{lb:.2f}-{ub:.2f}]')
    ax.plot([0, 1], [0, 1], ls='--', color='#AAAAAA', lw=0.8)
    ax.set(xlabel='1 - specificity', ylabel='Sensitivity', title=title, xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(fontsize=8, loc='lower right')
    letter(ax, 'B')

    # C: precision-recall curve
    ax = fig.add_subplot(row[2])
    aupr, lb, ub = stats.aupr_ci(y, scores)
    precision, recall, _ = precision_recall_curve(y, scores)
    ax.plot(recall, precision, color=DARK, lw=2, label=f'AUPR = {aupr:.2f} [{lb:.2f}-{ub:.2f}]')
    ax.axhline(np.mean(y), ls='--', color='#AAAAAA', lw=0.8)
    ax.set(xlabel='Recall', ylabel='Precision', title=title, xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(fontsize=8, loc='lower left')
    letter(ax, 'C')

    # D: MSI score and tumor fraction
    row = gs[1].subgridspec(1, 3, wspace=0.42, width_ratios=[1, 0.9, 1.1])
    ax = fig.add_subplot(row[0])
    known_tf = ((meta.group == 'Cancer') & np.isfinite(meta.tf)).to_numpy()
    subtypes = [
        ('MSS', 'MSS', GROUP_COLORS['MSS']),
        ('MSI unknown', 'Unknown', '#BBBBBB'),
        ('MSI-H', 'MSI-H', GROUP_COLORS['MSI-H']),
    ]
    for subtype, label, color in subtypes:
        mask = known_tf & (status == subtype)
        ax.scatter(
            meta.tf[mask], meta.msi_score[mask],
            color=color,
            s=22,
            alpha=0.85,
            edgecolor='white',
            lw=0.3,
            label=f'{label} (n={mask.sum()})'
        )
    ax.set_xscale('symlog', linthresh=0.01)
    ax.set(xlabel='ichorCNA tumor fraction', ylabel='MSI score', title='MSI score and tumor fraction')
    ax.legend(fontsize=8)
    letter(ax, 'D')

    # E: contribution of the MSI features to cancer detection
    ax = fig.add_subplot(row[1])
    _msi_contribution(ax, contribution)
    letter(ax, 'E', dx=60)

    # F: other modalities, by MSI status
    ax = fig.add_subplot(row[2].subgridspec(1, 2, width_ratios=[0.42, 1], wspace=0)[1])
    _modalities_by_subtype(ax, by_subtype)
    letter(ax, 'F', dx=145)
    finish(fig)
    return fig


# MSI scores of both cohorts, each relative to its own controls
def _msi_scores_by_cohort(ax, table: pd.DataFrame) -> None:
    colors = {
        'Control': BLUE,
        'MSS': GROUP_COLORS['MSS'],
        'MSI unknown': '#999999',
        'MSI-H': GROUP_COLORS['MSI-H'],
        'Control (external)': BLUE,
        'Cancer (external)': RED,
    }
    order = list(colors)
    plotting.group_comparison(
        ax, table['msi_score'], table['group'], order,
        colors=colors,
        ylabel='MSI score',
        comparisons=[('Control (external)', 'Cancer (external)')]
    )
    labels = []
    for g in order:
        labels.append(f'{g.replace(" (external)", "")}\n(n = {np.sum(table["group"] == g)})')
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.axvline(3.55, color='#999999', ls='--', lw=1)
    for x, cohort in [(1.5, 'In-house cohort'), (4.5, 'Independent cohort (GSE186007)')]:
        ax.text(
            x, -0.2, cohort,
            transform=ax.get_xaxis_transform(),
            ha='center',
            fontsize=10.5,
            fontweight='bold'
        )


# Excess of deletions by motif (rows) in each sample (columns), controls first
def _motif_heatmap(ax, Z: pd.DataFrame, n_controls: int):
    n = len(Z)
    im = ax.imshow(
        Z.T.to_numpy(dtype=float),
        cmap=plotting.DIVERGING,
        vmin=-5,
        vmax=5,
        aspect='auto',
        interpolation='nearest'
    )
    ax.axvline(n_controls - 0.5, color='white', lw=5)
    ax.set_yticks(range(Z.shape[1]))
    ax.set_yticklabels(Z.columns, fontsize=9)
    ax.set_xticks(range(n))
    ax.set_xticklabels([sample_id.split('_')[0] for sample_id in Z.index], rotation=90, fontsize=8)
    ax.tick_params(length=0)
    ax.grid(False)
    groups = [
        ((n_controls - 1) / 2, f'Controls (n = {n_controls})', BLUE),
        (n_controls + (n - n_controls - 1) / 2, f'Cancers (n = {n - n_controls})', RED),
    ]
    for x, text, color in groups:
        ax.text(x, -0.75, text, ha='center', va='bottom', fontsize=9.5, color=color, fontweight='bold')
    return im


# MSI in the independent cohort (GSE186007). table: output of external.msi_table.
# inhouse_excess, external_excess: outputs of msi_motifs.excess_by_stratum, each cohort relative to its own controls.
def external_msi_figure(table: pd.DataFrame, inhouse_excess: pd.DataFrame, external_excess: pd.DataFrame):
    fig = plt.figure(figsize=(WIDTH, 11.2))

    # A: MSI scores of both cohorts
    ax = fig.add_axes([0.065, 0.64, 0.92, 0.32])
    _msi_scores_by_cohort(ax, table)
    _bold_title(ax, 'MSI score, relative to the controls of each cohort', fontsize=12.5)
    letter(ax, 'A')

    # Samples of the independent cohort, sorted by MSI score
    samples = table[table['external']]
    controls = samples[~samples['cancer']].sort_values('msi_score')
    cancers = samples[samples['cancer']].sort_values('msi_score')
    ids = list(controls['sample_id']) + list(cancers['sample_id'])

    # B: excess of deletions by motif, in standard deviations of the controls
    motifs = list(external_excess.columns)
    reference = external_excess.loc[list(controls['sample_id']), motifs]
    Z = (external_excess.loc[ids, motifs] - reference.mean()) / reference.std()
    ax = fig.add_axes([0.105, 0.115, 0.535, 0.39])
    im = _motif_heatmap(ax, Z, len(controls))
    _bold_title(ax, 'Independent cohort: deletions by motif (samples sorted by MSI score)', fontsize=12.5, pad=24)
    letter(ax, 'B', dy=24)
    ax_cb = fig.add_axes([0.25, 0.028, 0.25, 0.013])
    cb = fig.colorbar(im, cax=ax_cb, orientation='horizontal', extend='both', ticks=[-5, -2.5, 0, 2.5, 5])
    cb.outline.set_visible(False)
    cb.set_label('Deletions, in standard deviations of the controls', fontsize=9, labelpad=3)
    ax_cb.xaxis.set_label_position('top')

    # C: same motifs, sample with the highest score and in-house groups
    ax = fig.add_axes([0.70, 0.115, 0.285, 0.39])
    ys = np.arange(len(motifs))
    low, high = np.nanquantile(reference, [0.05, 0.95], axis=0)
    ax.barh(
        ys, high - low,
        left=low,
        height=0.72,
        color=lighten(BLUE, 0.75),
        zorder=1,
        label='External controls (5-95%)'
    )
    group = table.set_index('sample_id')['group']
    for g in ('MSS', 'MSI-H'):
        members = [sample_id for sample_id in inhouse_excess.index if group.get(sample_id) == g]
        ax.scatter(
            inhouse_excess.loc[members, motifs].mean(), ys,
            marker='D',
            s=34,
            color=GROUP_COLORS[g],
            edgecolor='white',
            lw=0.5,
            zorder=3,
            label=f'In-house {g} (mean)'
        )
    top = cancers.iloc[-1]
    ax.scatter(
        external_excess.loc[top['sample_id'], motifs], ys,
        s=48,
        color=DARK,
        edgecolor='white',
        lw=0.6,
        zorder=4,
        label=f'{top["sample_id"].split("_")[0]} (stage {top["stage"]})'
    )
    ax.axvline(0, color='#555555', lw=0.8)
    ax.set(ylim=(len(motifs) - 0.5, -0.5), yticks=ys, xlabel='Excess of deletions (%)')
    ax.set_yticklabels([])
    ax.grid(axis='y', visible=False)
    _bold_title(ax, 'Highest sample vs our MSI-H cancers', fontsize=12.5)
    ax.legend(
        fontsize=8.5,
        loc='upper center',
        bbox_to_anchor=(0.45, -0.09),
        ncol=2,
        columnspacing=1.2,
        handletextpad=0.4
    )
    letter(ax, 'C', dx=6)
    finish(fig)
    return fig


# Samples above the MSI cut-off: mean + 3 SD of the external controls (table: output of external.msi_table)
def external_msi_status_figure(table: pd.DataFrame):
    above, below = GROUP_COLORS['MSI-H'], '#8A8FA3'
    samples = table[table['external']].sort_values('msi_score', ascending=False)
    cancers = samples[samples['cancer']].reset_index(drop=True)
    controls = samples[~samples['cancer']].reset_index(drop=True)
    cutoff = controls['msi_score'].mean() + 3 * controls['msi_score'].std()
    gridspec_kw = dict(width_ratios=[1, 2.6], wspace=0.06)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), sharey=True, gridspec_kw=gridspec_kw)

    # In-house cohort
    rng = np.random.default_rng(0)
    labels = []
    for i, g in enumerate(('Control', 'MSS', 'MSI-H')):
        v = table.loc[table['group'] == g, 'msi_score'].to_numpy()
        x = i + rng.uniform(-0.25, 0.25, len(v))
        ax1.scatter(x, v, s=24, color=np.where(v > cutoff, above, below), edgecolor='white', lw=0.4, zorder=3)
        labels.append(f'{g}\n(n={len(v)})\n{np.sum(v > cutoff)} above')
    ax1.set_xticks(range(3))
    ax1.set_xticklabels(labels)
    ax1.set(
        xlim=(-0.6, 2.6),
        ylabel='MSI score (relative to the controls of each cohort)',
        title='In-house cohort: known status'
    )
    ax1.grid(axis='x', visible=False)

    # Independent cohort: cancers, then controls
    start = len(cancers) + 1.5
    x_cancers = np.arange(len(cancers))
    x_controls = start + np.arange(len(controls))
    for x, t in ((x_cancers, cancers), (x_controls, controls)):
        color = np.where(t['msi_score'] > cutoff, above, below)
        ax2.vlines(x, 0, t['msi_score'], color=color, lw=2)
        ax2.scatter(x, t['msi_score'], s=42, color=color, edgecolor='white', lw=0.5, zorder=3)
    cancer_names = [sample_id.split('_')[0] for sample_id in cancers['sample_id']]
    control_names = [sample_id.split('_')[0] for sample_id in controls['sample_id']]
    labels = [f'{name} ({stage})' for name, stage in zip(cancer_names, cancers['stage'])]
    ax2.set_xticks(np.concatenate([x_cancers, x_controls]))
    ax2.set_xticklabels(labels + control_names, rotation=90, fontsize=8)
    ax2.set_xlim(-1, start + len(controls) + 0.5)
    ax2.grid(axis='x', visible=False)
    ax2.axvline(len(cancers) + 0.2, color='#BBBBBB', lw=1)
    ax2.axhline(0, color='#555555', lw=0.8)
    ax2.text((len(cancers) - 1) / 2, 2.1, f'Cancers (stage), n={len(cancers)}', ha='center', fontsize=10)
    ax2.text(start + (len(controls) - 1) / 2, 2.1, f'Controls, n={len(controls)}', ha='center', fontsize=10)
    for i in np.flatnonzero(cancers['msi_score'] > cutoff):
        ax2.annotate(
            f'{cancer_names[i]}: probable MSI-H',
            (i, cancers['msi_score'][i]),
            xytext=(9, 0),
            textcoords='offset points',
            va='center',
            fontsize=10
        )
    ax2.set_title('GSE186007: predicted from the MSI score (no clinical status available)')

    # Cut-off
    ax1.set_ylim(-0.35, 2.25)
    for ax in (ax1, ax2):
        ax.axhline(cutoff, ls='--', color='#444444', lw=1)
    ax2.text(
        len(cancers) - 0.2, cutoff + 0.025, f'Cut-off {cutoff:.2f} (external controls: mean + 3 SD)',
        fontsize=8.5,
        color='#444444',
        ha='right'
    )
    handles = [Line2D([], [], ls='', marker='o', color=color, ms=7) for color in (above, below)]
    ax2.legend(
        handles,
        ['Above the cut-off', 'Below: undetermined, not proof of MSS'],
        fontsize=9,
        loc='upper right',
        bbox_to_anchor=(0.64, 0.88)
    )
    return fig


# Difference between MSI-H and MSS cancers for the first motifs of the table
def _motif_differences(ax, table: pd.DataFrame, n_rows: int) -> None:
    rows = table.head(n_rows)[::-1].reset_index(drop=True)
    for i, r in rows.iterrows():
        color = GROUP_COLORS['MSI-H'] if r['motif'] == 'A' else '#8A8FA3'
        ax.plot([r['ci_low'], r['ci_high']], [i, i], color=color, lw=1.8)
        ax.plot(r['difference'], i, 'o', ms=7, color=color)
    ax.axvline(0, color='#555555', lw=0.8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows['label'])
    ax.grid(axis='y', visible=False)
    ax.set(
        xlabel='Excess deletions, MSI-H minus MSS\n(percentage points, 95% CI)',
        title=f'Motifs that differ the most\n(top {len(rows)} of {len(table)})'
    )


# Excess of deletions of each sample for a few motifs
def _motif_samples(ax, counts: pd.DataFrame, motifs: List[str], groups: Dict[str, Sequence[str]],
                   rng: np.random.Generator) -> None:
    excess = excess_deletions(counts, 'motif')
    labels = []
    for i, motif in enumerate(motifs):
        for j, g in enumerate(('Control', 'MSS', 'MSI-H')):
            x = i + (j - 1) * 0.27
            v = excess.loc[list(groups[g]), motif].to_numpy()
            ax.scatter(
                x + rng.uniform(-0.08, 0.08, len(v)), v,
                s=13,
                color=GROUP_COLORS[g],
                alpha=0.75,
                edgecolor='white',
                lw=0.3,
                label=g if i == 0 else None,
                zorder=3
            )
            mean = np.nanmean(v)
            ax.plot([x - 0.11, x + 0.11], [mean, mean], color='#222222', lw=2, zorder=4)
        label = motif_label(motif)
        if len(motif) > 1:
            label = label.replace('/', '/\n')
        labels.append(label)
    ax.axhline(0, ls='--', color='#777777', lw=0.9)
    ax.set_yscale('symlog', linthresh=50)
    ticks = [-50, 0, 50, 100, 200, 400]
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(tick) for tick in ticks])
    ax.minorticks_off()
    ax.set_xticks(range(len(motifs)))
    ax.set_xticklabels(labels)
    ax.grid(axis='x', visible=False)
    ax.legend(loc='upper right', fontsize=9, markerscale=1.8)
    ax.set(
        ylabel='Excess deletions vs expected at the same loci (%)',
        title=f'Each sample, {len(motifs)} top motifs\n(line: mean)'
    )


# Average excess of deletions of the A/T repeats by length, with a bootstrap CI
def _homopolymer_lengths(ax, counts: pd.DataFrame, groups: Dict[str, Sequence[str]], rng: np.random.Generator) -> None:
    by_length = excess_deletions(counts[(counts['motif'] == 'A') & (counts['ref'] <= 30)], 'ref')
    for g in ('Control', 'MSS', 'MSI-H'):
        v = by_length.loc[list(groups[g])].to_numpy()
        resampled = v[rng.integers(0, len(v), (3000, len(v)))]
        low, high = np.quantile(np.mean(resampled, axis=1), [0.025, 0.975], axis=0)
        color = GROUP_COLORS[g]
        ax.fill_between(by_length.columns, low, high, color=color, alpha=0.18, lw=0)
        ax.plot(by_length.columns, np.mean(v, axis=0), '-o', ms=4, color=color, label=f'{g} (n={len(v)})')
    ax.axhline(0, ls='--', color='#777777', lw=0.9)
    ax.legend(fontsize=9)
    ax.set(
        xlabel='Length of the A/T repeat (bp)',
        ylabel='Excess deletions (%)',
        title='A/T repeats, by length\n(mean, 95% CI)'
    )


# Deletions by microsatellite motif in MSI-H and MSS cancers (counts and table: outputs of msi_motifs)
def msi_motif_figure(counts: pd.DataFrame, table: pd.DataFrame, groups: Dict[str, Sequence[str]], n_rows: int = 15,
                     n_top: int = 6):
    rng = np.random.default_rng(0)
    gridspec_kw = dict(width_ratios=[1, 1.45, 1], wspace=0.28)
    fig, axs = plt.subplots(1, 3, figsize=(18, 6), gridspec_kw=gridspec_kw)
    _motif_differences(axs[0], table, n_rows)
    _motif_samples(axs[1], counts, list(table['motif'][:n_top]), groups, rng)
    _homopolymer_lengths(axs[2], counts, groups, rng)
    for ax, label in zip(axs, 'ABC'):
        letter(ax, label)
    text = (
        'Deletions of at least 3 repeat units. Expected: rate at the same loci in the '
        f'{len(groups["Control"])} controls. Motifs on either strand and in any phase are merged.'
    )
    fig.text(0.5, -0.03, text, ha='center', fontsize=9.5, color='#444444')
    return fig


# Odds ratios of each modality given the others, and of the others given it
def _complementarity_plot(ax, t: pd.DataFrame) -> None:
    ys = np.arange(len(t))
    for kind, color in [('others_given_it', DARK), ('it_given_others', ORANGE)]:
        face_colors = [color if p < 0.05 else 'white' for p in t[f'{kind}_p_permutation']]
        ax.scatter(t[f'{kind}_odds_ratio_per_sd'], ys, s=40, color=face_colors, edgecolor=color, lw=1.2, zorder=3)
    ax.legend(
        handles=[
            Line2D([], [], marker='o', ls='', color=DARK, label='the others, given it'),
            Line2D([], [], marker='o', ls='', color=ORANGE, label='it, given the others'),
            Line2D([], [], marker='o', ls='', mfc='white', mec='#555555', label='p ≥ 0.05'),
        ],
        fontsize=8,
        loc='upper center',
        bbox_to_anchor=(0.3, -0.13),
        ncol=3,
        handletextpad=0.1,
        columnspacing=1
    )
    ax.set_xscale('log')
    ax.axvline(1, color='#333333', lw=0.8)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
    ax.set_xticklabels(['0.5', '1', '2', '5', '10', '20', '50'])
    ax.minorticks_off()
    ax.set_yticks(ys)
    ax.set_yticklabels(t.index, fontsize=8.5)
    ax.set(xlabel='Odds ratio for cancer, per SD of score (CV)', title='Information added by:')
    ax.grid(axis='y', visible=False)


def synergy_figure(synergy: Dict[str, pd.DataFrame], table: pd.DataFrame, complementarity: pd.DataFrame,
                   design_cv: pd.DataFrame, reference: str):
    fig = plt.figure(figsize=(WIDTH, 10.6))
    gs = fig.add_gridspec(2, 1, hspace=0.34, height_ratios=[1, 1.05])

    # A: subsets of modalities
    row = gs[0].subgridspec(1, 3, wspace=0.12, width_ratios=[1.35, 1.55, 1])
    ax = fig.add_subplot(row[0])
    _subset_curve(ax, synergy, [DARK, RED])
    ax.set_title('All 4,095 subsets (mean, 5-95%)')
    ax.legend(loc='lower right', fontsize=8)
    letter(ax, 'A')

    # B-C: effect of removing each modality, and gain of the full model over each modality
    order = table.sort_values('loss_cv').index
    ys = np.arange(len(order))
    ax_loss = fig.add_subplot(row[1].subgridspec(1, 2, width_ratios=[0.55, 1], wspace=0)[1])
    ax_gain = fig.add_subplot(row[2])
    settings = [(ax_loss, 'loss', 'Loss when it is removed'), (ax_gain, 'gain', 'Gain of the full model over it')]
    datasets = [('cv', DARK, 'Cross-validation'), ('test', RED, 'Test set (GSE186007)')]
    for ax, key, title in settings:
        for k, (dataset, color, label) in enumerate(datasets):
            values = table.loc[order, f'{key}_{dataset}']
            ax.barh(ys + 0.2 - 0.4 * k, values, height=0.38, color=color, label=label)
        ax.set_yticks(ys)
        ax.set_yticklabels(order if key == 'loss' else [''] * len(order), fontsize=8.5)
        ax.axvline(0, color='#333333', lw=0.8)
        ax.grid(axis='y', visible=False)
        ax.set(xlabel='Difference in AUROC', title=title)
    ax_gain.legend(
        fontsize=8,
        loc='upper center',
        bbox_to_anchor=(0.45, -0.13),
        ncol=2,
        handlelength=1.4,
        columnspacing=1
    )
    letter(ax_loss, 'B', dx=100)
    letter(ax_gain, 'C', dx=0)

    # D: information added by each modality
    row = gs[1].subgridspec(1, 2, wspace=0.06, width_ratios=[1, 1.15])
    ax = fig.add_subplot(row[0].subgridspec(1, 2, width_ratios=[0.42, 1], wspace=0)[1])
    t = complementarity['Cross-validation'].sort_values('it_given_others_odds_ratio_per_sd')
    _complementarity_plot(ax, t)
    letter(ax, 'D', dx=135)

    # E: design choices
    ax = fig.add_subplot(row[1].subgridspec(1, 2, width_ratios=[0.72, 1], wspace=0)[1])
    _forest(ax, design_cv, reference, 'One design choice changed (CV)')
    letter(ax, 'E', dx=175)
    finish(fig)
    return fig


# Name of a weighting scheme, as shown in the figure
def _scheme_label(name: str) -> str:
    name = name.replace('l2-norm', 'ℓ2-norm')
    name = name.replace(' (main model)', '\n(main model)')
    name = name.replace(' x ', ' × ')
    name = name.replace('training batches', 'folds')
    name = name.replace('different batches only', 'different folds only')
    return name


# Weight (%) of each kernel (columns) in each scheme (rows)
def _weight_heatmap(ax, W: pd.DataFrame, modality_names: Sequence[str]) -> None:
    im = ax.imshow(100 * W, cmap='YlGnBu', vmin=0, vmax=25, aspect='auto')
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):
            weight = W.iat[i, j]
            color = 'white' if weight > 0.15 else '#222222'
            ax.text(j, i, f'{100 * weight:.0f}', ha='center', va='center', fontsize=8, color=color)
    ax.set_xticks(range(W.shape[1]))
    ax.set_xticklabels(modality_names, rotation=28, ha='right', fontsize=8)
    ax.set_yticks(range(W.shape[0]))
    ax.set_yticklabels([_scheme_label(name) for name in W.index], fontsize=8.5)
    ax.grid(False)
    ax.set_title('Weight of each kernel (%, mean over the training folds)')
    cb = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.outline.set_visible(False)


# Total weight (%) given to useless kernels by each scheme (colors: schemes that are not supervised)
def _useless_weights(ax, useless: pd.DataFrame, colors: Dict[str, str]) -> None:
    t = useless.sort_values('weight_on_useless', ascending=False)
    ys = np.arange(len(t))
    ax.barh(ys, 100 * t['weight_on_useless'], color=[colors.get(name, ORANGE) for name in t.index], height=0.65)
    for i, weight in enumerate(t['weight_on_useless']):
        ax.text(100 * weight + 1, i, f'{100 * weight:.0f}', va='center', fontsize=8)
    ax.set_yticks(ys)
    ax.set_yticklabels([_scheme_label(name) for name in t.index], fontsize=8)
    ax.grid(axis='y', visible=False)
    ax.set(xlabel='Weight on useless kernels (%)', title='Useless kernels added', xlim=(0, 58))


# AUROC of the MSI-aware weights, compared with the same weights after shuffling the MSI labels
def _msi_aware_aurocs(ax, msi_aware: pd.DataFrame, unsupervised_auroc: float) -> None:
    t = msi_aware.sort_values('cv_global')
    ys = np.arange(len(t))
    ax.barh(
        ys, t.shuffled_global_hi - t.shuffled_global_lo,
        left=t.shuffled_global_lo,
        color='#DDDDDD',
        height=0.55,
        label='shuffled MSI labels (95%)'
    )
    ax.scatter(t.cv_global, ys, color=GROUP_COLORS['MSI-H'], s=34, zorder=3, label='true MSI labels')
    ax.axvline(unsupervised_auroc, ls='--', color=DARK, lw=0.9)
    ax.set_yticks(ys)
    ax.set_yticklabels([_scheme_label(name) for name in t.version], fontsize=8)
    ax.grid(axis='y', visible=False)
    ax.set(xlabel='AUROC (CV)', title='MSI-aware (U: unsupervised)', ylim=(-0.6, len(t) - 0.4))
    ax.legend(
        fontsize=8,
        loc='upper center',
        bbox_to_anchor=(0.1, -0.15),
        ncol=2,
        handletextpad=0.4,
        columnspacing=1
    )


def mkl_figure(schemes: pd.DataFrame, weights: pd.DataFrame, random_weights: np.ndarray, useless: pd.DataFrame,
               msi_aware: pd.DataFrame, modality_names: Sequence[str]):
    main = 'One SVM per modality, averaged (main model)'
    unsupervised = 'Unsupervised (paper)'
    equal = 'Equal weights'

    # Cross-validation: AUROC over all case-control pairs
    t = schemes[schemes.combination == 'product']
    t = t.drop(columns=['cv', 'cv_lb', 'cv_ub'])
    t = t.rename(columns={'cv_global': 'cv', 'cv_global_lb': 'cv_lb', 'cv_global_ub': 'cv_ub'})
    svm = t[t.classifier == 'SVM'].set_index('scheme')
    msvm = t[t.classifier == 'MSVM'].set_index('scheme')

    # Main model, unsupervised and equal weights first, then the others by decreasing AUROC
    order = [main, unsupervised, equal]
    for name in svm.cv.sort_values(ascending=False).index:
        if name not in order:
            order.append(name)
    svm = svm.loc[order]
    msvm = msvm.loc[order]

    fig = plt.figure(figsize=(WIDTH, 13.6))
    gs = fig.add_gridspec(3, 1, hspace=0.42, height_ratios=[1.3, 1.1, 0.95])

    # A-B: performance of each scheme
    row = gs[0].subgridspec(1, 3, width_ratios=[0.5, 1, 1], wspace=0.1)
    x_mins = [min(t['cv_lb'].min(), 0.75), msvm['test_lb'].min()]
    for k, (key, title) in enumerate([('cv', 'Cross-validation (in-house)'), ('test', 'Test set (GSE186007)')]):
        ax = fig.add_subplot(row[k + 1])
        series = []
        for q, color, marker, label in [(svm, DARK, 'o', 'Regular SVM'), (msvm, ORANGE, 's', 'Multi-stage SVM')]:
            series.append({
                'x': q[key],
                'lb': q[f'{key}_lb'],
                'ub': q[f'{key}_ub'],
                'color': color,
                'marker': marker,
                'label': label,
            })
        labels = [_scheme_label(name) for name in order] if k == 0 else [''] * len(order)
        _points(ax, labels, series, 'AUROC (95% CI)', title)
        ax.axvline(svm.loc[unsupervised, key], ls='--', color=DARK, lw=0.9)
        ax.axhspan(len(order) - 3.5, len(order) - 0.4, color='#F3F3F3', zorder=0)
        ax.set_xlim(np.floor(20 * x_mins[k]) / 20, 1.0)
        if k == 0:
            ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(1.05, -0.1), ncol=2)
        letter(ax, 'AB'[k], dx=165 if k == 0 else 0)

    # C: weights of the kernels
    ax = fig.add_subplot(gs[1].subgridspec(1, 2, width_ratios=[0.2, 1], wspace=0)[1])
    _weight_heatmap(ax, weights[order[1:]].T, modality_names)
    letter(ax, 'C', dx=165)

    # D: random weightings
    row = gs[2].subgridspec(1, 3, wspace=0.14, width_ratios=[0.95, 1.3, 1.4])
    ax = fig.add_subplot(row[0])
    ax.hist(random_weights, bins=30, color='#C9CCD6')
    top = ax.get_ylim()[1]
    ax.axvline(svm.cv[unsupervised], color=DARK, lw=1.8, label='unsupervised')
    ax.axvline(svm.cv[order[3]], color=ORANGE, lw=1.8, label='best supervised')
    ax.axvline(svm.cv[main], color=BEST_COLOR, lw=1.8, label='main model')
    ax.set(
        xlabel='AUROC (CV)',
        ylabel='Number of weightings',
        title='500 random weightings',
        ylim=(0, 1.35 * top)
    )
    ax.legend(fontsize=8, loc='upper left')
    letter(ax, 'D')

    # E: useless kernels
    ax = fig.add_subplot(row[1].subgridspec(1, 2, width_ratios=[0.85, 1], wspace=0)[1])
    _useless_weights(ax, useless, {unsupervised: DARK, equal: GREY})
    letter(ax, 'E', dx=133)

    # F: MSI-aware weights
    ax = fig.add_subplot(row[2].subgridspec(1, 2, width_ratios=[0.8, 1], wspace=0)[1])
    _msi_aware_aurocs(ax, msi_aware[msi_aware.classifier == 'SVM'], svm.cv[unsupervised])
    letter(ax, 'F', dx=100)
    finish(fig)
    return fig


def benchmark_figure(dataset, scores: Dict[str, np.ndarray], table: pd.DataFrame, operating: Dict[str, pd.DataFrame],
                     ichor: pd.DataFrame, reference: str, ichor_reference: str):
    fig = plt.figure(figsize=(WIDTH, 16.))
    outer = fig.add_gridspec(2, 1, hspace=0.55, height_ratios=[1.15, 2.1])
    inner = outer[1].subgridspec(2, 1, hspace=0.42, height_ratios=[0.95, 1.05])

    # A-B: ROC and precision-recall curves, with the legends below the axes
    row = outer[0].subgridspec(1, 2, wspace=0.2)
    ax_roc = fig.add_subplot(row[0])
    ax_pr = fig.add_subplot(row[1])
    plotting.roc_pr_curves(ax_roc, ax_pr, dataset.y, scores, highlight=reference)
    ax_roc.set(xlabel='1 - specificity', ylabel='Sensitivity', title='Cross-validation: ROC')
    ax_pr.set(xlabel='Recall', ylabel='Precision', title='Cross-validation: precision-recall')
    for ax, title in ((ax_roc, 'AUROC [95% CI]'), (ax_pr, 'AUPR [95% CI]')):
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), fontsize=8, title=title, title_fontsize=8.5)
    letter(ax_roc, 'A')
    letter(ax_pr, 'B')

    # C-E: sensitivity by stage
    row = inner[0].subgridspec(1, len(operating), wspace=0.1)
    first = None
    for k, (name, t) in enumerate(operating.items()):
        ax = fig.add_subplot(row[k], sharey=first)
        if first is None:
            first = ax
        plotting.sensitivity_plot(ax, t, title=f'{name}, cross-validation')
        labels = []
        for tick in ax.get_xticklabels():
            label = tick.get_text().replace('All stages', 'All').replace('Stage ', '').replace('Unknown', 'NA')
            labels.append(label)
        ax.set_xticklabels(labels, fontsize=8)
        ax.legend(fontsize=8, loc='upper left', labelspacing=0.2, handlelength=1.2)
        ax.set(ylim=(0, 1.3), yticks=np.arange(0, 1.01, 0.2))
        if k > 0:
            ax.set_ylabel('')
            ax.tick_params(labelleft=False)
        letter(ax, 'CDE'[k], dx=34 if k == 0 else 0)

    # F: AUROC of each method
    row = inner[1].subgridspec(1, 2, wspace=0.14, width_ratios=[1, 1.1])
    ax = fig.add_subplot(row[0].subgridspec(1, 2, width_ratios=[0.55, 1], wspace=0)[1])
    _forest(ax, table, reference, 'Cross-validation (p: vs multi-stage SVM)')
    labels = []
    for tick in ax.get_yticklabels():
        labels.append(tick.get_text().replace(' (multi-stage SVM)', ', multi-stage').replace(' (CARSVM)', ', CARSVM'))
    ax.set_yticklabels(labels, fontsize=8.5)
    letter(ax, 'F', dx=140)

    # G: comparison with ichorCNA on the same samples
    ax = fig.add_subplot(row[1].subgridspec(1, 2, width_ratios=[0.55, 1], wspace=0)[1])
    labels = [f'{name}\n({int(r.cancers)} vs {int(r.controls)})' for name, r in ichor.iterrows()]
    series = []
    for name, color in [(ichor_reference, BEST_COLOR), ('ichorCNA', DARK)]:
        series.append({
            'x': ichor[name],
            'lb': ichor[f'{name} lb'],
            'ub': ichor[f'{name} ub'],
            'color': color,
            'label': name,
        })
    series[1]['text'] = [f'p = {p:.2g}' for p in ichor['p']]
    title = f'ichorCNA vs {ichor_reference}, same samples'
    _points(ax, labels, series, 'AUROC (95% CI)', title, reference=0.5)
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.45, -0.13), ncol=2)
    letter(ax, 'G', dx=115)
    finish(fig)
    return fig
