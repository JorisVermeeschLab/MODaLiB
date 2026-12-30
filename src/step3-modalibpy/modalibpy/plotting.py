from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.stats
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize, to_rgb, to_rgba
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import precision_recall_curve

from .stats import aupr_ci, format_p, stratified_auroc_ci, stratified_roc_curve


GROUP_COLORS = {
    'Control': '#3A6EA5',
    'Cancer': '#C8423C',
    'Pregnant': '#8C5FBF',
    'MSI-H': '#E07B39',
    'MSS': '#4C9A8E',
}
STAGE_COLORS = {
    'I': '#F4C7A1',
    'II': '#E99A6B',
    'III': '#D1603D',
    'IV': '#8E2C1F',
    'Unknown': '#B0B0B0',
    'All': '#5B3A6B',
}
STAGE_LABELS = {1.0: 'I', 2.0: 'II', 3.0: 'III', 4.0: 'IV'}
METHOD_COLORS = [
    '#1B1B3A', '#C8423C', '#3A6EA5', '#E07B39', '#4C9A8E', '#8C5FBF', '#D4A017',
    '#6B8E23', '#A0522D', '#2F4F4F', '#B565A7', '#5F9EA0', '#808000',
]

# Best approach of a comparison
BEST_COLOR = '#2E8B57'

DIVERGING = LinearSegmentedColormap.from_list('modalib', ['#2B5C8A', '#9DC3E6', '#F7F7F7', '#F4A582', '#B2182B'])


def set_style() -> None:
    matplotlib.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 10,
        'axes.titlesize': 11,
        'axes.titleweight': 'bold',
        'axes.labelsize': 10,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 0.8,
        'axes.grid': True,
        'grid.color': '#E6E6E6',
        'grid.linewidth': 0.6,
        'axes.axisbelow': True,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.frameon': False,
        'legend.fontsize': 9,
        'figure.dpi': 110,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
    })


def panel_label(ax, label: str, x: float = -0.14, y: float = 1.06) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=14, fontweight='bold', va='bottom', ha='left')


def stage_label(stage: float) -> str:
    return STAGE_LABELS.get(stage, 'Unknown')


def lighten(color, amount: float = 0.5):
    c = np.asarray(to_rgb(color))
    return tuple(c + (1 - c) * amount)


def add_bracket(ax, x1: float, x2: float, y: float, text: str, h: Optional[float] = None, fontsize: int = 9) -> None:
    if h is None:
        h = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.02
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color='#333333', lw=0.9, clip_on=False)
    ax.text(0.5 * (x1 + x2), y + 1.5 * h, text, ha='center', va='bottom', fontsize=fontsize)


def group_comparison(ax, values: np.ndarray, groups: np.ndarray, order: Sequence[str],
                     colors: Optional[Dict[str, str]] = None, ylabel: str = '',
                     comparisons: Optional[List[tuple]] = None, test: str = 'mannwhitney', point_size: float = 12,
                     jitter: float = 0.18, random_state: int = 0) -> Dict[tuple, float]:
    if colors is None:
        colors = GROUP_COLORS
    rng = np.random.default_rng(random_state)
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups, dtype=object)
    order = list(order)
    data = [values[(groups == g) & np.isfinite(values)] for g in order]

    # Half-violin, box and jittered points of each group
    for i, (g, v) in enumerate(zip(order, data)):
        if len(v) == 0:
            continue
        c = colors.get(g, '#777777')
        if len(v) > 2:
            parts = ax.violinplot([v], positions=[i], widths=0.8, showextrema=False)
            for body in parts['bodies']:
                vertices = body.get_paths()[0].vertices
                vertices[:, 0] = np.clip(vertices[:, 0], -np.inf, i)
                body.set_facecolor(lighten(c, 0.55))
                body.set_edgecolor('none')
                body.set_alpha(0.9)
        ax.boxplot(
            [v],
            positions=[i + 0.12],
            widths=0.12,
            showfliers=False,
            patch_artist=True,
            boxprops=dict(facecolor='white', edgecolor=c, lw=1.1),
            medianprops=dict(color=c, lw=1.6),
            whiskerprops=dict(color=c, lw=1),
            capprops=dict(color=c, lw=1)
        )
        x = i + 0.3 + rng.uniform(-jitter, jitter, len(v)) * 0.6
        ax.scatter(x, v, s=point_size, color=c, alpha=0.75, edgecolor='white', linewidth=0.3, zorder=3)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f'{g}\n(n={len(v)})' for g, v in zip(order, data)])
    ax.set_ylabel(ylabel)
    ax.grid(axis='x', visible=False)

    # By default, the first group is compared with each of the others
    if comparisons is None:
        comparisons = [(order[0], g) for g in order[1:]]

    # Range of the values
    non_empty = [v for v in data if len(v) > 0]
    finite = np.concatenate(non_empty) if len(non_empty) > 0 else np.zeros(1)
    lo = np.min(finite)
    hi = np.max(finite)
    span = hi - lo if hi > lo else 1.

    # Statistical tests
    p_values = {}
    for k, (a, b) in enumerate(comparisons):
        i, j = order.index(a), order.index(b)
        if len(data[i]) < 2 or len(data[j]) < 2:
            continue
        if test == 'mannwhitney':
            p = scipy.stats.mannwhitneyu(data[i], data[j]).pvalue
        else:
            p = scipy.stats.ttest_ind(data[i], data[j]).pvalue
        p_values[(a, b)] = p
        y = hi + span * (0.08 + 0.11 * k)
        add_bracket(ax, i, j, y, format_p(p), h=span * 0.025)
    ax.set_ylim(lo - 0.05 * span, hi + span * (0.12 + 0.11 * len(comparisons)))
    return p_values


def scatter_with_fit(ax, x: np.ndarray, y: np.ndarray, groups: np.ndarray, order: Sequence[str], xlabel: str = '',
                     ylabel: str = '', per_group: bool = True, method: str = 'spearman') -> Dict[str, tuple]:
    if method == 'spearman':
        corr = scipy.stats.spearmanr
        symbol = r'\rho'
    else:
        corr = scipy.stats.pearsonr
        symbol = 'r'
    groups = np.asarray(groups)
    finite = np.isfinite(x) & np.isfinite(y)

    # One regression line and one coefficient per group (in the legend)
    out = {}
    for g in order:
        mask = (groups == g) & finite
        if np.sum(mask) < 3:
            continue
        c = GROUP_COLORS.get(g, '#777777')
        res = corr(x[mask], y[mask])
        r, p = float(res[0]), float(res[1])
        out[g] = (r, p)
        label = g
        if per_group:
            label = rf'{g}: ${symbol}$ = {r:.2f}, ' + format_p(p)
        ax.scatter(x[mask], y[mask], s=16, color=c, alpha=0.75, edgecolor='white', linewidth=0.3, label=label)
        if per_group:
            coef = np.polyfit(x[mask], y[mask], 1)
            xs = np.linspace(np.min(x[mask]), np.max(x[mask]), 50)
            ax.plot(xs, np.polyval(coef, xs), color=c, lw=1.6)

    # A single regression line and coefficient for all the samples (in the title)
    if not per_group:
        mask = np.isin(groups, list(order)) & finite
        res = corr(x[mask], y[mask])
        r, p = float(res[0]), float(res[1])
        out['All'] = (r, p)
        coef = np.polyfit(x[mask], y[mask], 1)
        xs = np.asarray([np.min(x[mask]), np.max(x[mask])])
        ax.plot(xs, np.polyval(coef, xs), color='#1B1B3A', lw=2, zorder=4)
        ax.set_title(rf'${symbol}$ = {r:.2f}, ' + format_p(p))

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc='best', fontsize=8)
    return out


# 95% confidence bands of the ROC and precision-recall curves, by stratified bootstrap
def _bootstrap_bands(y: np.ndarray, s: np.ndarray, strata: np.ndarray, grid: np.ndarray, n_bootstrap: int,
                     random_state: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)

    # Cases and controls of each stratum
    cells = []
    for stratum in np.unique(strata):
        for label in (1, 0):
            cell = np.where((y == label) & (strata == stratum))[0]
            if len(cell) > 0:
                cells.append(cell)

    tprs, precs = [], []
    for _ in range(n_bootstrap):
        idx = np.concatenate([rng.choice(cell, len(cell)) for cell in cells])
        fpr, tpr = stratified_roc_curve(y[idx], s[idx], strata[idx])
        tprs.append(np.interp(grid, fpr, tpr))
        prec, rec, _ = precision_recall_curve(y[idx], s[idx])
        precs.append(np.interp(grid, rec[::-1], prec[::-1]))
    return np.quantile(tprs, [0.025, 0.975], axis=0), np.quantile(precs, [0.025, 0.975], axis=0)


# With strata, only the samples of the same stratum are compared in the ROC curves and AUROCs.
# The precision-recall curves always use all the samples together.
def roc_pr_curves(ax_roc, ax_pr, y: np.ndarray, scores: Dict[str, np.ndarray], highlight: Optional[str] = None,
                  colors: Optional[Dict[str, str]] = None, n_bootstrap: int = 300, random_state: int = 0,
                  strata: Optional[np.ndarray] = None) -> None:
    y = np.asarray(y).astype(int)
    strata = np.zeros(len(y)) if strata is None else np.asarray(strata)
    if colors is None:
        colors = {name: METHOD_COLORS[i % len(METHOD_COLORS)] for i, name in enumerate(scores)}
    grid = np.linspace(0, 1, 101)

    for name, s in scores.items():

        # A method may not have scored every sample
        keep = np.isfinite(np.asarray(s, dtype=float))
        y_kept = y[keep]
        s_kept = np.asarray(s)[keep]
        strata_kept = strata[keep]
        shown = name if np.all(keep) else f'{name} (n={np.sum(keep)})'

        # The highlighted method has a thicker line, above the others
        c = colors[name]
        lw = 3.0 if name == highlight else 1.3
        alpha = 1.0 if (highlight is None or name == highlight) else 0.75
        zorder = 4 if name == highlight else 2

        auc, lb, ub = stratified_auroc_ci(y_kept, s_kept, strata_kept)
        fpr, tpr = stratified_roc_curve(y_kept, s_kept, strata_kept)
        label = f'{shown}  {auc:.3f} [{lb:.2f}-{ub:.2f}]'
        ax_roc.plot(fpr, tpr, color=c, lw=lw, alpha=alpha, zorder=zorder, label=label)

        ap, lb, ub = aupr_ci(y_kept, s_kept)
        prec, rec, _ = precision_recall_curve(y_kept, s_kept)
        label = f'{shown}  {ap:.3f} [{lb:.2f}-{ub:.2f}]'
        ax_pr.plot(rec, prec, color=c, lw=lw, alpha=alpha, zorder=zorder, label=label)

        if name == highlight:
            roc_band, pr_band = _bootstrap_bands(y_kept, s_kept, strata_kept, grid, n_bootstrap, random_state)
            ax_roc.fill_between(grid, roc_band[0], roc_band[1], color=c, alpha=0.15, lw=0)
            ax_pr.fill_between(grid, pr_band[0], pr_band[1], color=c, alpha=0.15, lw=0)

    # Random predictions
    ax_roc.plot([0, 1], [0, 1], ls='--', color='#AAAAAA', lw=0.8)
    ax_pr.axhline(np.mean(y), ls='--', color='#AAAAAA', lw=0.8)

    ax_roc.set(
        xlabel='False positive rate (1 - specificity)',
        ylabel='True positive rate (sensitivity)',
        xlim=(0, 1),
        ylim=(0, 1.01)
    )
    ax_pr.set(xlabel='Recall (sensitivity)', ylabel='Precision (PPV)', xlim=(0, 1), ylim=(0, 1.01))
    ax_roc.legend(loc='lower right', fontsize=7, title='AUROC [95% CI]', title_fontsize=8)
    ax_pr.legend(loc='lower left', fontsize=7, title='AUPR [95% CI]', title_fontsize=8)


def forest_plot(ax, table: pd.DataFrame, metric: str = 'auroc', reference: Optional[str] = None,
                p_column: Optional[str] = None, xlabel: Optional[str] = None, color: str = '#1B1B3A') -> None:

    # Sort by estimate. The reference is first among ties at 3 decimals
    order = np.lexsort((table[metric], table.index == reference, table[metric].round(3)))
    table = table.iloc[order]

    # Point estimates and 95% confidence intervals
    ys = np.arange(len(table))
    for y, (name, row) in zip(ys, table.iterrows()):
        c = BEST_COLOR if name == reference else color
        ax.plot([row[f'{metric}_lb'], row[f'{metric}_ub']], [y, y], color=c, lw=2, solid_capstyle='round')
        ax.scatter(row[metric], y, s=50, color=c, zorder=3, edgecolor='white', linewidth=0.8)
        label = f'{row[metric]:.3f}'
        if p_column is not None and np.isfinite(row.get(p_column, np.nan)):
            label += f'   p={row[p_column]:.2g}'
        ax.text(1.005, y, label, transform=ax.get_yaxis_transform(), va='center', fontsize=8)

    # Give the number of samples of the methods that did not score every sample
    names = []
    for name, row in table.iterrows():
        if 'n' in table.columns and row['n'] < table['n'].max():
            name = f'{name} (n={int(row["n"])})'
        names.append(name)
    ax.set_yticks(ys)
    ax.set_yticklabels(names)

    ax.axvline(0.5, ls='--', color='#AAAAAA', lw=0.8)
    if not xlabel:
        xlabel = 'AUROC' if metric == 'auroc' else 'AUPR'
    ax.set_xlabel(xlabel)
    ax.grid(axis='y', visible=False)


# Sensitivity per stage at each prespecified specificity, with Wilson 95% confidence intervals
def sensitivity_plot(ax, table: pd.DataFrame, title: str = '') -> None:
    specificities = sorted(table['target_specificity'].unique())
    available = set(table['stratum'])
    strata = [s for s in ['All', 'I', 'II', 'III', 'IV', 'Unknown'] if s in available]
    width = 0.8 / len(specificities)
    shades = [0.0, 0.3, 0.55]
    for k, specificity in enumerate(specificities):
        t = table[table['target_specificity'] == specificity].set_index('stratum').reindex(strata)
        xs = np.arange(len(strata)) + (k - (len(specificities) - 1) / 2) * width
        colors = [lighten(STAGE_COLORS.get(s, '#777777'), shades[k % 3]) for s in strata]
        ax.bar(
            xs,
            t['sensitivity'],
            width=width * 0.92,
            color=colors,
            edgecolor='white',
            lw=0.5,
            label=f'{int(round(specificity * 100))}% specificity'
        )
        below = np.clip(t['sensitivity'] - t['sensitivity_lb'], 0, None)
        above = np.clip(t['sensitivity_ub'] - t['sensitivity'], 0, None)
        ax.errorbar(
            xs,
            t['sensitivity'],
            yerr=[below, above],
            fmt='none',
            ecolor='#333333',
            elinewidth=0.8,
            capsize=2
        )

    # Number of samples of each stage
    counts = table[table['target_specificity'] == specificities[0]].set_index('stratum').reindex(strata)['n']
    labels = []
    for s, n in zip(strata, counts):
        name = 'All stages' if s == 'All' else f'Stage {s}'
        labels.append(f'{name}\n(n={int(n)})')
    ax.set_xticks(np.arange(len(strata)))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Sensitivity')
    ax.set_title(title)
    ax.legend(fontsize=7, loc='upper left')
    ax.grid(axis='x', visible=False)


def _significance_stars(p: float) -> str:
    if p < 1e-3:
        return '***'
    if p < 1e-2:
        return '**'
    if p < 0.05:
        return '*'
    return ''


def annotated_heatmap(ax, M: pd.DataFrame, P: Optional[pd.DataFrame] = None, vmin: float = -1, vmax: float = 1,
                      fmt: str = '{:.2f}', cbar_label: str = '', cmap=DIVERGING) -> None:
    im = ax.imshow(M.to_numpy(dtype=float), cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iat[i, j]
            if not np.isfinite(v):
                continue
            text = fmt.format(v)
            if P is not None:
                stars = _significance_stars(P.iat[i, j])
                if stars:
                    text += '\n' + stars
            is_dark = abs(v - (vmin + vmax) / 2) > 0.3 * (vmax - vmin)
            ax.text(j, i, text, ha='center', va='center', fontsize=7, color='white' if is_dark else '#222222')
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels(M.columns, rotation=40, ha='right')
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels(M.index)
    ax.grid(False)
    bar = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    bar.set_label(cbar_label)
    bar.outline.set_visible(False)


# Sort the samples by group (controls first) and cancer stage, in random order within each group.
# Returns the order, the size and the label of each group, and the color of each sorted sample.
def _sort_samples(is_control: np.ndarray, stages: np.ndarray,
                  random_state: int) -> Tuple[np.ndarray, List[int], List[str], List[tuple]]:
    groups = [('Controls', is_control, GROUP_COLORS['Control'])]
    for s in [1., 2., 3., 4.]:
        groups.append((f'Stage {stage_label(s)}', (~is_control) & (stages == s), STAGE_COLORS[stage_label(s)]))
    groups.append(('Unknown\nstage', (~is_control) & ~np.isfinite(stages), STAGE_COLORS['Unknown']))

    rng = np.random.default_rng(random_state)
    order, sizes, labels, strip = [], [], [], []
    for label, mask, color in groups:
        idx = np.where(mask)[0]
        rng.shuffle(idx)
        if len(idx) == 0:
            continue
        order.append(idx)
        sizes.append(len(idx))
        separator = ' ' if '\n' in label else '\n'
        labels.append(f'{label}{separator}(n = {len(idx)})')
        strip += [to_rgba(color)] * len(idx)
    return np.concatenate(order), sizes, labels, strip


# Color of each sample for one clinical variable, and entries (color, label) of its legend
def _annotation_pixels(values: np.ndarray, colors: Dict[str, object]) -> Tuple[np.ndarray, List[tuple]]:
    pixels = np.ones((len(values), 4))
    if 'cmap' in colors:
        norm = Normalize(colors['vmin'], colors['vmax'], clip=True)
        cmap = matplotlib.colormaps[colors['cmap']]
        values = values.astype(float)
        missing = colors.get('missing', '#FFFFFF')
        for i, v in enumerate(values):
            pixels[i] = cmap(norm(v)) if np.isfinite(v) else to_rgba(missing)
        text_format = colors.get('format', '{:g}')
        entries = [(cmap(norm(v)), text_format.format(v)) for v in colors['ticks']]
        if not np.all(np.isfinite(values)):
            entries.append((missing, 'Unknown'))
    else:
        for i, v in enumerate(values):
            if v in colors:
                pixels[i] = to_rgba(colors[v])
        entries = [(color, category) for category, color in colors.items()]
    return pixels, entries


# One legend per variable, side by side, spread over the whole width (the long ones on two columns)
def _legend_row(fig, legends: List[tuple], legend_y: float, size: Callable[[float], float]) -> None:
    root = getattr(fig, 'figure', fig) or fig
    root.canvas.draw()
    renderer = root.canvas.get_renderer()
    boxes, widths = [], []
    for title, entries in legends:
        handles = [Patch(facecolor=c, edgecolor='#999999', linewidth=0.4, label=label) for c, label in entries]
        box = fig.legend(
            handles=handles,
            title=title,
            loc='upper left',
            bbox_to_anchor=(0, legend_y),
            frameon=False,
            fontsize=size(9),
            title_fontproperties={'weight': 'bold', 'size': size(9.5)},
            alignment='left',
            handlelength=1.3,
            handleheight=1.3,
            labelspacing=0.35,
            borderaxespad=0,
            borderpad=0,
            ncol=2 if len(entries) > 6 else 1,
            columnspacing=1.0
        )
        boxes.append(box)
        widths.append(box.get_window_extent(renderer).width / fig.bbox.width)

    left, right = 0.02, 0.99
    gap = (right - left - sum(widths)) / (len(boxes) - 1)
    x = left
    for box, width in zip(boxes, widths):
        box.set_bbox_to_anchor((x, legend_y), transform=fig.transSubfigure)
        x += width + gap


# Z-scores relative to the controls, colored when |z| > threshold: one block per modality, one row per sample.
# xticks[name]: dict with 'pos', 'labels', and optionally 'rotation', 'fontsize', 'separators'. annotation_colors[key]:
# {category: color}, or dict with 'cmap', 'vmin', 'vmax', 'ticks', and optionally 'format', 'missing'
def multimodal_heatmap(blocks: Dict[str, np.ndarray], is_control: np.ndarray, stages: np.ndarray,
                       annotations: Dict[str, Sequence], annotation_colors: Dict[str, object],
                       widths: Optional[Dict[str, float]] = None, titles: Optional[Dict[str, str]] = None,
                       xticks: Optional[Dict[str, dict]] = None, xlabels: Optional[Dict[str, str]] = None,
                       annotation_titles: Optional[Dict[str, str]] = None, threshold: float = 2.0, figsize=(17, 12),
                       random_state: int = 0xCAFE, fig=None, top: float = 0.94, bottom: float = 0.31,
                       legend_y: float = 0.195, min_fontsize: float = 0, max_fontsize: float = np.inf,
                       burden: bool = True):
    widths = widths or {}
    titles = titles or {}
    xticks = xticks or {}
    xlabels = xlabels or {}
    annotation_titles = annotation_titles or {}
    is_control = np.asarray(is_control, dtype=bool)
    stages = np.asarray(stages, dtype=float)
    order, sizes, labels, strip = _sort_samples(is_control, stages, random_state)
    names = list(blocks.keys())

    # One column per modality, between the groups of samples (left) and the clinical annotations (right)
    ratios = [0.13] + [widths.get(name, 1.0) for name in names]
    if burden:
        ratios.append(0.6)
    ratios.append(0.22 * len(annotations))
    if fig is None:
        fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(
        1, len(ratios),
        width_ratios=ratios,
        wspace=0.28,
        left=0.065,
        right=0.99,
        top=top,
        bottom=bottom
    )
    low, high = '#2B5C8A', '#B2182B'
    cmap = ListedColormap([low, '#FFFFFF', high])
    bounds = np.cumsum(sizes)[:-1] - 0.5

    def size(x: float) -> float:
        return float(np.clip(x, min_fontsize, max_fontsize))

    def finish(ax, title: str) -> None:

        # White gaps between groups of samples
        for bound in bounds:
            ax.axhline(bound, color='white', lw=2.2)
            ax.axhline(bound, color='#333333', lw=0.35)

        ax.set_title(title, fontsize=size(10.5), fontweight='bold', color='#222222')
        ax.grid(False)
        for side in ['top', 'right', 'left', 'bottom']:
            ax.spines[side].set_visible(True)
            ax.spines[side].set_linewidth(0.6)
            ax.spines[side].set_color('#444444')

    # Groups of samples
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(np.asarray(strip)[:, np.newaxis, :], aspect='auto', interpolation='nearest')
    finish(ax, '')
    edges = np.concatenate([[0], np.cumsum(sizes)])
    ax.set_yticks(0.5 * (edges[:-1] + edges[1:]) - 0.5)
    ax.set_yticklabels(labels, fontsize=size(9.5), linespacing=1.1)
    ax.tick_params(axis='y', length=0)
    ax.set_xticks([])

    # Modalities
    n_outliers, shares = {}, []
    for k, name in enumerate(names):
        ax = fig.add_subplot(gs[0, k + 1])

        # Z-scores relative to the controls
        X = np.asarray(blocks[name], dtype=float)
        mu = np.nanmean(X[is_control], axis=0)
        sigma = np.nanstd(X[is_control], axis=0) + 1e-12
        Z = (X - mu) / sigma
        is_outlier = np.abs(Z) > threshold
        n_outliers[name] = np.sum(is_outlier, axis=1)
        shares.append(n_outliers[name] / X.shape[1])

        C = np.sign(Z) * is_outlier
        ax.imshow(C[order], cmap=cmap, vmin=-1, vmax=1, aspect='auto', interpolation='nearest')
        finish(ax, titles.get(name, name))
        ticks = xticks.get(name)
        if ticks is None:
            ax.set_xticks([])
        else:
            ax.set_xticks(ticks['pos'])
            ax.set_xticklabels(
                ticks['labels'],
                rotation=ticks.get('rotation', 0),
                fontsize=size(ticks.get('fontsize', 8.5))
            )
            for x in ticks.get('separators', []):
                ax.axvline(x, color='black', lw=0.3, alpha=0.35)
        ax.set_xlabel(xlabels.get(name, ''), fontsize=size(9.5))
        ax.set_yticks([])

    # Share of outlying features of each sample, averaged over the modalities
    if burden:
        ax = fig.add_subplot(gs[0, len(names) + 1])
        share = 100 * np.mean(shares, axis=0)[order]
        ax.barh(np.arange(len(order)), share, height=1, color=np.asarray(strip), lw=0)
        ax.set(ylim=(len(order) - 0.5, -0.5), xlim=(0, np.quantile(share, 0.99) * 1.1))
        finish(ax, 'Outlying\nfeatures')
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(2, integer=True))
        ax.tick_params(axis='x', labelsize=size(8.5))
        ax.set_xlabel('%', fontsize=size(9))

    # Clinical annotations
    ax = fig.add_subplot(gs[0, -1])
    pixels = np.ones((len(order), len(annotations), 4))
    legends = [('z-score', [(high, f'> {threshold:g}'), (low, f'< \u2212{threshold:g}')])]
    for j, (key, values) in enumerate(annotations.items()):
        values = np.asarray(values, dtype=object)[order]
        pixels[:, j], entries = _annotation_pixels(values, annotation_colors[key])
        legends.append((annotation_titles.get(key, key), entries))
    ax.imshow(pixels, aspect='auto', interpolation='nearest')
    for j in range(1, len(annotations)):
        ax.axvline(j - 0.5, color='white', lw=0.8)
    finish(ax, 'Clinical\ninformation')
    ax.set_xticks(range(len(annotations)))
    ax.set_xticklabels(list(annotations.keys()), rotation=90, fontsize=size(9))
    ax.set_yticks([])

    _legend_row(fig, legends, legend_y, size)
    return fig, n_outliers
