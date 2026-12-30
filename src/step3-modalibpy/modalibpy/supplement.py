import os
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from sklearn.isotonic import IsotonicRegression

from . import analysis, plotting, stats
from .stages.base import Annotation
from .end_motifs import REFERENCE_GENOME_END_MOTIF_FREQS, semfar_scores, uint8_motif_to_str
from .panels import BLUE, DARK, GREEN, GREY, ORANGE, RED, WIDTH
from .panels import _group_swarm, _motif_profile, end_motif_curves, finish, letter
from .plotting import DIVERGING, GROUP_COLORS, STAGE_COLORS, lighten
from .svm import CARSVM, MultiStageSVM


TITLE = dict(fontsize=12, fontweight='bold', pad=8)
STAGE_NAMES = ['Controls', 'Stage I', 'Stage II', 'Stage III', 'Stage IV']

# Features compared with gene expression: array in the feature files, and weights used to average the controls
EXPRESSION_FEATURES = {
    'Nucleosome positioning': ('Nucleosome positioning', 'Coverage'),
    'CpG methylation': ('CpG Methylation (first moment)', 'CpG count'),
    'Long fragment ratios': ('Proportion of long fragments', 'Coverage'),
}
GENE_INTERVALS = {'Promoters': 'promoters-noXY', 'TSS': 'tss-noXY', 'Gene bodies': 'genebodies-noXY'}

# Figure of the CARSVM: axes showing the tumor burden, and samples
BURDEN_TICKS = [0, 0.01, 0.03, 0.1, 0.3, 1]
BURDEN_TICK_LABELS = ['0', '1', '3', '10', '30', '100']
BURDEN_CMAP = LinearSegmentedColormap.from_list(
    'tf',
    ['#FFF3E3', STAGE_COLORS['I'], STAGE_COLORS['II'], STAGE_COLORS['III'], STAGE_COLORS['IV']]
)
DOTS = dict(s=36, edgecolor=DARK, lw=0.6, zorder=4)


# Features around the genes (averaged over the controls) against the average expression of the genes in Tabula Sapiens.
# hk_auroc: probability that a housekeeping gene has a higher value than another gene
def gene_expression_analysis(control_ids: Sequence[str], results_folder: str, regions_folder: str) -> Dict[str, object]:

    # List of genes
    filepath = os.path.join(regions_folder, 'genebodies-no-XY.csv')
    genes = pd.read_csv(filepath, names=['chrom', 'start', 'end', 'gene'])['gene'].astype(str).to_numpy()

    # Average expression over the cell types
    with np.load(os.path.join(results_folder, 'reference_expression', 'mat.npz'), allow_pickle=True) as data:
        expression = pd.Series(data['mu'].mean(axis=0), index=data['gene_symbols'].astype(str))
    expression = expression.groupby(level=0).first().reindex(genes).to_numpy()

    # Housekeeping genes
    with open(os.path.join(regions_folder, 'HK_genes.txt')) as f:
        housekeeping = np.isin(genes, [line.split()[0] for line in f if line.strip()])

    profiles, rows = {}, []
    for interval, region in GENE_INTERVALS.items():

        # Weighted sums over the controls, and sums of the weights
        totals = {name: np.zeros(len(genes)) for name in EXPRESSION_FEATURES}
        weights = {name: np.zeros(len(genes)) for name in EXPRESSION_FEATURES}
        for sample_id in control_ids:
            with np.load(os.path.join(results_folder, 'features', sample_id, f'{region}.npz')) as data:
                for name, (key, weight_key) in EXPRESSION_FEATURES.items():
                    x = data[key].astype(float)
                    w = np.nan_to_num(data[weight_key].astype(float)) * np.isfinite(x)
                    totals[name] += w * np.nan_to_num(x)
                    weights[name] += w

        for name in EXPRESSION_FEATURES:
            x = np.full(len(genes), np.nan)
            np.divide(totals[name], weights[name], out=x, where=weights[name] > 0)
            profiles[name, interval] = x

            # Correlation with gene expression
            mask = np.isfinite(x) & np.isfinite(expression) & (expression > 0)
            rho, p = scipy.stats.spearmanr(x[mask], expression[mask])

            # Housekeeping genes against the others
            hk = x[housekeeping & np.isfinite(x)]
            other = x[~housekeeping & np.isfinite(x)]
            res = scipy.stats.mannwhitneyu(hk, other)

            rows.append({
                'feature': name,
                'interval': interval,
                'n_genes': int(np.sum(mask)),
                'rho': rho,
                'p': p,
                'n_housekeeping': len(hk),
                'n_other': len(other),
                'hk_auroc': res.statistic / len(hk) / len(other),
                'hk_p': res.pvalue,
            })
    return {
        'profiles': profiles,
        'expression': expression,
        'housekeeping': housekeeping,
        'table': pd.DataFrame(rows),
    }


# Fragment counts written by FinaleToolkit for DELFI (fragments of 100-220 bp, without downsampling)
def _delfi_filepath(results_folder: str, sample_id: str) -> str:
    return os.path.join(results_folder, 'benchmarks', sample_id, 'delfi', 'delfi.tsv')


# Coverage of the 2.5 Mb bins of DELFI, without weights (fragment counts, before LOESS correction) and with the
# GCparagon weights (50 kb coverage profile, averaged over the 50 kb bins of each large bin)
def gc_bias_analysis(sample_ids: Sequence[str], results_folder: str, regions_folder: str) -> Dict[str, object]:
    filepath = os.path.join(regions_folder, 'all-regions-no-XY.csv')
    bins = pd.read_csv(filepath, names=['chrom', 'start', 'end', 'name'], dtype={'chrom': str})
    large = pd.read_csv(_delfi_filepath(results_folder, sample_ids[0]), sep='\t', dtype={'#contig': str})
    gc = large['gc'].to_numpy()
    width = (large['stop'] - large['start']).to_numpy()

    # Find the large bin of each 50 kb bin
    chroms, starts, ends = bins['chrom'].to_numpy(), bins['start'].to_numpy(), bins['end'].to_numpy()
    label = np.full(len(bins), -1)
    for i, (chrom, start, stop) in enumerate(zip(large['#contig'], large['start'], large['stop'])):
        label[(chroms == chrom) & (starts >= start) & (ends <= stop)] = i
    inside = label >= 0
    n_small = np.bincount(label[inside], minlength=len(large))

    # Both coverage profiles of each sample
    profiles = {'raw': [], 'weighted': []}
    for sample_id in sample_ids:
        table = pd.read_csv(_delfi_filepath(results_folder, sample_id), sep='\t', dtype={'#contig': str})
        same_starts = np.array_equal(table['start'], large['start'])
        if not (same_starts and np.array_equal(table['#contig'], large['#contig'])):
            raise ValueError(f'The bins of sample "{sample_id}" differ from those of the first sample')
        profiles['raw'].append(table['num_frags'].to_numpy() / width)
        with np.load(os.path.join(results_folder, 'features', sample_id, '50kb-noXY.npz')) as data:
            coverage = data['Coverage'].astype(float)
        sums = np.bincount(label[inside], coverage[inside], minlength=len(large))
        profiles['weighted'].append(sums / np.maximum(n_small, 1))

    # GC trends: quadratic fit, without the bins more than 50% away from the median
    grid = np.linspace(*np.quantile(gc, [0.025, 0.975]), 100)
    trends, amplitudes = {}, {}
    for key in profiles:
        X = np.asarray(profiles[key])
        X = X / np.median(X, axis=1)[:, np.newaxis]
        profiles[key] = X
        trends[key] = []
        for x in X:
            mask = (np.abs(x - 1) < 0.5) & (n_small > 0)
            coef = np.polyfit(gc[mask], x[mask], 2)
            trends[key].append(np.polyval(coef, grid))
        trends[key] = np.asarray(trends[key])
        amplitudes[key] = np.ptp(trends[key], axis=1)
    return {
        'gc': gc,
        'grid': grid,
        'profiles': profiles,
        'trends': trends,
        'sample_ids': list(sample_ids),
        'amplitude': pd.DataFrame(amplitudes, index=list(sample_ids)),
    }


# Number of fragments of 100-220 bp in the full BAM files (the features of the model are downsampled)
def fragment_counts(sample_ids: Sequence[str], results_folder: str) -> np.ndarray:
    counts = []
    for sample_id in sample_ids:
        table = pd.read_csv(_delfi_filepath(results_folder, sample_id), sep='\t', usecols=['num_frags'])
        counts.append(table['num_frags'].sum())
    return np.asarray(counts, dtype=float)


# 2D samples whose cancer signal grows with stage, along a direction that turns after the first stages.
# Returns the coordinates, the annotations and the stages (0: control)
def simulate_stages(n_controls: int = 40, n_per_stage: int = 14,
                    random_state: int = 3) -> Tuple[np.ndarray, List[Annotation], np.ndarray]:
    rng = np.random.default_rng(random_state)
    centres = np.asarray([[0, 0], [1.7, 0.35], [2.9, 1.1], [3.7, 2.2], [4.2, 3.6]])
    stage = np.repeat(np.arange(5), [n_controls] + [n_per_stage] * 4)
    X = centres[stage] + rng.normal(scale=0.55, size=(len(stage), 2))
    annotations = []
    for s in stage:
        if s == 0:
            annotations.append(Annotation(False))
        else:
            annotations.append(Annotation(True, ['I', 'II', 'III', 'IV'][s - 1]))
    return X, annotations, stage


# Direction (one row per boundary) and intercept of each boundary of a linear multi-stage SVM
def stage_boundaries(X: np.ndarray, annotations: List[Annotation],
                     **settings) -> Tuple[np.ndarray, np.ndarray, MultiStageSVM]:
    model = MultiStageSVM(platt_scaling=False, **settings)
    model.fit(X @ X.T, annotations)
    signed = model.alpha * model.y_signed
    shared = np.sum(signed, axis=1)[:, np.newaxis]
    directions = model.sharing * shared + (1 - model.sharing) * signed
    return directions.T @ X, model.intercept, model


# 2D samples whose cancer signal grows with the tumor burden. The observed fraction is at most the burden, and near 0
# in many samples of low burden (missed by ichorCNA). Returns the coordinates, labels, observed fractions and burdens
def simulate_burden(n_controls: int = 40, n_cancers: int = 44,
                    random_state: int = 5) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    burden = np.concatenate([
        np.zeros(n_controls),
        10 ** rng.uniform(np.log10(0.008), np.log10(0.5), n_cancers)
    ])
    y = (burden > 0)
    n = len(y)

    # Coordinates
    u = np.log1p(burden / 0.01)
    X = np.stack([u + 0.6 * y, 0.16 * u ** 2], axis=1)
    X = X + rng.normal(scale=0.5, size=(n, 2))

    # Observed tumor fractions
    missed = rng.uniform(size=n) < 1 / (1 + (burden / 0.05) ** 2)
    low = rng.uniform(0, 0.3, n)
    high = rng.uniform(0.6, 1, n)
    observed = np.where(missed, low, high) * burden

    # ichorCNA is not zero in controls (the model does not use these values)
    observed[~y] = rng.uniform(0, 0.02, n_controls)
    return X, y, observed, burden


# Limits of the feature space, and points where the decision functions are computed
def _feature_grid(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lo = np.min(X, axis=0) - 0.5
    hi = np.max(X, axis=0) + 0.5
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 300))
    return lo, hi, gx, gy


# Color each side of the detection boundary
def _shade_sides(ax, gx: np.ndarray, gy: np.ndarray, detection: np.ndarray) -> None:
    colors = [lighten(BLUE, 0.88), lighten(RED, 0.9)]
    ax.contourf(gx, gy, detection, levels=[-1e9, 0, 1e9], colors=colors, zorder=0)


def _set_feature_axes(ax, lo: np.ndarray, hi: np.ndarray) -> None:
    ax.set(
        xlim=(lo[0], hi[0]),
        ylim=(lo[1], hi[1]),
        xticks=[],
        yticks=[],
        xlabel='Feature 1 (simulated)',
        ylabel='Feature 2 (simulated)'
    )
    ax.grid(False)


# Largest influence of one sample of each stage in the detection task (upper bound of its dual variable)
def _stage_weights(ax, model: MultiStageSVM, stage: np.ndarray, colors: Sequence[str]) -> None:
    bound = model.upper_bounds()[:, 0]
    weights = np.asarray([np.mean(bound[stage == s]) for s in range(1, 5)])
    weights = weights / weights[0]
    ax.bar(range(4), weights, color=colors, width=0.68, edgecolor=DARK, lw=0.5)
    for i, v in enumerate(weights):
        text = '1' if i == 0 else f'{v:.3f}'.rstrip('0').rstrip('.')
        ax.text(i, v + 0.02, text, ha='center', va='bottom', fontsize=9.5)
    ax.set_xticks(range(4))
    ax.set_xticklabels(['I', 'II', 'III', 'IV'])
    ax.set(xlabel='Cancer stage', ylabel='Maximum weight, relative to stage I', ylim=(0, 1.12))
    ax.grid(axis='x', visible=False)
    ax.set_title('Weight in the detection task', **TITLE)
    letter(ax, 'C', dx=30)


# Principle of the multi-stage SVM on simulated samples: only 'sharing' differs between the first two panels
def multistage_svm_figure(settings: Dict[str, object]):
    X, annotations, stage = simulate_stages()
    lo, hi, gx, gy = _feature_grid(X)
    colors = [BLUE] + [STAGE_COLORS[k] for k in ('I', 'II', 'III', 'IV')]
    names = ['Controls | I-IV (detection)', 'I | II', 'II | III', 'III | IV']
    styles = ['-', '--', '-.', ':']
    linewidths = [2.4, 1.6, 1.6, 1.6]
    fig, axs = plt.subplots(
        1, 3,
        figsize=(WIDTH, 4.9),
        gridspec_kw=dict(width_ratios=[1, 1, 0.72], wspace=0.24, left=0.05, right=0.99, top=0.9, bottom=0.235)
    )

    # Boundaries between stages
    parallel = dict(settings)
    parallel['sharing'] = 1.0
    versions = [
        ('Parallel boundaries ($\\mu$ = 1)', parallel),
        (f'Related boundaries ($\\mu$ = {settings["sharing"]:g}, used here)', settings),
    ]
    for k, (title, options) in enumerate(versions):
        ax = axs[k]
        W, b, model = stage_boundaries(X, annotations, **options)
        _shade_sides(ax, gx, gy, gx * W[0, 0] + gy * W[0, 1] + b[0])
        for w, intercept, style, lw in zip(W, b, styles, linewidths):
            decision = gx * w[0] + gy * w[1] + intercept
            ax.contour(gx, gy, decision, levels=[0], colors=[DARK], linestyles=[style], linewidths=lw, zorder=2)
        for s, c in enumerate(colors):
            mask = (stage == s)
            ax.scatter(X[mask, 0], X[mask, 1], s=34, color=c, edgecolor=DARK, lw=0.5, zorder=3, label=STAGE_NAMES[s])
        _set_feature_axes(ax, lo, hi)
        ax.set_title(title, **TITLE)
        letter(ax, 'AB'[k], dx=8)

    # Legends of the samples and of the boundaries
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc='lower left',
        bbox_to_anchor=(0.045, 0.075),
        ncol=5,
        columnspacing=1.4,
        handletextpad=0.2,
        fontsize=9.5
    )
    lines = [Line2D([], [], color=DARK, ls=style, lw=lw) for style, lw in zip(styles, linewidths)]
    fig.legend(
        lines, names,
        loc='lower left',
        bbox_to_anchor=(0.045, 0.01),
        ncol=4,
        columnspacing=1.6,
        handlelength=2.6,
        fontsize=9.5
    )

    _stage_weights(axs[2], model, stage, colors[1:])
    finish(fig)
    return fig


# Loss of one sample (of weight 1) in the burden task, for the predicted values g
def _burden_loss(model: CARSVM, is_cancer: bool, tf: float, g: np.ndarray) -> np.ndarray:
    burden_task = model.tasks(np.asarray([is_cancer]), np.asarray([tf]), sample_weight=np.ones(1))[1]
    _, sign, target, C = burden_task
    hinges = np.maximum(sign[:, np.newaxis] * (target[:, np.newaxis] - g[np.newaxis, :]), 0.)
    return np.sum(C[:, np.newaxis] * hinges, axis=0) / (model.C * model.C_burden)


# Panel A: the two tasks in the feature space. Returns the points of the cancers, for the color bar
def _burden_feature_space(ax, model: CARSVM, X: np.ndarray, y: np.ndarray, tf: np.ndarray, W: np.ndarray, b: np.ndarray,
                          norm: Normalize):
    lo, hi, gx, gy = _feature_grid(X)
    F = gx * W[0, 0] + gy * W[0, 1] + b[0]
    G = gx * W[1, 0] + gy * W[1, 1] + b[1]
    levels = [t for t in BURDEN_TICKS if np.min(G) < model._target(t) < np.max(G)]
    values = [float(model._target(t)) for t in levels]

    # Detection boundary, margin and lines of equal predicted burden
    _shade_sides(ax, gx, gy, F)
    ax.contour(gx, gy, F, levels=[0], colors=[DARK], linewidths=2.4, zorder=2)
    ax.contour(gx, gy, F, levels=[-1, 1], colors=[DARK], linewidths=1.1, linestyles='--', zorder=2)
    ax.contour(gx, gy, G, levels=values, colors=[GREEN], linewidths=1.4, linestyles='-.', zorder=2)

    # Samples
    ax.scatter(X[~y, 0], X[~y, 1], color=BLUE, **DOTS)
    points = ax.scatter(X[y, 0], X[y, 1], c=model._target(tf[y]), cmap=BURDEN_CMAP, norm=norm, **DOTS)
    _set_feature_axes(ax, lo, hi)

    # Burden of each line, written where the line leaves the panel: at the top, on the left (inside) or on the right
    for t, value in zip(levels, values):
        v = value - b[1]
        x_top = (v - W[1, 1] * hi[1]) / W[1, 0]
        if lo[0] < x_top < hi[0]:
            xy = (x_top, hi[1])
            offset = (0, 2)
            ha, va = 'center', 'bottom'
        elif x_top <= lo[0]:
            xy = (lo[0], (v - W[1, 0] * lo[0]) / W[1, 1])
            offset = (5, 3)
            ha, va = 'left', 'bottom'
        else:
            xy = (hi[0], (v - W[1, 0] * hi[0]) / W[1, 1])
            offset = (3, 0)
            ha, va = 'left', 'center'
        ax.annotate(f'{100 * t:g}%', xy, xytext=offset, textcoords='offset points', ha=ha, va=va, fontsize=9)

    ax.set_title('Two related tasks', fontsize=12, fontweight='bold', pad=18)
    letter(ax, 'A', dx=8)
    lines = [
        Line2D([], [], color=DARK, lw=2.4),
        Line2D([], [], color=DARK, lw=1.1, ls='--'),
        Line2D([], [], color=GREEN, lw=1.4, ls='-.'),
    ]
    ax.legend(
        lines, ['Detection boundary', 'Margin', 'Predicted burden'],
        loc='upper center',
        bbox_to_anchor=(0.5, -0.07),
        ncol=3,
        columnspacing=1.4,
        handlelength=2.6,
        fontsize=9.5
    )
    return points


# Panel B: predicted burden against its lower bound
def _burden_lower_bound(ax, model: CARSVM, y: np.ndarray, g: np.ndarray, norm: Normalize) -> None:
    bound = model.bound_
    eps = model.epsilon
    top = float(model._target(1.))
    left, right = -0.95, float(model._target(0.6))
    bottom, ceiling = min(np.min(g), 0) - 0.35, top + 0.35

    # Predictions without penalty
    grid = np.linspace(0, right, 50)
    ax.fill_between(grid, grid - eps, top + eps, color=lighten(GREEN, 0.86), lw=0, zorder=0)
    ax.fill_between([left, 0], -eps, eps, color=lighten(GREEN, 0.86), lw=0, zorder=0)
    ax.plot(grid, grid, color=DARK, lw=1.8, zorder=2)
    ax.axhline(top, color=DARK, lw=1.1, ls=':', zorder=2)
    ax.axvline(0, color='#999999', lw=0.8, zorder=1)

    # Controls are spread horizontally, but their burden is 0
    x = np.where(y, bound, 0.)
    x[~y] = np.random.default_rng(0).uniform(left + 0.15, -0.15, np.sum(~y))

    # Samples, and distance to the nearest prediction without penalty
    nearest = np.where(y, np.clip(g, bound - eps, top + eps), np.clip(g, -eps, eps))
    ax.vlines(x, np.minimum(g, nearest), np.maximum(g, nearest), color=RED, lw=1.3, zorder=3)
    ax.scatter(x[~y], g[~y], color=BLUE, **DOTS)
    ax.scatter(x[y], g[y], c=bound[y], cmap=BURDEN_CMAP, norm=norm, **DOTS)

    text = 'No penalty: the burden may exceed\nthe tumor fraction seen by ichorCNA'
    ax.text(0.03 * right + 0.05, top - 0.12, text, va='top', fontsize=9.5)
    v = float(model._target(0.03))
    ax.text(v + 0.12, v - 0.12, 'Lower bound', va='top', fontsize=9.5)
    ax.set(xlim=(left, right), ylim=(bottom, ceiling))

    xticks, xticklabels = [left / 2], ['Controls']
    for t, label in zip(BURDEN_TICKS, BURDEN_TICK_LABELS):
        if model._target(t) <= right:
            xticks.append(float(model._target(t)))
            xticklabels.append(label)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels)
    ax.set_yticks([float(model._target(t)) for t in BURDEN_TICKS])
    ax.set_yticklabels(BURDEN_TICK_LABELS)
    ax.grid(False)
    ax.set(xlabel='Observed tumor fraction (%), simulated', ylabel='Predicted burden (%)')
    ax.set_title('Observed tumor fraction as a lower bound', fontsize=12, fontweight='bold', pad=18)
    letter(ax, 'B', dx=34)


# Panel C: loss of the burden task
def _burden_penalty(ax, model: CARSVM, example_tf: float) -> None:
    v = np.linspace(-1, float(model._target(1.)) + 1, 1200)
    curves = [
        ('Cancer, hidden burden (used here)', _burden_loss(CARSVM(), True, example_tf, v), RED, '-'),
        ('Cancer, regression on the tumor fraction', _burden_loss(CARSVM(prior=1.), True, example_tf, v), GREY, '--'),
        ('Control', _burden_loss(CARSVM(), False, 0., v), BLUE, '-.'),
    ]
    for name, loss, color, style in curves:
        ax.plot(v, loss, color=color, ls=style, lw=2.2, label=name)
    observed = float(model._target(example_tf))
    ax.axvline(observed, color=DARK, lw=0.9, ls=':', zorder=1)
    text = f'Observed tumor\nfraction: {100 * example_tf:g}%'
    ax.text(observed - 0.08, 3.9, text, ha='right', va='top', fontsize=9.5)
    ax.set_xticks([float(model._target(t)) for t in BURDEN_TICKS])
    ax.set_xticklabels(BURDEN_TICK_LABELS)
    ax.set(xlim=(v[0], v[-1]), ylim=(-0.1, 4), xlabel='Predicted burden (%)', ylabel='Loss')
    ax.set_title('Penalty on the predicted burden', **TITLE)
    ax.legend(
        loc='upper center',
        bbox_to_anchor=(0.5, -0.2),
        ncol=2,
        columnspacing=1.4,
        handlelength=2.6,
        fontsize=9.5
    )
    letter(ax, 'C', dx=30)


# Panel D: weight of the cancers in the detection task
def _burden_detection_weights(ax, model: CARSVM, norm: Normalize) -> None:
    tf = np.expm1(np.linspace(0, np.log1p(1 / 0.01), 200)) * 0.01
    detection_task = CARSVM().tasks(np.ones(len(tf), dtype=bool), tf, sample_weight=np.ones(len(tf)))[0]
    weights = detection_task[3]
    weights = weights / weights[0]
    ax.plot(model._target(tf), weights, color=DARK, lw=2.2)

    marked = np.asarray(BURDEN_TICKS[:-1])
    marked_weights = np.interp(marked, tf, weights)
    x = model._target(marked)
    ax.scatter(x, marked_weights, c=x, cmap=BURDEN_CMAP, norm=norm, clip_on=False, **DOTS)
    for t, w in zip(marked, marked_weights):
        text = '1' if t == 0 else f'{w:.2f}'
        ax.annotate(text, (float(model._target(t)), w), xytext=(6, 5), textcoords='offset points', fontsize=9.5)

    ax.set_xticks([float(model._target(t)) for t in BURDEN_TICKS])
    ax.set_xticklabels(BURDEN_TICK_LABELS)
    ax.set(
        xlim=(0, float(model._target(1.))),
        ylim=(0, 1.12),
        xlabel='Observed tumor fraction (%)',
        ylabel='Maximum weight, relative to 0%'
    )
    ax.set_title('Weight of the cancers in the detection task', **TITLE)
    letter(ax, 'D', dx=34)


# Legend and color bar of the samples, shared by panels A and B
def _burden_legend(fig, ax, points, model: CARSVM) -> None:
    box = ax.get_position()
    ax.scatter([], [], color=BLUE, s=36, edgecolor=DARK, lw=0.6, label='Controls')
    ax.plot([], [], color=RED, lw=1.3, label='Penalty')
    ax.legend(
        loc='upper left',
        bbox_to_anchor=(-0.02, -0.12),
        ncol=2,
        columnspacing=1.2,
        handletextpad=0.4,
        fontsize=9.5
    )
    cax = fig.add_axes([box.x0 + 0.62 * box.width, box.y0 - 0.075, 0.36 * box.width, 0.011])
    bar = fig.colorbar(points, cax=cax, orientation='horizontal')
    bar.set_ticks([float(model._target(t)) for t in (0, 0.03, 0.1, 0.3)])
    bar.set_ticklabels(['0', '3', '10', '30'])
    bar.ax.tick_params(labelsize=8.5, length=2)
    bar.outline.set_linewidth(0.5)
    box = cax.get_position()
    fig.text(box.x0 - 0.008, box.y0 + 0.0055, 'Cancers, TF (%)', ha='right', va='center', fontsize=9.5)


# Principle of the CARSVM with a hidden tumor burden, fitted to simulated samples with its default settings
def carsvm_figure(example_tf: float = 0.05):
    X, y, tf, _ = simulate_burden()
    model = CARSVM()
    model.fit(X @ X.T, y, tf)

    # Direction and intercept of f (detection) and g (burden)
    W = model.coef_.T @ X
    b = model.intercept_
    g = X @ W[1] + b[1]

    norm = Normalize(0, float(model._target(0.5)))
    fig, axs = plt.subplots(
        2, 2,
        figsize=(WIDTH, 9.6),
        gridspec_kw=dict(
            height_ratios=[1.3, 1], wspace=0.24, hspace=0.44, left=0.07, right=0.985, top=0.95, bottom=0.065
        )
    )
    points = _burden_feature_space(axs[0, 0], model, X, y, tf, W, b, norm)
    _burden_lower_bound(axs[0, 1], model, y, g, norm)
    _burden_penalty(axs[1, 0], model, example_tf)
    _burden_detection_weights(axs[1, 1], model, norm)
    _burden_legend(fig, axs[0, 1], points, model)
    finish(fig)
    return fig, model


# Logarithmic scale, but linear below 1% so that estimates of 0 can be shown
def _tf_scale(tf: np.ndarray) -> np.ndarray:
    linear = 0.01
    return np.where(tf < linear, tf / linear, 1 + np.log10(np.maximum(tf, linear) / linear))


# ichorCNA tumor fraction of the in-house samples by cancer stage. Returns the correlations
def tumour_fraction_figure(meta: pd.DataFrame) -> Dict[str, float]:
    tf = meta['tf'].to_numpy(dtype=float)
    stage = meta['stage'].to_numpy(dtype=float)
    cancer = np.asarray(meta['is_cancer'], dtype=bool)
    known = np.isfinite(tf)

    # One row per group of samples
    rows = [('Controls', ~cancer, BLUE)]
    for s, k in plotting.STAGE_LABELS.items():
        rows.append((f'Stage {k}', cancer & (stage == s), STAGE_COLORS[k]))
    unknown_stage = cancer & ~np.isfinite(stage)
    if np.any(unknown_stage):
        rows.append(('Stage unknown', unknown_stage, STAGE_COLORS['Unknown']))

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.set(xlim=(-0.08, _tf_scale(np.nanmax(tf)) + 0.12), ylim=(len(rows) - 0.45, -0.55))
    labels = []
    for i, (name, mask, c) in enumerate(rows):
        v = _tf_scale(tf[mask & known])
        offsets = _swarm_offsets_horizontal(ax, v, 4.8)
        ax.scatter(v, i + offsets, s=21, color=c, edgecolor=DARK, lw=0.35, zorder=3)
        ax.plot([np.median(v)] * 2, [i - 0.36, i + 0.36], color=DARK, lw=2.2, zorder=4, solid_capstyle='round')
        labels.append(f'{name} (n = {len(v)})')
    ticks = np.asarray([0, 0.005, 0.01, 0.03, 0.1, 0.3])
    ax.set_xticks(_tf_scale(ticks))
    ax.set_xticklabels([f'{100 * t:g}' for t in ticks])
    ax.axvline(1, color='#BBBBBB', lw=0.8, ls=':')
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=10)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('Tumor fraction (%, ichorCNA)')

    # Correlation with stage, without and with the controls
    tau, p = analysis.kendall_by_stage(tf[known], stage[known], cancer[known])
    ordered = known & (~cancer | np.isfinite(stage))
    all_tau, all_p = scipy.stats.kendalltau(tf[ordered], np.where(cancer, stage, 0)[ordered])
    title = f'Kendall correlation with stage: {_tau(tau, p)} (cancers); {_tau(all_tau, all_p)} (controls = stage 0)'
    ax.set_title(title, fontsize=10.5, pad=8)
    finish(fig)
    return {
        'tau_cancers': tau,
        'p_cancers': p,
        'tau_with_controls': float(all_tau),
        'p_with_controls': float(all_p),
        'n': int(np.sum(known)),
        'n_missing': int(np.sum(~known)),
    }


def _tau(tau: float, p: float) -> str:
    return r'$\tau_B$' + f' = {tau:.2f}, {stats.format_p(p)}'


# Vertical offsets of points placed along the horizontal axis, so that they do not overlap (diameter in points).
# The rows that would be more than 0.8 high are compressed
def _swarm_offsets_horizontal(ax, values: np.ndarray, diameter: float) -> np.ndarray:

    # Convert the coordinates to points
    box = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x_unit = box.width / ax.figure.dpi * 72 / abs(x1 - x0)
    y_unit = box.height / ax.figure.dpi * 72 / abs(y1 - y0)
    x = np.asarray(values) * x_unit
    y = np.zeros(len(values))

    # Place each point as close as possible to the center of the row, without touching the previous ones
    placed = []
    for i in np.argsort(x):
        near = [j for j in placed if x[i] - x[j] < diameter]
        gaps = [np.sqrt(diameter ** 2 - (x[i] - x[j]) ** 2) for j in near]
        candidates = [0.]
        for j, gap in zip(near, gaps):
            candidates.append(y[j] - gap)
            candidates.append(y[j] + gap)
        free = []
        for c in candidates:
            if all(abs(c - y[j]) >= gap - 1e-6 for j, gap in zip(near, gaps)):
                free.append(c)
        y[i] = min(free, key=abs)
        placed.append(i)
    y = y / y_unit
    return y * min(1., 0.42 / max(np.max(np.abs(y)), 1e-9))


# End motifs of the independent test set: performance of the diversity metrics, SEMFaR scores, profile of the controls
def end_motif_test_figure(patients, test, metrics: pd.DataFrame):
    fig = plt.figure(figsize=(WIDTH, 14))
    grid = fig.add_gridspec(3, 2, wspace=0.22, hspace=0.34, height_ratios=[1.1, 1, 0.8])
    axs = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, :]),
        fig.add_subplot(grid[2, :]),
    ]

    # Performance of the diversity metrics
    end_motif_curves(axs[0], axs[1], test.y, metrics, legends=('upper left', 'lower right'))
    for ax in axs[:2]:
        ax.set_title(f'{ax.get_title()}, independent test set', **TITLE)

    # SEMFaR scores of both datasets
    names = {'Control': 'controls', 'Cancer': 'colorectal cancer'}
    scores, groups, order = [], [], []
    for title, dataset in (('In-house', patients), ('Test set', test)):
        scores.append(1e3 * semfar_scores(dataset.data['End-motif probability (5 prime)']))
        groups += [f'{title}, {names[g]}' for g in dataset.group]
        order += [f'{title}, {name}' for name in names.values()]
    scores = np.concatenate(scores)
    groups = np.asarray(groups)
    colors = [GROUP_COLORS[g] for g in names] * 2

    # Score if the end motifs had the frequencies of the reference genome (random fragmentation)
    random_score = 1e3 * np.sum(REFERENCE_GENOME_END_MOTIF_FREQS ** 2)

    ax = axs[2]
    _group_swarm(
        ax, scores, groups, order, order, colors,
        comparisons=[(0, 2), (1, 3)],
        diameter=2.9,
        include=random_score
    )
    ax.axhline(random_score, color=DARK, lw=1.4, ls='--', zorder=2)
    ax.text(
        0.995, random_score - 0.012, f'Random fragmentation: {random_score:.2f}',
        transform=ax.get_yaxis_transform(),
        ha='right',
        va='top',
        fontsize=10,
        color=DARK
    )
    ax.set_ylabel('SEMFaR score (× 10$^{-3}$)')
    ax.set_title('Similarity of the end motifs to the reference genome', **TITLE)

    # Average end motif profile of the controls
    ax = axs[3]
    is_control = (test.group == 'Control')
    E = np.asarray(test.data['End-motif probability (5 prime)'], dtype=float)[is_control]
    profile = np.mean(E / np.sum(E, axis=1)[:, np.newaxis], axis=0)
    motifs = [uint8_motif_to_str(k) for k in range(256)]
    title = f"5' end motifs of cfDNA in the controls of the independent test set (n = {np.sum(is_control)})"
    _motif_profile(ax, profile, motifs, title)
    ax.set_ylim(0, 105 * max(np.max(profile), np.max(REFERENCE_GENOME_END_MOTIF_FREQS)))

    for ax, name in zip(axs, 'ABCD'):
        letter(ax, name)
    finish(fig)
    return fig


# Fragments per sample before downsampling (counts), and sum of their GC weights in the features of the model.
# The second is not a number of fragments: the average weight differs between datasets
def sequencing_depth_figure(datasets: Dict[str, object], counts: Dict[str, np.ndarray]):
    names = {'Control': 'Controls', 'Cancer': 'Colorectal cancer'}
    colors = [GROUP_COLORS[g] for g in names]
    before = [np.asarray(counts[title]) / 1e6 for title in datasets]
    after = [np.asarray(dataset.data['Library size'], dtype=float) / 1e6 for dataset in datasets.values()]
    rows = [
        ('before downsampling', 'Fragments of 100-220 bp (millions)', before),
        ('total weight in the model', 'Sum of GC weights after downsampling (millions)', after),
    ]
    fig, axs = plt.subplots(2, len(datasets), figsize=(WIDTH, 7.4), gridspec_kw=dict(wspace=0.2, hspace=0.5))
    for i, (what, xlabel, values) in enumerate(rows):
        for j, (title, dataset) in enumerate(datasets.items()):
            ax = axs[i, j]
            v = values[j]
            median = np.median(v)

            # The scales of the two datasets differ
            bins = np.linspace(0, np.ceil(np.max(v) / 5) * 5, 41 if len(v) > 100 else 31)

            data, labels = [], []
            for g, name in names.items():
                mask = (dataset.group == g)
                data.append(v[mask])
                labels.append(f'{name} (n = {int(np.sum(mask))})')
            ax.hist(data, bins=bins, stacked=True, color=colors, edgecolor='white', lw=0.5, label=labels)
            ax.axvline(median, color=DARK, lw=1.4, ls='--', label=f'Median: {median:.1f} million')
            ax.set(xlabel=xlabel, ylabel='Number of samples')
            ax.set_ylim(0, 1.12 * ax.get_ylim()[1])
            ax.set_title(f'{title}, {what}', **TITLE)
            ax.grid(axis='x', visible=False)
            ax.yaxis.set_major_locator(MaxNLocator(6, integer=True))
            ax.legend(loc='upper left' if median > 0.55 * bins[-1] else 'upper right')
            letter(ax, 'ABCD'[2 * i + j])
    finish(fig)
    return fig


# Definition of the three intervals around the transcription start site (not to scale)
def _gene_intervals(ax) -> None:
    ax.set(xlim=(0, 10), ylim=(0, 5.1))
    ax.axis('off')
    tss, end = 5.6, 9.9

    # Gene
    ax.plot([2.3, tss], [4.0, 4.0], color='#BBBBBB', lw=5, solid_capstyle='butt')
    ax.plot([tss, end], [4.0, 4.0], color=DARK, lw=5, solid_capstyle='butt')
    ax.plot([tss, tss], [4.0, 4.75], color=DARK, lw=1.4)
    arrow = dict(arrowstyle='-|>', color=DARK, lw=1.4, shrinkA=0, shrinkB=0)
    ax.annotate('', xy=(tss + 1.3, 4.75), xytext=(tss, 4.75), arrowprops=arrow)
    ax.text((tss + end) / 2 + 0.7, 4.32, 'Gene', ha='center', fontsize=9, color=DARK)
    ax.plot([tss, tss], [0.35, 4.0], color='#888888', lw=0.8, ls=':')

    # Intervals
    rows = [
        (2.75, 'TSS', [(tss - 1.2, tss, '50 bp', ORANGE)]),
        (1.7, 'Promoter', [(2.6, tss, '1,000 bp', GREEN), (tss, tss + 1.4, '200 bp', GREEN)]),
        (0.65, 'Gene body', [(tss, end, 'up to 10 kb', BLUE)]),
    ]
    for y, name, parts in rows:
        ax.text(0, y, name, va='center', fontsize=9.5)
        for a, b, text, c in parts:
            ax.add_patch(Rectangle((a, y - 0.36), b - a, 0.72, facecolor=lighten(c, 0.55), edgecolor=c, lw=1))
            ax.text((a + b) / 2, y, text, ha='center', va='center', fontsize=8.2)


# Correlation of each feature with expression, in each interval
def _expression_correlations(fig, ax, table: pd.DataFrame) -> None:
    features, intervals = list(EXPRESSION_FEATURES), list(GENE_INTERVALS)
    M = table.pivot(index='feature', columns='interval', values='rho').loc[features, intervals]
    highest = np.max(np.abs(M.to_numpy()))
    limit = np.ceil(10 * highest) / 10
    im = ax.imshow(M, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect='auto')
    for i in range(3):
        for j in range(3):
            v = M.iloc[i, j]
            color = 'white' if abs(v) > 0.7 * limit else DARK
            weight = 'bold' if abs(v) == highest else None
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=10, color=color, fontweight=weight)
    ax.set_xticks(range(3))
    ax.set_xticklabels(intervals)
    ax.set_yticks(range(3))
    ax.set_yticklabels([feature.replace(' ', '\n', 1) for feature in features])
    ax.tick_params(length=0)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.04, ticks=[-limit, 0, limit])
    ax.set_title('Correlation with expression ($\\rho$)', **TITLE)


# Expression against the feature and interval with the strongest correlation
def _best_expression_correlation(ax, result: Dict[str, object]) -> None:
    table = result['table']
    best = table.loc[table['rho'].abs().idxmax()]
    x = result['profiles'][best['feature'], best['interval']]
    y = result['expression']
    mask = np.isfinite(x) & np.isfinite(y) & (y > 0)
    x = x[mask]
    y = np.log10(y[mask])
    x_lim = np.quantile(x, [0.001, 0.999])
    y_lim = np.quantile(y, [0.001, 1])
    ax.hexbin(
        x, y,
        gridsize=55,
        bins='log',
        mincnt=1,
        cmap='Blues',
        linewidths=0,
        extent=(x_lim[0], x_lim[1], y_lim[0], y_lim[1])
    )
    idx = np.argsort(x)
    model = IsotonicRegression(increasing=bool(best['rho'] > 0))
    model.fit(x, y)
    ax.plot(x[idx], model.predict(x[idx]), color=ORANGE, lw=2.4, label='Isotonic regression')
    ax.set(
        xlim=x_lim,
        ylim=y_lim,
        xlabel=f'{best["feature"]} ({best["interval"].lower()})',
        ylabel='Mean expression (log$_{10}$)'
    )
    ax.legend(loc='lower left')
    ax.set_title(f'{len(x):,} genes: $\\rho$ = {best["rho"]:.2f}', **TITLE)


# Distribution of one feature in the housekeeping genes and in the other genes
def _housekeeping_densities(ax, x: np.ndarray, housekeeping: np.ndarray, feature: str, row: pd.Series) -> None:
    finite = np.isfinite(x)
    if feature == 'CpG methylation':
        grid = np.linspace(0, 1, 300)
    else:
        lo, hi = np.quantile(x[finite], [0.005, 0.995])
        grid = np.linspace(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo), 300)
    for mask, c, name in [(~housekeeping, GREY, 'Other genes'), (housekeeping, GREEN, 'Housekeeping')]:
        values = x[mask & finite]
        density = scipy.stats.gaussian_kde(values)(grid)
        ax.fill_between(grid, density, color=lighten(c, 0.8), alpha=0.7, lw=0)
        ax.plot(grid, density, color=c, lw=1.9, label=f'{name} (n = {len(values):,})')
    ax.set(xlim=(grid[0], grid[-1]), xlabel=feature)
    ax.set_ylim(0, ax.get_ylim()[1])
    title = f'AUROC {row["hk_auroc"]:.2f}, {stats.format_p(row["hk_p"])}'
    ax.set_title(title, fontsize=9, fontweight='normal', pad=4)
    ax.grid(axis='x', visible=False)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))


# Correlation of the cfDNA of controls with gene expression, and comparison of housekeeping genes with the other genes
def gene_expression_figure(result: Dict[str, object]):
    table = result['table']
    fig = plt.figure(figsize=(WIDTH, 9.6))

    # Correlation with expression
    left = fig.add_gridspec(
        3, 1,
        left=0.125,
        right=0.36,
        top=0.95,
        bottom=0.065,
        hspace=0.42,
        height_ratios=[1, 0.85, 1.25]
    )
    ax = fig.add_subplot(left[0])
    _expression_correlations(fig, ax, table)
    letter(ax, 'A', dx=72)

    ax = fig.add_subplot(left[1])
    _gene_intervals(ax)
    ax.set_title('Genomic intervals', **TITLE)
    letter(ax, 'B', dx=72)

    ax = fig.add_subplot(left[2])
    _best_expression_correlation(ax, result)
    letter(ax, 'C', dx=72)

    # Housekeeping genes
    right = fig.add_gridspec(3, 3, left=0.445, right=0.99, top=0.95, bottom=0.065, hspace=0.62, wspace=0.3)
    features = ['CpG methylation', 'Nucleosome positioning', 'Long fragment ratios']
    for i, interval in enumerate(['Gene bodies', 'TSS', 'Promoters']):
        for j, feature in enumerate(features):
            ax = fig.add_subplot(right[i, j])
            row = table[(table['feature'] == feature) & (table['interval'] == interval)].iloc[0]
            _housekeeping_densities(ax, result['profiles'][feature, interval], result['housekeeping'], feature, row)
            if j == 0:
                ax.set_ylabel('Density')
                letter(ax, 'DEF'[i], dx=30, dy=17)
            if j == 1:
                ax.text(
                    0.5, 1.2, interval,
                    transform=ax.transAxes,
                    ha='center',
                    va='bottom',
                    fontsize=12,
                    fontweight='bold'
                )
                handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.72, -0.012), ncol=2)
    finish(fig)
    return fig


# Proportions of the lineages found in both atlases, by methylation (MetDecode) and by fragmentation
def deconvolution_comparison_figure(meth: pd.DataFrame, frag: pd.DataFrame, groups: np.ndarray):
    groups = np.asarray(groups)
    correlations = {lineage: scipy.stats.spearmanr(meth[lineage], frag[lineage]) for lineage in meth}
    order = sorted(meth, key=lambda lineage: -correlations[lineage][0])
    fig, axs = plt.subplots(2, 3, figsize=(WIDTH, 7.4), gridspec_kw=dict(wspace=0.24, hspace=0.42))
    axs = axs.flatten()
    for k, (ax, lineage) in enumerate(zip(axs, order)):
        x = 100 * meth[lineage].to_numpy()
        y = 100 * frag[lineage].to_numpy()
        for g, name in [('Control', 'Controls'), ('Cancer', 'Colorectal cancer')]:
            mask = (groups == g)
            ax.scatter(
                x[mask], y[mask],
                s=19,
                color=GROUP_COLORS[g],
                alpha=0.8,
                edgecolor='white',
                lw=0.35,
                label=f'{name} (n = {int(np.sum(mask))})',
                zorder=3
            )

        # Regression line
        xs = np.asarray([np.min(x), np.max(x)])
        ax.plot(xs, np.polyval(np.polyfit(x, y, 1), xs), color=DARK, lw=1.8, zorder=4)

        ax.set(xlabel='Methylation (%, MetDecode)', ylabel='Fragmentation (%)')
        ax.set_title(lineage, fontsize=12, fontweight='bold', pad=20)
        rho, p = correlations[lineage]
        text = rf'$\rho$ = {rho:.2f}, {stats.format_p(p)}'
        ax.text(0.5, 1.02, text, transform=ax.transAxes, ha='center', va='bottom', fontsize=9.5)
        letter(ax, 'ABCDEF'[k], dx=26, dy=12)
    for ax in axs[len(order):]:
        ax.axis('off')
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, bbox_to_anchor=(0.5, 0.005), fontsize=10)
    finish(fig)
    return fig


# Amplitude of the GC trend of each control, without and with the weights
def _gc_amplitudes(ax, amplitude: pd.DataFrame, colors: Sequence[str]) -> None:
    n = len(amplitude)
    A = 100 * amplitude[['raw', 'weighted']].to_numpy()
    highest = np.max(A)
    ax.set(xlim=(-0.5, 1.5), ylim=(0, 1.2 * highest))
    ax.plot([0.12, 0.88], A.T, color='#CCCCCC', lw=0.45, zorder=1)
    for i, c in enumerate(colors):
        ax.scatter(np.full(n, 0.12 + 0.76 * i), A[:, i], s=9, color=c, lw=0, alpha=0.6, zorder=2)

        # Median and quartiles
        q1, median, q3 = np.quantile(A[:, i], [0.25, 0.5, 0.75])
        x = -0.12 + 1.24 * i
        ax.plot([x, x], [q1, q3], color=DARK, lw=3, solid_capstyle='round')
        ax.plot(x, median, 'o', ms=6.5, color='white', mec=DARK, mew=1.6)
        ax.text(x, q3 + 0.025 * highest, f'{median:.1f}', ha='center', va='bottom', fontsize=9.5)
    p = scipy.stats.wilcoxon(A[:, 0], A[:, 1]).pvalue
    plotting.add_bracket(ax, 0.12, 0.88, 1.06 * highest, stats.format_p(p), h=0.02 * highest, fontsize=9.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Without weights', 'With weights'])
    ax.set_ylabel('Amplitude of the GC trend (%)')
    ax.grid(axis='x', visible=False)
    ax.set_title(f'All controls (n = {n})', **TITLE)
    letter(ax, 'E', dx=30)


# GC-content against coverage in randomly chosen controls (without and with the GCparagon weights), and GC trends of all
def gc_bias_figure(result: Dict[str, object], n_samples: int = 8, random_state: int = 0):
    gc, grid, amplitude = result['gc'], result['grid'], result['amplitude']
    profiles, trends = result['profiles'], result['trends']
    rng = np.random.default_rng(random_state)
    chosen = np.sort(rng.choice(len(amplitude), n_samples, replace=False))
    keys = ['raw', 'weighted']
    names = ['Without weights', 'With GCparagon weights']
    colors = [GREY, GREEN]
    fig = plt.figure(figsize=(WIDTH, 7.6))

    # Randomly chosen controls
    top = fig.add_gridspec(2, n_samples, left=0.06, right=0.99, top=0.93, bottom=0.51, wspace=0.12, hspace=0.42)
    xlim = np.quantile(gc, [0.002, 0.998]) + [-0.01, 0.01]
    for i, (key, name, c) in enumerate(zip(keys, names, colors)):
        for j, s in enumerate(chosen):
            ax = fig.add_subplot(top[i, j])
            ax.scatter(gc, profiles[key][s], s=3, color=lighten(c, 0.25), alpha=0.35, lw=0, rasterized=True)
            ax.plot(grid, trends[key][s], color=ORANGE, lw=2.2)
            ax.set(xlim=xlim, ylim=(0.6, 1.4), xticks=[0.35, 0.45, 0.55], yticks=[0.6, 0.8, 1, 1.2, 1.4])
            ax.set_xticklabels(['35', '45', '55'] if i == 1 else [])
            if j == 0:
                ax.set_ylabel('Relative coverage')
                letter(ax, 'AB'[i], dx=30, dy=6)
            else:
                ax.set_yticklabels([])
        box = ax.get_position()
        fig.text(0.525, box.y1 + 0.012, name, ha='center', va='bottom', fontsize=12, fontweight='bold')
    text = f'GC-content of the bin (%), {n_samples} randomly chosen controls'
    fig.text(0.525, 0.455, text, ha='center', fontsize=10)

    # GC trends of all the controls
    bottom = fig.add_gridspec(1, 3, left=0.06, right=0.99, top=0.365, bottom=0.075, wspace=0.26)
    lowest = min(np.min(trend) for trend in trends.values())
    highest = max(np.max(trend) for trend in trends.values())
    for i, (key, name, c) in enumerate(zip(keys, names, colors)):
        ax = fig.add_subplot(bottom[i])
        ax.plot(100 * grid, trends[key].T, color=c, lw=0.5, alpha=0.35)
        ax.plot(100 * grid, np.median(trends[key], axis=0), color=DARK, lw=2.4, label='Median')
        ax.axhline(1, color='#AAAAAA', lw=0.8, ls='--')
        ax.set(ylim=(lowest - 0.02, highest + 0.02), xlabel='GC-content (%)', ylabel='Fitted relative coverage')
        ax.set_title(f'GC trends, {name[0].lower() + name[1:]}', **TITLE)
        ax.legend(loc='lower right')
        letter(ax, 'CD'[i], dx=30)

    _gc_amplitudes(fig.add_subplot(bottom[2]), amplitude, colors)
    finish(fig)
    return fig


# Group of each sample of a dataset (0: control, 1-4: stage, 5: unknown stage), and limits between groups
def _stage_groups(dataset) -> Tuple[np.ndarray, List[int]]:
    stage = dataset.stage.astype(float)
    group = np.where(np.isfinite(stage), stage, 5)
    group[dataset.y == 0] = 0
    group = group.astype(int)
    edges = [0] + [int(np.sum(group <= g)) for g in range(6)]
    return group, edges


# Names and colors of the groups of samples, above the predictions
def _stage_strip(fig, inner, title: str, panel: str, edges: List[int]) -> None:
    n = edges[-1]
    names = ['Controls', 'I', 'II', 'III', 'IV', 'Unknown']
    if edges[-1] - edges[-2] <= 0.06 * n:
        names[-1] = '?'
    ax = fig.add_subplot(inner[0, 0])
    ax.set(xlim=(0, n), ylim=(0, 1))
    ax.axis('off')
    for a, b, name in zip(edges[:-1], edges[1:], names):
        if b > a:
            ax.text((a + b) / 2, 0.15, name, ha='center', va='bottom', fontsize=9.5)
    ax.set_title(title, fontsize=12, fontweight='bold', pad=8)
    ax.text(-0.235, 1.4, panel, transform=ax.transAxes, fontsize=15, fontweight='bold', va='bottom')

    colors = [BLUE] + [STAGE_COLORS[s] for s in ('I', 'II', 'III', 'IV', 'Unknown')]
    ax = fig.add_subplot(inner[1, 0])
    for a, b, c in zip(edges[:-1], edges[1:], colors):
        ax.add_patch(Rectangle((a, 0), b - a, 1, color=c, lw=0))
    ax.set(xlim=(0, n), ylim=(0, 1), xticks=[], yticks=[0.5])
    ax.set_yticklabels(['Cancer stage'], fontsize=9.5)
    ax.tick_params(length=0)
    ax.grid(False)
    ax.spines[:].set_visible(False)


# Decision function of the single-modality models and of the fused models (last rows), one column per sample
def predictions_figure(datasets: Dict[str, object], scores: Dict[str, Dict[str, np.ndarray]], fusion: Sequence[str]):
    first = next(iter(scores))
    aurocs = {}
    for name, dataset in datasets.items():
        aurocs[name] = {row: stats.auroc_ci(dataset.y, scores[name][row])[0] for row in scores[first]}

    # Single modalities by decreasing AUROC in the first dataset, then the fused models after a gap
    single = [row for row in scores[first] if row not in fusion]
    single.sort(key=lambda row: -aurocs[first][row])
    rows = single + list(fusion)
    weights = ['bold' if row in fusion else 'normal' for row in rows]
    gap = 0.35
    position = np.arange(len(rows)) + gap * (np.arange(len(rows)) >= len(single))

    fig = plt.figure(figsize=(WIDTH, 4.55 * len(datasets) + 0.3))
    outer = fig.add_gridspec(len(datasets), 1, left=0.2, right=0.985, top=0.955, bottom=0.075, hspace=0.27)
    for k, (name, dataset) in enumerate(datasets.items()):
        inner = outer[k].subgridspec(
            3, 2,
            height_ratios=[0.055, 0.055, 1],
            width_ratios=[1, 0.065],
            hspace=0.035,
            wspace=0.015
        )

        # Sort the samples by stage, then by score of the last model
        group, edges = _stage_groups(dataset)
        order = np.lexsort((scores[name][rows[-1]], group))
        n = len(order)
        title = f'{name}: {int(np.sum(dataset.y == 0))} controls, {int(np.sum(dataset.y))} cancers'
        _stage_strip(fig, inner, title, 'AB'[k], edges)

        # Decision functions
        ax = fig.add_subplot(inner[2, 0])
        for y, row in zip(position, rows):
            image = ax.imshow(
                scores[name][row][order][np.newaxis],
                extent=(0, n, y + 0.5, y - 0.5),
                aspect='auto',
                cmap=DIVERGING,
                vmin=-3,
                vmax=3,
                interpolation='nearest'
            )
        for edge in edges[1:-1]:
            if 0 < edge < n:
                ax.axvline(edge, color=DARK, lw=1.1)
        ax.set(xlim=(0, n), ylim=(position[-1] + 0.5, -0.5), xticks=[])
        ax.set_yticks(position)
        ax.set_yticklabels(rows, fontsize=9.5)
        for label, weight in zip(ax.get_yticklabels(), weights):
            label.set_fontweight(weight)
        ax.tick_params(length=0)
        ax.grid(False)
        ax.spines[:].set_visible(False)

        # AUROCs
        side = fig.add_subplot(inner[2, 1], sharey=ax)
        side.axis('off')
        side.set_xlim(0, 1)
        for y, row, weight in zip(position, rows, weights):
            side.text(0.5, y, f'{aurocs[name][row]:.3f}', ha='center', va='center', fontsize=9.5, fontweight=weight)
        side.text(0.5, -0.75, 'AUROC', ha='center', va='bottom', fontsize=9.5)

    cax = fig.add_axes([0.42, 0.038, 0.34, 0.012 if len(datasets) > 1 else 0.022])
    bar = fig.colorbar(image, cax=cax, orientation='horizontal', extend='both')
    bar.set_label('Decision function (0: median of the training controls)', fontsize=9.5)
    finish(fig)
    return pd.DataFrame(aurocs).loc[rows]
