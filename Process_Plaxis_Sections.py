# -*- coding: utf-8 -*-
"""
Process residual displacement profiles from PLAXIS cross-sections.
"""

import os, glob, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

#%% Inputs

Tc = 0.5

script_dir = os.path.dirname(os.path.abspath(__file__))
base_folder = os.path.join(script_dir, f"T = {Tc}s", "Cross_sections")

motion_class_map = {
    0.5: {
        'CAS':  [1035, 4846, 8486],
        'SLAB': [2000019, 5000133, 7006355],
        'WVF':  [1002, 2646, 3274],
    },
    1.0: {
        'CAS':  [850, 1202, 1304],
        'SLAB': [2000067, 4032463, 6001145],
        'WVF':  [4869, 5776, 6879],
    },
    1.5: {
        'CAS':  [78, 931, 3477],
        'SLAB': [1270, 1289, 7004779],
        'WVF':  [188, 1762, 4881],
    },
}

if Tc == 0.5:
    hazard_weights = {'CAS': 0.35, 'WVF': 0.27, 'SLAB': 0.38}
elif Tc == 1.0:
    hazard_weights = {'CAS': 0.35, 'WVF': 0.35, 'SLAB': 0.3}
elif Tc == 1.5:
    hazard_weights = {'CAS': 0.35, 'WVF': 0.40, 'SLAB': 0.25}

profile_types = [
    'left_xdisp', 'left_ydisp',
    'island b crest_xdisp', 'island b crest_ydisp',
    'island b toe_xdisp', 'island b toe_ydisp',
    'island a toe_xdisp', 'island a toe_ydisp',
    'island a crest_xdisp', 'island a crest_ydisp',
    'right_xdisp', 'right_ydisp'
]

out_txt = os.path.join(base_folder, 'results_txt')
out_fig = os.path.join(base_folder, 'results_fig')
os.makedirs(out_txt, exist_ok=True)
os.makedirs(out_fig, exist_ok=True)

#%% Reverse lookup: motion number -> source class

source_classes = list(motion_class_map[Tc].keys())

motion_to_class = {}
for cls, motions in motion_class_map[Tc].items():
    for m in motions:
        motion_to_class[m] = cls

#%% Functions

def get_motion_number(filename):
    base = os.path.splitext(os.path.basename(filename))[0]
    match = re.search(r'Motion[_\s]*(\d+)', base)
    if not match:
        raise ValueError(f"Could not parse motion number from '{filename}'")
    return int(match.group(1))


def read_csv_plaxis(fpath):
    with open(fpath, 'r') as f:
        first_line = f.readline().strip()
    if first_line.upper().startswith('SEP='):
        df = pd.read_csv(fpath, sep=first_line[4:], skiprows=1)
    else:
        df = pd.read_csv(fpath, sep=None, engine='python')
    df.columns = df.columns.str.strip()
    return df


def align_to_reference_depth(depth_ref, depth_vals, values):
    order = np.argsort(depth_vals)
    depth_sorted = np.asarray(depth_vals)[order]
    values_sorted = np.asarray(values)[order]
    return np.interp(depth_ref, depth_sorted, values_sorted)


def compute_weighted_stats(results_by_source, hazard_weights, depth):
    arrays = [v for v in results_by_source.values() if np.asarray(v).ndim == 2]
    if not arrays:
        return pd.DataFrame(), np.empty((len(depth), 0))

    all_results = np.column_stack(arrays)
    n = len(depth)
    n_classes = len(results_by_source)

    w_mean      = np.zeros(n)
    w_mean_log  = np.zeros(n)
    w_mean_logp = np.zeros(n)
    w_mean_logm = np.zeros(n)
    mean_simple = np.zeros(n)

    for key, values in results_by_source.items():
        if values.ndim < 2:
            continue
        log_v = np.log(np.clip(values, 1e-15, None))
        w     = hazard_weights[key]
        mu    = np.mean(log_v, axis=1)
        sigma = np.std(log_v, axis=1, ddof=1)

        w_mean      += w * np.mean(values, axis=1)
        w_mean_log  += w * mu
        w_mean_logp += w * (mu + sigma)
        w_mean_logm += w * (mu - sigma)
        mean_simple += np.mean(values, axis=1) / n_classes

    summary = pd.DataFrame({
        'Depth (m)':        depth,
        'Mean':             mean_simple,
        'W Mean':           w_mean,
        'W Mean_log':       np.exp(w_mean_log),
        'W Mean_log+1std':  np.exp(w_mean_logp),
        'W Mean_log-1std':  np.exp(w_mean_logm),
    })
    return summary, all_results


def plot_profile(depth, all_results, summary, profile_name, value_col, save_path):
    fig, ax = plt.subplots(figsize=(6, 8))

    ax.plot(all_results, depth, c=(0.5, 0.5, 0.5), lw=0.6, alpha=0.5)
    ax.plot(summary['W Mean_log'],      depth, '--k', lw=2.2, label='W Mean (log)')
    ax.plot(summary['W Mean_log+1std'], depth, '--k', lw=1.5, alpha=0.7, label='+1 std')
    ax.plot(summary['W Mean_log-1std'], depth, '--k', lw=1.5, alpha=0.7, label='-1 std')

    xlabel = r'$u_{x,res}$ (m)' if 'x' in value_col else r'$u_{y,res}$ (m)'
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Depth (m)')
    ax.set_title(f'{profile_name}  |  Tc = {Tc}s')
    ax.xaxis.set_minor_locator(MultipleLocator(0.05))
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, which='both', alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)

#%% Main loop

stored = {}

for profile in profile_types:
    value_column = 'Uy_RESID' if 'ydisp' in profile else 'Ux_RESID'

    pattern = os.path.join(base_folder, f"{profile}_profile_Motion*.csv")
    csv_files = sorted(glob.glob(pattern))

    results_by_source = {cls: [] for cls in source_classes}
    depth = None

    for fpath in csv_files:
        motion_num = get_motion_number(fpath)
        if motion_num not in motion_to_class:
            continue

        cls = motion_to_class[motion_num]
        df = read_csv_plaxis(fpath)

        y_vals = np.asarray(df['y'].values, dtype=float)
        series = np.abs(np.asarray(df[value_column].values, dtype=float))

        if depth is None:
            depth = y_vals
        else:
            series = align_to_reference_depth(depth, y_vals, series)

        results_by_source[cls].append(series)

    for cls in source_classes:
        if results_by_source[cls]:
            results_by_source[cls] = np.column_stack(results_by_source[cls])
        else:
            results_by_source[cls] = np.empty((0,))  # empty placeholder

    summary, all_results = compute_weighted_stats(results_by_source, hazard_weights, depth)
    stored[profile] = (depth, all_results, summary, value_column)

    summary.to_csv(os.path.join(out_txt, f"{profile}_Tc{Tc}_summary.txt"),
                   sep='\t', index=False, float_format='%.6f')

    plot_profile(depth, all_results, summary, profile, value_column,
                 os.path.join(out_fig, f"{profile}_Tc{Tc}.png"))

#%% Combined plots

locations = ['left', 'island b crest', 'island b toe', 'island a toe', 'island a crest', 'right']
display_names = {
    'left': 'LEFT',
    'island b crest': 'ISLAND B CREST',
    'island b toe': 'ISLAND B TOE',
    'island a toe': 'ISLAND A TOE',
    'island a crest': 'ISLAND A CREST',
    'right': 'RIGHT',
}
legend_fontsize = 9

for direction in ['xdisp', 'ydisp']:
    fig_c, axes = plt.subplots(1, len(locations), figsize=(18, 4.5), sharey=True)
    axes = np.atleast_1d(axes)

    for col, loc in enumerate(locations):
        ax = axes[col]
        profile_key = f"{loc}_{direction}"
        if profile_key not in stored:
            ax.set_title(display_names[loc])
            continue
        depth, all_results, summary, val_col = stored[profile_key]

        ax.plot(all_results, depth, c=(0.5, 0.5, 0.5), lw=0.6, alpha=0.5)
        ax.plot(summary['W Mean_log'], depth, '--k', lw=2.2, label='W Mean (log)')
        ax.plot(summary['W Mean_log+1std'], depth, '--k', lw=1.5, alpha=0.7, label='+1 std')
        ax.plot(summary['W Mean_log-1std'], depth, '--k', lw=1.5, alpha=0.7, label='-1 std')

        if direction == 'xdisp' and loc in ['island a crest', 'island b crest']:
            ax.axvline(x=0.5, color='red', ls='--', lw=1.5, label=r'Limit $u_{x}$ = 0.5 m')
        if direction == 'ydisp' and loc in ['island a crest', 'island b crest']:
            ax.axvline(x=0.15, color='red', ls='--', lw=1.5, label=r'Limit $u_{y}$ = 0.15 m')

        ax.set_title(display_names[loc])
        xlabel = r'$u_{x,res}$ (m)' if 'x' in val_col else r'$u_{y,res}$ (m)'
        ax.set_xlabel(xlabel)
        ax.xaxis.set_minor_locator(MultipleLocator(0.05))
        ax.grid(True, which='both', alpha=0.3)
        ax.legend(loc='lower right', fontsize=legend_fontsize)

        if col == 0:
            ax.set_ylabel('Depth (m)')

    dir_label = r'$u_{x,res}$' if direction == 'xdisp' else r'$u_{y,res}$'
    fig_c.suptitle(f'{dir_label}  |  Tc = {Tc}s', fontsize=13)
    fig_c.tight_layout()
    fig_c.savefig(os.path.join(out_fig, f"combined_{direction}_Tc{Tc}.png"), dpi=300)
    plt.close(fig_c)

print("Done with profiles.")

#%% Top-node summary: Ux_RESID and Uy_RESID for every motion (first row)

topnode_specs = [
    ('island a crest', 'xdisp', 'Ux_RESID', 'IA Crest X'),
    ('island a crest', 'ydisp', 'Uy_RESID', 'IA Crest Y'),
    ('island b crest', 'xdisp', 'Ux_RESID', 'IB Crest X'),
    ('island b crest', 'ydisp', 'Uy_RESID', 'IB Crest Y'),
]

topnode_data = []  # list of dicts per motion

for loc, direction, val_col, output_col in topnode_specs:
    pattern = os.path.join(base_folder, f"{loc}_{direction}_profile_Motion*.csv")
    for fpath in sorted(glob.glob(pattern)):
        motion_num = get_motion_number(fpath)
        if motion_num not in motion_to_class:
            continue

        df = read_csv_plaxis(fpath)
        top_val = np.abs(df[val_col].iloc[0])

        existing = [r for r in topnode_data if r['Motion'] == motion_num]
        if existing:
            existing[0][output_col] = top_val
        else:
            topnode_data.append({
                'Motion': motion_num,
                'Source': motion_to_class[motion_num],
                output_col: top_val,
            })

topnode_df = pd.DataFrame(topnode_data)
metric_columns = [c for c in ['IA Crest X', 'IA Crest Y', 'IB Crest X', 'IB Crest Y'] if c in topnode_df.columns]
topnode_cols = ['Motion', 'Source'] + metric_columns
topnode_df = topnode_df[topnode_cols].sort_values('Motion').reset_index(drop=True)

# weighted stats for top node
stats_rows = []

for metric_col in metric_columns:
    w_mean      = 0.0
    w_mean_log  = 0.0
    w_mean_logp = 0.0
    w_mean_logm = 0.0
    mean_simple = 0.0
    n_classes   = len(source_classes)

    for cls in source_classes:
        vals = topnode_df.loc[topnode_df['Source'] == cls, metric_col].dropna().values
        if len(vals) == 0:
            continue
        log_v = np.log(np.clip(vals, 1e-15, None))
        w     = hazard_weights[cls]
        mu    = np.mean(log_v)
        sigma = np.std(log_v, ddof=1)

        w_mean      += w * np.mean(vals)
        w_mean_log  += w * mu
        w_mean_logp += w * (mu + sigma)
        w_mean_logm += w * (mu - sigma)
        mean_simple += np.mean(vals) / n_classes

    stats_rows.append({
        'Statistic': metric_col,
        'Mean':             mean_simple,
        'W Mean':           w_mean,
        'W Mean_log':       np.exp(w_mean_log),
        'W Mean_log+1std':  np.exp(w_mean_logp),
        'W Mean_log-1std':  np.exp(w_mean_logm),
    })

stats_df = pd.DataFrame(stats_rows)

# save both tables
crest_csv_path = os.path.join(out_txt, f"crest_topnode_motions_Tc{Tc}.csv")
topnode_df.to_csv(crest_csv_path, index=False, float_format='%.6f')

stats_csv_path = os.path.join(out_txt, f"crest_topnode_stats_Tc{Tc}.csv")
stats_df.to_csv(stats_csv_path, index=False, float_format='%.6f')

print(f"Crest top-node motions saved: {crest_csv_path}")
print(f"Crest top-node stats saved:   {stats_csv_path}")
print("\nDone.")

#%% Summary table: first value of selected profiles per motion

summary_specs = [
    ('left_xdisp', 'Ux_RESID', 'Residual Δleft X'),
    ('left_ydisp', 'Uy_RESID', 'Residual Δleft Y'),
    ('island a crest_xdisp', 'Ux_RESID', 'Residual ΔIA crest X'),
    ('island a crest_ydisp', 'Uy_RESID', 'Residual ΔIA crest Y'),
    ('island b crest_xdisp', 'Ux_RESID', 'Residual ΔIB crest X'),
    ('island b crest_ydisp', 'Uy_RESID', 'Residual ΔIB crest Y'),
    ('island a toe_xdisp', 'Ux_RESID', 'Residual ΔIA toe X'),
    ('island a toe_ydisp', 'Uy_RESID', 'Residual ΔIA toe Y'),
    ('island b toe_xdisp', 'Ux_RESID', 'Residual ΔIB toe X'),
    ('island b toe_ydisp', 'Uy_RESID', 'Residual ΔIB toe Y'),
    ('right_xdisp', 'Ux_RESID', 'Residual Δright X'),
    ('right_ydisp', 'Uy_RESID', 'Residual Δright Y'),
]

records = []

for profile_name, value_col, output_col in summary_specs:
    pattern = os.path.join(base_folder, f"{profile_name}_profile_Motion*.csv")

    for fpath in sorted(glob.glob(pattern)):
        motion_num = get_motion_number(fpath)
        if motion_num not in motion_to_class:
            continue

        df = read_csv_plaxis(fpath)
        first_val = np.abs(df[value_col].iloc[0])

        records.append({
            'Motion': motion_num,
            'Source': motion_to_class[motion_num],
            'Metric': output_col,
            'Value': first_val,
        })

summary_df = pd.DataFrame(records)

residual_table = (
    summary_df
    .pivot_table(index=['Motion', 'Source'], columns='Metric', values='Value', aggfunc='first')
    .reset_index()
)

ordered_cols = [
    'Motion',
    'Source',
    'Residual Δleft X',
    'Residual Δleft Y',
    'Residual ΔIA crest X',
    'Residual ΔIA crest Y',
    'Residual ΔIB crest X',
    'Residual ΔIB crest Y',
    'Residual ΔIA toe X',
    'Residual ΔIA toe Y',
    'Residual ΔIB toe X',
    'Residual ΔIB toe Y',
    'Residual Δright X',
    'Residual Δright Y',
]

for col in ordered_cols:
    if col not in residual_table.columns:
        residual_table[col] = np.nan

residual_table = residual_table[ordered_cols]
residual_table = residual_table.sort_values('Motion').reset_index(drop=True)

residual_table_path = os.path.join(out_txt, f"residual_top_values_Tc{Tc}.csv")
residual_table.to_csv(residual_table_path, index=False, float_format='%.6f')

print(f"Residual top values table saved: {residual_table_path}")
print("\nDone.")
