"""
可视化模块
==========
读 ../output/training_data.json 和 ../output/model_params.json，生成图表。

用法: python visualization.py
输出: ../output/fig1_wind_effect.png, fig2_temp_effect.png, fig3_regression.png
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import json, os

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(CODE_DIR, '..', 'output')
os.makedirs(OUT_DIR, exist_ok=True)

T0, STOP = 160.0, 80.0

def load():
    with open(os.path.join(OUT_DIR, 'training_data.json'), 'r', encoding='utf-8') as f:
        data = json.load(f)
    with open(os.path.join(OUT_DIR, 'model_params.json'), 'r', encoding='utf-8') as f:
        model = json.load(f)
    return data, model

# ============================================================
# Fig1: Wind effect (Tair=25°C)
# ============================================================
def plot_wind(data):
    acw = sorted([d for d in data if 'ACW14' in d['label'] and d['air_temp']==25 and '夜间' not in d['label']], key=lambda d: d['wind_kmh'])
    acb = sorted([d for d in data if 'ACB28' in d['label'] and d['air_temp']==25 and '夜间' not in d['label']], key=lambda d: d['wind_kmh'])
    C = plt.cm.tab10.colors

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for i, d in enumerate(acw):
        t = [p[0] for p in d['curve']]; T = [p[1] for p in d['curve']]
        ax1.plot(t, T, 'o-', color=C[i], markersize=5, linewidth=1.8, label=f'{d["wind_kmh"]} km/h (k={d["k"]:.4f})')
    ax1.axhline(STOP, color='#E74C3C', linestyle='--', linewidth=1, alpha=0.5)
    ax1.set(xlabel='Time (min)', ylabel='Temperature (°C)', title='Wind Speed Effect (ACW14, Tair=25°C)', xlim=(-1,33), ylim=(25,170))
    ax1.legend(fontsize=8); ax1.grid(alpha=0.3)

    w = [d['wind_kmh'] for d in acw]
    ax2.scatter(w, [d['k'] for d in acw], color=C[0], s=80, zorder=5, label='ACW14')
    ax2.plot(w, [d['k'] for d in acw], 'o-', color=C[0], lw=1.5, alpha=0.6)
    ax2.scatter(w, [d['k'] for d in acb], color=C[5], s=80, zorder=5, marker='s', label='ACB28')
    ax2.plot(w, [d['k'] for d in acb], 's--', color=C[5], lw=1.5, alpha=0.6)
    for d in acw: ax2.text(d['wind_kmh']+0.3, d['k']+0.0005, f'{d["k"]:.4f}', fontsize=8, color=C[0])
    for d in acb: ax2.text(d['wind_kmh']+0.3, d['k']-0.0015, f'{d["k"]:.4f}', fontsize=8, color=C[5])
    ax2.set(xlabel='Wind Speed (km/h)', ylabel='k', title='k vs Wind Speed (Tair=25°C)')
    ax2.legend(fontsize=9); ax2.grid(alpha=0.3)

    fig.tight_layout()
    p = os.path.join(OUT_DIR, 'fig1_wind_effect.png')
    fig.savefig(p, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f'  [OK] {p}')

# ============================================================
# Fig2: Temperature effect (Wind=0)
# ============================================================
def plot_temp(data):
    acw = sorted([d for d in data if 'ACW14' in d['label'] and d['wind_kmh']==0 and '无风' not in d['label']], key=lambda d: d['air_temp'])
    acb = sorted([d for d in data if 'ACB28' in d['label'] and d['wind_kmh']==0 and '无风' not in d['label']], key=lambda d: d['air_temp'])
    cmap = plt.cm.RdYlBu_r; norm = plt.Normalize(23, 34)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for d in acw:
        c = cmap(norm(d['air_temp']))
        t = [p[0] for p in d['curve']]; T = [p[1] for p in d['curve']]
        ax1.plot(t, T, 'o-', color=c, markersize=5, linewidth=1.8, label=f'{d["air_temp"]}°C (k={d["k"]:.4f})')
    ax1.axhline(STOP, color='#E74C3C', linestyle='--', linewidth=1, alpha=0.5)
    ax1.set(xlabel='Time (min)', ylabel='Temperature (°C)', title='Air Temperature Effect (ACW14, Wind=0)', xlim=(-1,33), ylim=(25,170))
    ax1.legend(fontsize=7); ax1.grid(alpha=0.3)

    ax2.scatter([d['air_temp'] for d in acw], [d['k'] for d in acw], color='#2a78d6', s=100, zorder=5, label='ACW14')
    ax2.scatter([d['air_temp'] for d in acb], [d['k'] for d in acb], color='#eb6834', s=100, zorder=5, marker='s', label='ACB28')
    for d in acw: ax2.text(d['air_temp']+0.15, d['k']+0.0003, f'{d["k"]:.4f}', fontsize=8, color='#2a78d6')
    for d in acb: ax2.text(d['air_temp']+0.15, d['k']-0.001, f'{d["k"]:.4f}', fontsize=8, color='#eb6834')
    aa = [d['air_temp'] for d in acw+acb]; ak = [d['k'] for d in acw+acb]
    z = np.polyfit(aa, ak, 1)
    xf = np.linspace(23, 34, 50)
    ax2.plot(xf, np.polyval(z, xf), '--', color='#888', lw=1)
    ax2.text(0.95, 0.12, f'slope={z[0]:.5f} (Tair↑→k↓)', transform=ax2.transAxes, fontsize=9, ha='right', bbox=dict(facecolor='#f0f4f8', alpha=0.8))
    ax2.set(xlabel='Air Temperature (°C)', ylabel='k', title='k vs Air Temperature (Wind=0)')
    ax2.legend(fontsize=9); ax2.grid(alpha=0.3)

    fig.tight_layout()
    p = os.path.join(OUT_DIR, 'fig2_temp_effect.png')
    fig.savefig(p, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f'  [OK] {p}')

# ============================================================
# Fig3: Regression (k predicted vs actual)
# ============================================================
def plot_regression(data, model):
    fig, ax = plt.subplots(figsize=(8, 6))
    k_min, k_max = 0.018, 0.052
    ax.plot([k_min, k_max], [k_min, k_max], '--', color='#ccc', lw=0.8)

    # Continuous colormap for temperature (handles any value)
    all_airs = [d['air_temp'] for d in data]
    t_min, t_max = min(all_airs), max(all_airs)
    cmap = plt.cm.RdYlBu_r
    norm = plt.Normalize(t_min, t_max)

    # Wind sizes (continuous-like, handles any value by mapping to size range)
    all_winds = [d['wind_kmh'] for d in data]
    w_min, w_max = min(all_winds), max(all_winds)

    td = model['training_data']

    for i, d in enumerate(data):
        air = d['air_temp']; wind = d['wind_kmh']
        marker = 's' if 'ACB28' in d['label'] else 'o'
        # Map wind to size 30-180
        size = 30 + 150 * (wind - w_min) / (w_max - w_min + 0.01)
        ax.scatter(td[i]['k_predicted'], d['k'], color=cmap(norm(air)),
                   marker=marker, s=size, zorder=5,
                   edgecolors='#333', lw=0.5)

    # Colorbar for temperature (continuous, auto-scales)
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax)
    cbar.set_label('Air Temperature (°C)', fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    # Wind legend - use moderate fixed sizes, not proportional to avoid overlap
    w_vals = sorted(set(all_winds))
    if len(w_vals) > 5:
        w_vals = [w_min, w_min + (w_max-w_min)/3, w_min + 2*(w_max-w_min)/3, w_max]
    w_vals = [round(w) for w in w_vals]
    lw = [Line2D([0],[0], marker='o', color='w', markerfacecolor='#555',
                 markersize=5+i*3, label=f'{w} km/h')
          for i, w in enumerate(w_vals)]
    # Mix type legend
    lm = [Line2D([0],[0], marker='o', color='w', markerfacecolor='#555', markersize=8, label='ACW14'),
          Line2D([0],[0], marker='s', color='w', markerfacecolor='#555', markersize=8, label='ACB28')]
    l1 = ax.legend(handles=lw, title='Wind (size)', fontsize=7, title_fontsize=8,
                   loc='lower right', framealpha=0.8, handletextpad=1.0,
                   labelspacing=1.6, handlelength=1.5, borderpad=0.6)
    ax.add_artist(l1)
    ax.legend(handles=lm, title='Mix (shape)', fontsize=7, title_fontsize=8,
              loc='center right', framealpha=0.8)

    ax.set(xlabel='Predicted k', ylabel='Actual k', title='Model Fit: Predicted vs Actual k',
           xlim=(k_min,k_max), ylim=(k_min,k_max))
    ax.grid(alpha=0.3)

    c = model['coefficients']; r2 = model['performance']['r2']
    fig.text(0.5, 0.01, f'R² = {r2}    k = {c["beta0"]} + {c["beta1"]}·Tair + {c["beta2"]}·Wind',
             ha='center', va='bottom', fontsize=11,
             bbox=dict(boxstyle='round', facecolor='#f0f4f8', alpha=0.9))

    fig.tight_layout(rect=[0, 0.06, 1, 1])
    p = os.path.join(OUT_DIR, 'fig3_regression.png')
    fig.savefig(p, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f'  [OK] {p}')

# ============================================================
if __name__ == '__main__':
    print('Generating charts...')
    data, model = load()
    c = model['coefficients']
    print(f'Model: k = {c["beta0"]} + {c["beta1"]}*Tair + {c["beta2"]}*Wind  (R²={model["performance"]["r2"]})')
    print()
    plot_wind(data)
    plot_temp(data)
    plot_regression(data, model)
    print('\nDone!')
