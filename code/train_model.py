"""
模型训练模块
============
读取 training_data.json，使用 scikit-learn 训练预测模型。
包含 Ridge 回归 + Leave-One-Out 交叉验证，自动选最优模型。

用法: python train_model.py
"""

import numpy as np
import json, os, re, warnings
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut

warnings.filterwarnings('ignore')  # 屏蔽 LeaveOneOut 单样本 R² 警告

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(CODE_DIR, '..', 'output')


def load():
    with open(os.path.join(OUT_DIR, 'training_data.json'), 'r', encoding='utf-8') as f:
        return json.load(f)


def train(data):
    N = len(data)
    airs = np.array([d['air_temp'] for d in data], dtype=float).reshape(-1, 1)
    winds = np.array([d['wind_kmh'] for d in data], dtype=float).reshape(-1, 1)
    ks = np.array([d['k'] for d in data], dtype=float)
    X = np.column_stack([airs, winds])

    # RidgeCV: 自动试6个alpha, 留一法CV打分, 选最优alpha
    alphas = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]
    model = RidgeCV(alphas=alphas, fit_intercept=True, cv=LeaveOneOut())
    model.fit(X, ks)
    pred = model.predict(X)
    r2 = model.score(X, ks)
    rmse_val = float(np.sqrt(np.mean((ks - pred) ** 2)))

    b0 = float(model.intercept_)
    b1, b2 = float(model.coef_[0]), float(model.coef_[1])

    return {
        'method': 'RidgeCV + Leave-One-Out CV (scikit-learn)',
        'n_samples': N,
        'selected_alpha': float(model.alpha_),
        'alphas_tested': alphas,
        'cv_method': 'LeaveOneOut',
        'coefficients': {
            'beta0': round(b0, 6),
            'beta1': round(b1, 6),
            'beta2': round(b2, 6),
        },
        'performance': {
            'r2': round(float(r2), 4),
            'rmse': round(float(rmse_val), 6),
        },
        'interpretation': {
            'beta1': '气温↑ → k↓ → 冷却变慢' if b1 < 0 else '气温↑ → k↑ → 冷却变快',
            'beta2': '风速↑ → k↑ → 冷却变快' if b2 > 0 else '风速↑ → k↓ → 冷却变慢',
        },
        'training_data': [
            {'label': d['label'], 'air_temp': d['air_temp'],
             'wind_kmh': d['wind_kmh'], 'k_actual': d['k'],
             'k_predicted': round(float(pred[i]), 6)}
            for i, d in enumerate(data)
        ],
    }


def export(model):
    path = os.path.join(OUT_DIR, 'model_params.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(model, f, ensure_ascii=False, indent=2)
    print(f'[OK] {path}')

    c, p = model['coefficients'], model['performance']
    print(f'\n{"="*55}')
    print(f'  RidgeCV + Leave-One-Out CV')
    print(f'  Selected α = {model["selected_alpha"]}  (tested: {model["alphas_tested"]})')
    print(f'  k = {c["beta0"]} + {c["beta1"]}*Tair + {c["beta2"]}*Wind')
    print(f'  R² = {p["r2"]}   RMSE = {p["rmse"]}')
    print(f'  {model["interpretation"]["beta1"]}')
    print(f'  {model["interpretation"]["beta2"]}')
    print(f'{"="*55}')

    # Sync HTML
    html_path = os.path.join(CODE_DIR, '..', 'index.html')
    if os.path.exists(html_path):
        with open(html_path, 'r', encoding='utf-8') as f:
            html = f.read()
        html = re.sub(
            r'const MODEL = \{[^}]+\}',
            f'const MODEL = {{"b0":{c["beta0"]},"b1":{c["beta1"]},"b2":{c["beta2"]},"R2":{p["r2"]}}}', html)
        html = re.sub(
            r'<p class="sub">.*?</p>',
            f'<p class="sub">RidgeCV + Leave-One-Out CV · k = {c["beta0"]} + {c["beta1"]}×T<sub>air</sub> + {c["beta2"]}×Wind · R² = {p["r2"]} · Hashim et al. (2016)</p>', html)
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html)
        print(f'[OK] {html_path} (synced)')


if __name__ == '__main__':
    data = load()
    print(f'Loaded {len(data)} samples')
    model = train(data)
    export(model)
