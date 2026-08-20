"""
数据提取模块
============
从 Hashim et al. (2016) Table 3 提取原始冷却速率数据，
重建温度-时间曲线，拟合 Newton 冷却系数 k，
输出清洗后的训练数据。

用法: python data_loader.py
输出: ../output/training_data.json, ../output/training_data.csv
"""

import numpy as np
import json, os

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'output')
os.makedirs(OUT_DIR, exist_ok=True)

RAW_DATA = [
    ['ACW14_无风',   25, 0,  [3.9, 2.0, 1.3]],
    ['ACW14_5kmh',   25, 5,  [4.1, 2.2, 1.4]],
    ['ACW14_10kmh',  25, 10, [4.9, 2.4, 1.5]],
    ['ACW14_15kmh',  25, 15, [5.3, 2.8, 1.7]],
    ['ACW14_白天9h',  28, 0,  [3.8, 2.0, 1.5]],
    ['ACW14_白天13h', 33, 0,  [3.0, 1.6, 1.1]],
    ['ACW14_白天17h', 30, 0,  [3.7, 1.8, 1.3]],
    ['ACW14_夜间21h', 27, 0,  [4.1, 2.1, 1.1]],
    ['ACW14_夜间1h',  25, 0,  [4.3, 2.2, 1.2]],
    ['ACW14_夜间5h',  24, 0,  [4.6, 2.4, 1.3]],
    ['ACB28_无风',   25, 0,  [4.0, 2.1, 1.4]],
    ['ACB28_5kmh',   25, 5,  [4.2, 2.1, 1.5]],
    ['ACB28_10kmh',  25, 10, [5.0, 2.4, 1.7]],
    ['ACB28_15kmh',  25, 15, [5.5, 2.7, 1.9]],
    ['ACB28_白天9h',  28, 0,  [3.7, 1.9, 1.3]],
    ['ACB28_白天13h', 33, 0,  [3.0, 1.5, 0.9]],
    ['ACB28_白天17h', 30, 0,  [3.7, 1.7, 1.1]],
    ['ACB28_夜间21h', 27, 0,  [4.2, 2.1, 1.2]],
    ['ACB28_夜间1h',  25, 0,  [4.3, 2.3, 1.3]],
    ['ACB28_夜间5h',  24, 0,  [4.5, 2.5, 1.5]],
]

T0 = 160.0

def build_curve(rates):
    curve = [(0.0, T0)]
    T = T0
    for j, r in enumerate(rates):
        T -= r * 10.0
        curve.append(((j+1)*10.0, round(T, 1)))
    return curve

def fit_newton_k(curve, T_ambient):
    st, stt = 0.0, 0.0
    for t, T in curve[1:]:
        ratio = (T - T_ambient) / (T0 - T_ambient)
        if ratio > 1e-9:
            st += t * np.log(ratio)
            stt += t * t
    return -st / stt if stt > 0 else 0.05

def export():
    data = []
    for label, air, wind, rates in RAW_DATA:
        curve = build_curve(rates)
        k = fit_newton_k(curve, air)
        data.append({'label': label, 'air_temp': air, 'wind_kmh': wind, 'k': round(k, 6), 'curve': curve})

    json_path = os.path.join(OUT_DIR, 'training_data.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f'[OK] {json_path} ({len(data)} samples)')

    csv_path = os.path.join(OUT_DIR, 'training_data.csv')
    with open(csv_path, 'w', encoding='utf-8-sig') as f:
        f.write('label,air_temp,wind_kmh,time_min,temperature\n')
        for d in data:
            for t, T in d['curve']:
                f.write(f"{d['label']},{d['air_temp']},{d['wind_kmh']},{t},{T}\n")
    print(f'[OK] {csv_path}')

    return data

if __name__ == '__main__':
    data = export()
    print(f'Done. {len(data)} samples.')
