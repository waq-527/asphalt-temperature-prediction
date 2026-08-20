# Asphalt Paving Temperature Prediction

沥青摊铺温度预测与压实时间窗口估算 —— 一个"物理规律 + 数据驱动"的可解释机器学习项目。

> English: Predict asphalt cooling coefficient *k* from air temperature and wind speed (RidgeCV + Leave-One-Out CV, R² = 0.8909), then derive the full cooling curve and roller-compaction time window. Includes an interactive web demo.

## 在线演示

📊 交互式预测工具（GitHub Pages）：`https://<你的用户名>.github.io/asphalt-temperature-prediction/`

拖动"气温"和"风速"滑块，即可实时查看沥青冷却曲线、初压/复压/终压时间与有效压实窗口。

## 项目背景

沥青摊铺后必须在 80°C 以上完成碾压，否则压实质量不达标。施工现场往往缺乏红外测温设备，无法及时判断"还有多少分钟可以压"。本项目目标是只用气温和风速两个现场易获取的参数，预测混合料冷却系数 *k*，从而推算整条冷却曲线和压实时间窗口。

## 方法

1. **物理建模**：用 Newton 冷却定律 `T(t) = T_air + (T₀ − T_air)·e^(−k·t)` 从 Hashim et al. (2016) 的 20 组公开实验数据（两种混合料 ACW14 / ACB28）重建冷却曲线并拟合冷却系数 *k*。
2. **特征选择**：依据李波等（2011）灰色关联分析结论，选取关联度最高的现场易获取参数——气温与风速。
3. **模型训练**：scikit-learn `RidgeCV` + 留一法交叉验证（LOO-CV），自动网格搜索正则化强度 α。

## 结果

- 模型：`k = 0.0569 − 0.00108 × T_air + 0.00089 × Wind`
- 留一法交叉验证：**R² = 0.8909，RMSE = 0.00219**
- 系数物理可解释：气温越高冷却越慢（β₁ < 0），风速越大冷却越快（β₂ > 0），与传热学理论一致
- 参考工况（22°C、2 km/h）：总有效压实窗口约 25 分钟；低温（14°C）缩至约 18 分钟

![风速影响](output/fig1_wind_effect.png)
![气温影响](output/fig2_temp_effect.png)
![模型拟合](output/fig3_regression.png)

## 快速开始

```bash
git clone https://github.com/<你的用户名>/asphalt-temperature-prediction.git
cd asphalt-temperature-prediction
pip install -r requirements.txt

python code/data_loader.py     # 1. 从论文数据提取并拟合 k 值
python code/train_model.py     # 2. 训练 RidgeCV 模型并输出参数（自动同步到 index.html）
python code/visualization.py   # 3. 生成三张分析图表
```

## 项目结构

```
├── index.html            # 交互式预测工具（GitHub Pages 入口）
├── code/                 # 数据提取 / 模型训练 / 可视化 三模块
├── output/               # 模型参数、训练数据与图表
└── docs/report.md        # 完整研究报告
```

## 数据说明

- 训练数据来自 Hashim et al. (2016) 公开发表的实验室冷却实验（20 组工况），数据点已整理在 `output/training_data.csv`。
- 实习期间分析的上海路桥 SMA-13 红外热成像实测数据属于企业数据，未包含在本仓库中。

## 致谢

- Hashim et al. (2016) *Cooling rate of asphalt mixtures*（实验数据）
- 李波等（2011）《沥青混合料降温速率影响因素的灰关联分析》（特征选择依据）
- 上海路桥集团（SMA-13 实测数据）

## License

MIT
