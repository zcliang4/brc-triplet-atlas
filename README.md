---
title: BrC-Triplet-Atlas
emoji: 🟤
colorFrom: purple
colorTo: indigo
sdk: streamlit
sdk_version: 1.52.2
app_file: app.py
pinned: false
license: apache-2.0
library_name: streamlit
---

# BrC-Triplet-Atlas
# 棕碳光敏性质预测平台

棕碳（Brown Carbon, BrC）分子光化学性质的机器学习预测工具。

## 功能 | Features

- **E₀ (V vs SHE)** — 基态单电子还原电位
- **ET (kJ mol⁻¹)** — 三线态能量  
- **Φ_ISC** — 系间窜越量子产率（低/中/高）
- **E′ (V vs SHE)** — 水相单电子氧化电位
- **Absorb 等级** — 吸光度预测（低/中/高）

## 部署 | Deployment

### Render.com（推荐）

1. Fork 此仓库
2. 在 [render.com](https://render.com) 创建 Web Service
3. 选择 Docker 部署
4. 选择 Free 实例

## 本地运行 | Local Run

Python 3.12 · Linux x86-64 · OpenMP

```bash
python -m pip install -r requirements.txt
python -m unittest -q test_atlas_water
python smoke_site.py
streamlit run app.py --server.port 8501
```

## 模型说明

- `PS_ML/` — E₀, ET, Φ_ISC 预测模型
- `final_3class_G2_model/` — Absorb 等级分类器
- `atlas_water.py`, `atlas_water.json` — 水相 E′ 模型与带出处的参考值
- `oxi_model-added.model` — 仅用于水相范围外的单独初筛列

### Aqueous E′ · Aq-2

The aqueous endpoint is the potential of the one-electron couple D•⁺/D for a neutral donor in water, in V vs SHE. The reference records preserve the original NHE/SHE notation. Check species, pH, electrode and medium before computing a driving force. No speciation or pH correction is applied.

| Status | Interpretation |
| --- | --- |
| Literature | An exact structure matches an experimental reference. Thioanisole uses the mean of two documented equilibria. |
| Derived | A source estimated the neutral radical-cation potential by a thermodynamic cycle. Uncertain radical-cation acidity and reference potentials affect these values. |
| Compiled | The first one-electron TMPD potential is from a secondary aqueous compilation. |
| Model | The neutral aromatic donor has a benzene or indole Bemis–Murcko skeleton and radius-2 Morgan Tanimoto similarity ≥0.45 to a water training molecule. |
| Extrapolation | The estimate passes the structural check and is outside 0.258–1.62 V. The chart omits the vertical reference line. |
| Outside domain | Aqueous E′ remains blank. The separate general screen has an unverified medium. |
| Unavailable | A calculation failed or timed out. No value is substituted. |

**Calibration.** The catalog has 51 aqueous structures, including 10 cycle estimates. The deployed weights were frozen before scoring 11 of the catalog entries. Only 40 water and 80 acetonitrile records (104 distinct structures) contributed to the regression. The two additional aqueous skeletons, guanosine and diphenyl sulfide, have only one example each. Only exact matches are reported on those skeletons. Catalog-only entries do not affect the structural screening threshold.

A robust ridge regression estimates separate solvent intercepts and permits a regularized water-specific slope correction. Relative weights for acetonitrile, cycle-derived water values and TMPD are 0.1, 0.5 and 0.25. The electronic prior is half the sum of the mean vertical ionization energy and the medium-specific solvation shift. Six ETKDGv3 conformers are optimized with MMFF94s. Descriptors include GFN2-xTB, GFN1-xTB and IPEA1-xTB energy differences, the GFN2 ALPB solvent shift and nine structural properties. The inference code evaluates the resulting linear coefficients directly. Only the water fit is served.

**Validation against Aq-1.** Fifty configurations were compared on 40 development molecules. Withholding a graph, a source group or a scaffold removes matching graphs from both solvents. Phenol cycles were grouped because they share upstream evidence. All errors below bypass catalog matching. These retrospective comparisons are small and exploratory.

| Evaluation | n | Aq-1 MAE (V) | Aq-2 MAE (V) |
| --- | ---: | ---: | ---: |
| Development, graph held out | 40 | 0.087 | 0.068 |
| Development, source held out | 40 | 0.088 | 0.078 |
| Development, scaffold held out | 40 | 0.111 | 0.116 |
| New structures, all raw estimates | 10 | 0.062 | 0.030 |
| New structures passing both structural screens | 7 | 0.066 | 0.031 |

The last two rows concern nine new [substituted anilines](https://doi.org/10.1039/P29950000061) and a cycle estimate for [4-hydroxyacetophenone](https://infoscience.epfl.ch/record/290652/files/EPFL_TH8890.pdf#page=104), with the latter contributing substantially to the gain. The full 1995 paper was withheld. One additional molecule had been used in the earlier MeCN fit and was excluded from the new-structure comparison. Assignments in Table 3 were cross-checked against the order of Tables 1–2 and Fig. 1. Omitting the two less certain methyl assignments gives 0.068 and 0.029 V on eight structures. The scaffold result limits extrapolation. These figures do not establish the error for BBOA mixtures, strong acids, rate constants or other Atlas outputs.

The JSON reference entries carry method, location, source and membership in the fit. In particular, see [Guerard et al.](https://doi.org/10.1021/ct4004433), [Platt](https://doi.org/10.3929/ethz-b-000724914) and [the veratryl alcohol study](https://doi.org/10.1021/jp9812482). The downloadable tables preserve the previous columns. Similarity refers to the nearest aqueous training molecule. Treat a blank as missing.

水相 E′ 对应中性供体及其自由基阳离子。51 条参考值中，40 条用于拟合，11 条只供精确匹配。网页和下载表单独标出热力学推导值、汇编值与模型估计。整类骨架留出的误差略有增加，未知分子的估计仍限于苯和吲哚骨架。对强酸、其他质子化状态和复杂颗粒相需另行验证。

## 团队 | Team

- 梁展聪（多伦多大学，通讯作者）
- 周丽缘（中国科学院城市环境研究所）
- 常宇清、陈泽强（KAUST）

## 许可证

Apache 2.0
