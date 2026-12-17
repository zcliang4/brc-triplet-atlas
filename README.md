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

### Aqueous E′ · Aq-1

E′ describes the one-electron couple D•⁺ / D for neutral donors in water, in V vs SHE. The source records preserve the original NHE/SHE notation. This input does not specify pH or determine the dominant protonation state. Solvent, pH, and species should be matched independently before using a potential difference.

| Status | Interpretation |
| --- | --- |
| Literature | The input structure matches an aqueous reference. See the DOI and method in the details and downloads. |
| Model | The aqueous regression is used only for a supported neutral aromatic molecule with a known scaffold and maximum radius-2 Morgan Tanimoto similarity ≥0.45. |
| Extrapolation | The model passed the structural check but the estimate falls outside 0.59–1.62 V. The plot omits its vertical reference line. |
| Outside domain | The main E′ field is blank. A separate general screening field uses the original Atlas predictor. Its solvent is unverified. |
| Unavailable | A calculation failed or timed out. No estimated value is substituted. |

CSV preserves the original first ten headers. Excel preserves the first fourteen. The E′ column now contains aqueous values only. New columns identify the source, DOI, notes, similarity, a separate general estimate where relevant and the model version. A blank cell indicates missing information. Do not replace blanks with zero or merge the two potential columns.

**Model basis.** Two ridge regressions share the electronic descriptor slopes across water and acetonitrile and use separate solvent intercepts. The calibration used 25 aqueous reference values and 81 acetonitrile records for 91 unique structures. Only the water model is used here. The molecular descriptors use six ETKDGv3 conformers, MMFF94s optimization, vertical GFN2-xTB, GFN1-xTB and IPEA1-xTB energies, and a GFN2 ALPB water correction. The two regressions receive equal weight.

**Scope.** The aqueous records span just two Bemis–Murcko skeletons, benzene and indole. The mean absolute regression error was 0.090 V in retrospective scaffold holdouts of the 25 records. Both solvents excluded the held-out skeleton. This calculation bypassed lookups and applicability checks to score every case. It is a model diagnostic, not a prospective accuracy claim. The aqueous sources are [Jonsson et al. 1994](https://doi.org/10.1021/ja00083a030), [Jonsson et al. 1993](https://doi.org/10.1021/j100145a027), [Shen et al. 1987](https://doi.org/10.1021/j100300a039), [Merényi et al. 1988](https://doi.org/10.1021/j100312a029) and [Huie and Neta 1986](https://doi.org/10.1021/j100278a046).

水相 E′ 仅用于中性供体及其自由基阳离子对。未作 pH 校正。命中文献时给出原始出处，其余结果区分模型估计和外推。水相适用范围外的初筛值单独列出，介质未经核实，请勿与水相电位混用。水相训练集仅覆盖苯和吲哚两类骨架，不能据此推断复杂基质中的准确度。

## 团队 | Team

- 梁展聪（多伦多大学，通讯作者）
- 周丽缘（中国科学院城市环境研究所）
- 常宇清、陈泽强（KAUST）

## 许可证

Apache 2.0
