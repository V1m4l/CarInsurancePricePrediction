# 🚗 Vehicle Repair-Cost Estimation with XGBoost, SHAP & Conformal Prediction Intervals

An end-to-end, insurance-style **repair-cost / claim-severity regression** project built on the [CarDD](https://github.com/CarDD-USTC/CarDD-USTC.github.io) car-damage dataset. It turns image annotations into claim-level features, predicts repair cost with **XGBoost**, explains each prediction with **SHAP**, quantifies uncertainty with **90% conformal prediction intervals**, and presents everything in a **Streamlit analytics dashboard**.

> ⚠️ **Important:** CarDD contains damage annotations, not real repair costs. The target variable in this project is **synthetic**, generated from an assumed cost lookup table (see [Synthetic cost target](#-synthetic-cost-target)). Model scores reflect how well XGBoost recovers that cost logic, **not** real-world pricing accuracy.

---

## 📌 Project Highlights

- **Feature engineering** from COCO annotations (damage counts per type, areas, occlusion, area ratio) merged with image metadata
- **XGBoost regressor** with hyperparameter tuning (`RandomizedSearchCV`)
- **SHAP explainability**: global importance, dependence plots, per-claim waterfall plots
- **Conformal prediction intervals** (split conformal, 90% target) for uncertainty-aware estimates
- **Interactive dashboard** (ipywidgets + Streamlit) with KPIs and damage-category filters

---

## 📂 Dataset

**CarDD** (Car Damage Detection): 4,000 high-resolution car images in COCO format.

| Split | Images | Annotations |
|---|---|---|
| Train | 2,816 | 6,211 |
| Validation | 810 | 1,744 |
| Test | 374 | 785 |

**Six damage classes:** dent, scratch, crack, glass shatter, lamp broken, tire flat.

**Metadata (Excel):** image size, file size, shooting angle, complete/partial view, car color.

The official train/validation/test splits are used as provided.

---

## 🔧 Pipeline

```
COCO JSON + Excel metadata
        │
        ▼
Image-level feature engineering
        │
        ▼
Synthetic repair-cost target
        │
        ▼
XGBoost (baseline → tuned)
        │
        ├──► SHAP explanations
        ├──► Conformal prediction intervals
        ▼
Dashboard (matplotlib / ipywidgets / Streamlit)
```

### 1. Feature engineering
One row per image, including:
- Count of each damage type (`dent_count`, `scratch_count`, …)
- `num_damage_instances`, `num_damage_categories`
- Total / max / mean damage area, max bounding-box area
- `damage_area_ratio` (damage area ÷ image area)
- `occluded_count`
- Image metadata: dimensions, file size, shooting angle, complete/partial, color (one-hot encoded; 39 features total)

### 🧮 Synthetic cost target
Since no real costs exist in CarDD, an illustrative cost is computed:

| Damage type | Assumed base cost (INR) |
|---|---|
| Scratch | 3,000 |
| Dent | 5,000 |
| Tire flat | 5,000 |
| Crack | 6,000 |
| Lamp broken | 8,000 |
| Glass shatter | 12,000 |

```
estimated_cost = Σ(count × base_cost) × area_multiplier (≤1.5) × complexity_multiplier (≤1.3)
```

### 2. Modeling
- Baseline `XGBRegressor` (500 trees, depth 5, lr 0.05)
- `RandomizedSearchCV` (20 candidates, 3-fold CV, MAE scoring) over depth, learning rate, subsampling, regularization, etc.

### 3. Explainability (SHAP)
- `TreeExplainer` on the tuned model
- Top drivers: `num_damage_instances`, `glass_shatter_count`, `scratch_count`, `num_damage_categories`
- Waterfall plot to explain an individual claim estimate

### 4. Uncertainty (conformal prediction)
- Split conformal prediction using absolute residuals on the validation set as calibration
- Prediction interval = point prediction ± calibrated quantile (≈ ₹448 at 90%)

---

## 📊 Results

| Dataset | MAE (₹) | RMSE (₹) | R² |
|---|---|---|---|
| Training (baseline) | 93.53 | 148.65 | 0.9999 |
| Validation (baseline) | 220.31 | 626.84 | 0.9979 |
| Test (baseline) | 248.70 | 790.97 | 0.9961 |
| Validation (tuned) | 205.78 | 609.82 | 0.9981 |

Tuning improved validation MAE by **~6.6%**.

**Prediction intervals (test set):** 91.44% empirical coverage vs. 90% target; average interval width ≈ ₹896.

> The near-perfect R² is expected: the target is a deterministic function of the input features (see the limitations below).

---

## 🖥️ Dashboard

The dashboard (built on the test set) includes:
- KPI cards: total vehicles, average / total predicted repair cost, MAE
- Damage category distribution
- Predicted cost distribution
- Actual vs. predicted scatter plot
- Top SHAP features
- Damage-category filter

Run it locally:

```bash
streamlit run app.py
```

*(Add a screenshot here, e.g. `![Dashboard](vehicle_insurance_dashboard.png)`)*

---

## 🚀 Getting Started

### Requirements
```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost shap \
            openpyxl ipywidgets plotly streamlit
```

### Steps
1. Download CarDD and update `DATASET_PATH` in the notebook to point to the `CarDD_COCO/annotations/` folder.
2. Run `cc-data-set.ipynb` top to bottom. It generates `cardd_features.csv` and `dashboard_data.csv`.
3. Launch the dashboard with `streamlit run app.py`.

> The notebook was developed on Kaggle (paths start with `/kaggle/input/`). Adjust paths when running elsewhere.

---

## ⚠️ Limitations & Future Work

- **Synthetic target.** Costs come from an assumed formula, so metrics validate the pipeline, not real pricing. Next step: add noise/vehicle-segment effects or use real claims data.
- **No image model.** Features come from ground-truth annotations. A production system would need a detection/segmentation model (e.g. YOLO, Mask R-CNN) to extract them from new photos.
- **Fixed-width intervals.** Split conformal with absolute residuals gives the same width for every claim. Normalized conformal or quantile regression would give adaptive intervals.
- **Class imbalance.** Scratches and dents dominate; tire-flat is rare.
- **Possible extensions:** vehicle make/age features, severity tiers (low/medium/high), fraud/risk scoring, deployment via Streamlit Cloud.

---

## 🛠️ Tech Stack

Python · pandas · NumPy · XGBoost · scikit-learn · SHAP · Matplotlib · Seaborn · ipywidgets · Streamlit · Plotly

---

## 🙏 Acknowledgements

- **CarDD** dataset authors for the annotated car-damage images.

## 📄 License

Add your preferred license here (e.g. MIT). Note that the CarDD dataset has its own terms of use.
