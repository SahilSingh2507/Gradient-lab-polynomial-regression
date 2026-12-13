# GRADIENT LAB

**An Interactive Machine Learning Optimization Studio**

GRADIENT LAB is a scientific computing and educational ML studio built from first principles using Python, NumPy, Plotly, and Streamlit. All core mathematical operations—forward predictions, cost functions, analytical partial derivatives, iterative gradient descent variants, polynomial feature expansion, standardization, evaluation metrics, and closed-form Ordinary Least Squares—are implemented directly in vectorized NumPy without relying on external ML training APIs or LLMs.

---

## Problem Statement

Machine learning libraries often abstract away the mechanics of optimization behind a single `.fit()` call. While convenient for production modeling, this abstraction hides:

- How cost landscapes $J(w, b)$ behave across parameter space
- Why partial derivatives determine step direction and magnitude
- How learning rate $\alpha$ governs slow convergence, optimal descent, oscillation, and numerical divergence
- How Stochastic, Mini-Batch, and Batch Gradient Descent compare to closed-form Ordinary Least Squares (OLS)
- How polynomial degree expansion and data-leakage-free feature scaling affect underfitting and overfitting

GRADIENT LAB makes every step of numerical optimization transparent, inspectable, and mathematically verifiable.

---

## Key Features

- **Overview Dashboard (`overview.py`)**: Real-time session status, active model/optimizer telemetry, latest computed evaluation metrics, and recent experiment history with zero placeholder or hardcoded metrics.
- **Data Explorer (`data_explorer.py`)**:
  - Synthetic dataset generators for **linear**, **polynomial**, and **noisy/outlier** relationships.
  - CSV upload with automatic structural diagnostics, missing-value analysis (`drop`, `mean`, `median`, `error`), non-numeric and constant-feature validation, descriptive statistics, and deterministic train/test splitting.
- **Gradient Descent Studio (`gd_studio.py`)**:
  - Configure learning rate $\alpha$, iteration budget, initial weight $w_0$, initial bias $b_0$, cost function (`MSE`, `MAE`, `Huber`), and feature standardization.
  - **Step-by-step execution** (`+1`, `+10` iterations) and **complete-run** mode.
  - Live telemetry for $w, b, \partial J/\partial w, \partial J/\partial b, \|\nabla J\|_2$, cost $J$, convergence status, and analytical OLS reference $(w^*, b^*, J^*)$.
  - Interactive Plotly visualizations: regression fit, cost vs. iteration, **2D cost contour + trajectory**, **3D cost surface + descent path**, parameter/gradient evolution, and full parameter update history table.
- **Regression & Polynomial Playground (`regression_lab.py`)**:
  - Configurable polynomial regression for degrees **1 to 10** using training-only feature scaling to prevent data leakage.
  - Train via **Batch Gradient Descent** (with an iteration playback slider inspecting actual recorded GD snapshots) or solve analytically via **OLS**.
  - Multi-degree comparison plotting fitted curves and **Train vs. Test RMSE** across degrees to demonstrate **underfitting** and **overfitting**.
- **Optimizer Comparison (`optimizer_cmp.py`)**:
  - Side-by-side benchmark of **Batch GD**, **Stochastic GD**, **Mini-Batch GD**, and **Analytical OLS** (`np.linalg.lstsq`) on identical dataset splits and preprocessing pipelines.
- **Experiment Management (`experiments.py`)**:
  - Save, compare side-by-side, reset, and export experiment configurations and metrics as CSV.
- **Theory Lab (`theory_lab.py`)**:
  - Rigorous mathematical explanations of cost functions, derivatives, gradients, learning rate regimes, convergence, and GD vs. OLS, paired with a live NumPy learning-rate regime experiment.

---

## Mathematical Foundations

### 1. Linear & Polynomial Hypothesis
For a feature matrix $\mathbf{X} \in \mathbb{R}^{m \times n}$, weights $\mathbf{w} \in \mathbb{R}^{n}$, and bias $b \in \mathbb{R}$:

$$\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$$

For degree-$d$ polynomial regression on scalar $x$, features are expanded via $\phi(x) = [x, x^2, \dots, x^d]^T$ and standardized using **training-split** statistics $(\mu_j, \sigma_j)$ only:

$$\tilde{\phi}_j(x) = \frac{\phi_j(x) - \mu_j}{\sigma_j}$$

### 2. Cost Function & Analytical Partial Derivatives
For Mean Squared Error (using the $1/2m$ optimization convention):

$$J(w, b) = \frac{1}{2m} \sum_{i=1}^{m} (w x_i + b - y_i)^2$$

Exact partial derivatives:

$$\frac{\partial J}{\partial w} = \frac{1}{m} \sum_{i=1}^{m} (w x_i + b - y_i) x_i, \qquad \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} (w x_i + b - y_i)$$

GRADIENT LAB also supports **MAE** ($J = \frac{1}{m}\sum|\hat{y}_i - y_i|$) and smooth **Huber Loss** ($\delta = 1.0$) with exact vectorized gradients.

### 3. Gradient Descent Update Rule
At each update step with learning rate $\alpha > 0$:

$$w \leftarrow w - \alpha \frac{\partial J}{\partial w}, \qquad b \leftarrow b - \alpha \frac{\partial J}{\partial b}$$

- **Batch GD**: evaluates gradients over all $m$ training samples per iteration.
- **Stochastic GD**: shuffles samples each epoch and updates once per individual sample ($B = 1$).
- **Mini-Batch GD**: shuffles samples each epoch and updates per mini-batch of size $B$.

### 4. Ordinary Least Squares (OLS)
OLS does not iterate; it computes the closed-form minimizer of $\|\mathbf{X}_{\text{aug}}\theta - \mathbf{y}\|_2^2$ where $\mathbf{X}_{\text{aug}} = [\mathbf{X} \mid \mathbf{1}]$ via SVD decomposition (`np.linalg.lstsq`), providing numerical stability even for rank-deficient or ill-conditioned polynomial matrices.

---

## Architecture

```text
gradient_lab/
├── app.py                              # Streamlit entry point & sidebar routing
├── pyproject.toml                      # Dependencies, pytest, and ruff configuration
├── .streamlit/config.toml              # Dark-first scientific UI theme
├── gradient_lab/
│   ├── config.py                       # Palette tokens, numeric defaults, bounds
│   ├── exceptions.py                   # Domain-specific validation & divergence errors
│   ├── data/
│   │   ├── generators.py               # Linear, polynomial, and noisy synthetic datasets
│   │   ├── loader.py                   # CSV parsing, missing-value & constant checks
│   │   └── preprocessing.py            # Train/test split, StandardScaler, PolynomialFeatures
│   ├── math_engine/
│   │   ├── losses.py                   # Vectorized predictions, MSE/MAE/Huber & 2D cost grid
│   │   └── metrics.py                  # MSE, Half-MSE, RMSE, MAE, R²
│   ├── models/
│   │   ├── base.py                     # BaseRegressionModel & ModelParameters
│   │   ├── linear.py                   # LinearRegressionModel
│   │   └── polynomial.py               # PolynomialRegressionModel (leakage-free pipeline)
│   ├── optimizers/
│   │   ├── base.py                     # OptimizationStep & OptimizationResult
│   │   ├── gradient_descent.py         # Batch GD, SGD, Mini-Batch GD (step + full run)
│   │   └── ols.py                      # Analytical OLS via np.linalg.lstsq
│   ├── experiments/
│   │   ├── manager.py                  # ExperimentStore, records, CSV export
│   │   └── runner.py                   # Consistent multi-optimizer experiment runner
│   ├── visualization/
│   │   ├── theme.py                    # Dark scientific Plotly template
│   │   ├── plots.py                    # Fit, cost, parameter history, actual vs. predicted
│   │   ├── cost_surface.py             # 2D cost contour & 3D surface with GD path
│   │   └── comparison.py               # Optimizer & polynomial degree comparison plots
│   └── ui/
│       ├── styles.py                   # SaaS CSS & compact KPI cards
│       ├── state.py                    # Session state lifecycle
│       └── pages/                      # Modular Streamlit views (Modules A–F + Experiments)
└── tests/                              # Unit, reference (scikit-learn), and AppTest suites
```

---

## Technology Stack

- **Python 3.11+**
- **NumPy** (vectorized mathematical engine, optimization, SVD least squares)
- **Pandas** (CSV inspection, descriptive statistics, experiment export)
- **Plotly** (interactive 2D/3D plots, contours, and diagnostic charts)
- **Streamlit** (multi-page interactive scientific studio)
- **Scikit-learn** (used strictly in `tests/test_sklearn_reference.py` for independent verification)
- **Pytest** & **Ruff** (automated testing and static linting)

---

## Installation & Execution

```bash
# 1. Navigate to the project directory
cd gradient_lab

# 2. (Optional) Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install runtime and development dependencies
pip install -e ".[dev]"

# 4. Launch the Streamlit application
streamlit run app.py
```

The application opens by default at `http://localhost:8501`.

---

## Example Experiments

1. **Observing Learning Rate Divergence**:
   - Open **Gradient Descent Studio** on the default linear dataset (`Standardize x = True`).
   - Run with `α = 0.08`, `w₀ = -2`, `b₀ = -2`: observe smooth monotonic descent along the elliptical cost contour to the analytical OLS star.
   - Reset and test `α = 2.2`: observe oscillatory overshoot and automatic divergence protection catching numerical blow-up.
2. **Underfitting vs. Overfitting in Polynomial Regression**:
   - Open **Data Explorer**, generate a **polynomial** dataset (`degree=3`, `noise_std=1.2`, `n_samples=100`).
   - Open **Regression & Poly Lab → Multi-Degree Comparison** and compare degrees `[1, 2, 3, 6, 9]`.
   - Observe Degree 1 underfitting (high Train & Test RMSE), Degree 3 achieving minimal Test RMSE, and Degree 9 exhibiting low Train RMSE but rising Test RMSE.
3. **GD vs. OLS Benchmarking**:
   - Open **Optimizer Comparison** and click **Run All 4 Optimizers** to compare convergence trajectories, parameter updates, runtime, and Test RMSE across Batch GD, SGD, Mini-Batch GD, and OLS.

---

## Screenshots

> Add captured UI screenshots under `docs/screenshots/` when publishing your portfolio repository:
> - `docs/screenshots/gd_studio_3d_surface.png` — Gradient Descent Studio with 3D cost surface & trajectory
> - `docs/screenshots/polynomial_playground.png` — Degree 1–10 Polynomial Regression Playground & bias-variance curve
> - `docs/screenshots/optimizer_comparison.png` — Multi-optimizer convergence overlay & benchmark table

---

## Testing & Linting

Run the full automated test suite (including finite-difference gradient checks, scikit-learn reference cross-checks, and Streamlit `AppTest` UI smoke tests) and Ruff linter:

```bash
pytest
ruff check .
```

---

## Future Improvements

- Add L1 (Lasso) and L2 (Ridge) regularization penalties with interactive regularization strength ($\lambda$) sweeps.
- Support Momentum, RMSprop, and Adam optimizers in the Gradient Descent Studio and Optimizer Comparison modules.
- Persist saved experiment histories to local SQLite or JSON files across browser sessions.
