# QORVEX – SarayeTel

## Project Overview

QORVEX is a data science and artificial intelligence portfolio project developed to design, implement, and demonstrate 37 analytical and intelligent solutions across six business domains.

The project focuses on transforming structured business data into actionable insights through data analysis, machine learning, predictive modeling, and interactive dashboards.

**Important:** All datasets and business records currently used in this repository are synthetic demonstration data. They do not represent actual SarayeTel customers, transactions, branches, employees, or operational performance. All analytical results and model outputs should therefore be interpreted as demonstrations of technical capabilities, not as findings about SarayeTel's actual business.

## Solution Domains

The portfolio consists of 37 planned programs across six domains:

1. Retail Sales Intelligence (7 programs)
2. Demand & Inventory Planning (6 programs)
3. Customer Intelligence & Retention (7 programs)
4. Order & Fulfilment Intelligence (5 programs)
5. Customer Service Intelligence (6 programs)
6. Retail Financial Control & Risk (6 programs)

## Development Progress

### Domain 1: Retail Sales Intelligence

The first seven programs have been implemented:

| No. | Program | Status |
|---|---|---|
| 1 | Sales Performance Dashboard | Completed |
| 2 | Profitability Analysis | Completed |
| 3 | Product Performance Analysis | Completed |
| 4 | Branch and Sales Staff Performance Analysis | Completed |
| 5 | Sales Trend Analysis | Completed |
| 6 | Sales Forecasting | MVP Completed |
| 7 | Sales Anomaly Detection | MVP Completed |

The forecasting and anomaly detection solutions are initial MVP implementations. Further improvements and advanced analytical capabilities may be introduced in subsequent development phases.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Plotly
- Streamlit
- SQLite
- Joblib
- Git and GitHub

## Repository Structure

```text
QORVEX-SarayeTel/
│
├── datasets/
│   └── sales/
│       └── sarayetel.db
│
├── programs/
│   └── 01-retail-sales-intelligence/
│       ├── app.py
│       ├── sales_metrics.py
│       ├── sales_analysis.py
│       ├── sales_visualizations.py
│       ├── profitability_analysis.py
│       ├── profitability_app.py
│       ├── generate_product_costs.py
│       ├── product_performance.py
│       ├── product_performance_app.py
│       ├── branch_staff_performance.py
│       ├── branch_staff_dashboard.py
│       ├── generate_branch_staff_data.py
│       ├── sales_trend_analysis.py
│       ├── sales_trend_dashboard.py
│       ├── sales_forecasting.py
│       ├── sales_forecasting_eda.py
│       ├── sales_forecasting_features_v2.py
│       ├── sales_forecasting_model_final.py
│       ├── sales_forecasting_tuning_v2.py
│       ├── sales_forecasting_dashboard.py
│       ├── sales_anomaly_detection.py
│       └── sales_anomaly_dashboard.py
│
├── shared/
│   └── load_sales_data.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

Note: Model artifacts, generated outputs, archived experiments, and local development files are excluded from version control by default.

## Dataset

The current project uses a synthetic SQLite database:

`datasets/sales/sarayetel.db`

The database contains demonstration records for:

- Customers
- Products
- Orders
- Product costs
- Branches
- Sales staff
- Order assignments

The main sales data loader is located at:

`shared/load_sales_data.py`

It loads and combines order and product information into a Pandas DataFrame for use by the analytical programs.

### Dataset Characteristics

- Database engine: SQLite
- Sales records: 42,056
- Customers: 4,000
- Products: 85
- Date range: 2025-02-25 to 2026-02-24

All records are synthetic. Product costs and branch/staff assignments are also demonstration data.

The database is included in this private repository so that authorized team members can work with a consistent dataset.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/CSHub-Project/QORVEX-SarayeTel.git
cd QORVEX-SarayeTel
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify the Database

Ensure that the following file exists:

```text
datasets/sales/sarayetel.db
```

The shared data loader expects this exact relative location.

## Running the Dashboards

The following commands launch the Streamlit dashboards:

### 1. Sales Performance Dashboard

```bash
streamlit run programs/01-retail-sales-intelligence/app.py
```

### 2. Profitability Analysis

```bash
streamlit run programs/01-retail-sales-intelligence/profitability_app.py
```

### 3. Product Performance Analysis

```bash
streamlit run programs/01-retail-sales-intelligence/product_performance_app.py
```

### 4. Branch and Sales Staff Performance

```bash
streamlit run programs/01-retail-sales-intelligence/branch_staff_dashboard.py
```

### 5. Sales Trend Analysis

```bash
streamlit run programs/01-retail-sales-intelligence/sales_trend_dashboard.py
```

### 6. Sales Forecasting

```bash
streamlit run programs/01-retail-sales-intelligence/sales_forecasting_dashboard.py
```

### 7. Sales Anomaly Detection

```bash
streamlit run programs/01-retail-sales-intelligence/sales_anomaly_dashboard.py
```

Some machine-learning programs may require local model artifacts to be generated before their dashboards can run. Model artifacts are not included in the repository by default. Refer to the relevant program scripts and their prerequisites when setting up these applications.

## Collaboration and Development Workflow

The project is maintained collaboratively through a private GitHub repository.

Repository:

https://github.com/CSHub-Project/QORVEX-SarayeTel

Development workflow:

**Learn → Build → Test → Review → Improve**

The implementation strategy prioritizes working MVPs for all 37 programs before introducing more advanced features and refinements.

## Data and Result Interpretation

QORVEX is currently a technical demonstration and development project.

Its synthetic dataset enables reproducible experimentation, implementation testing, and demonstration of analytical methods. It must not be used to draw conclusions about actual SarayeTel business performance or make operational decisions.

As real and authorized business data becomes available, the analytical solutions can be adapted and validated against actual business requirements.