# QORVEX – SarayeTel

**Retail Data Science & AI Portfolio**

A private portfolio project developed by the QORVEX team to design, implement, and demonstrate 37 data science and AI programs for retail business intelligence.

The project is organized into six solution domains.

## Solution Domains

1. Retail Sales Intelligence
2. Demand & Inventory Planning
3. Customer Intelligence & Retention
4. Order & Fulfilment Intelligence
5. Customer Service Intelligence
6. Retail Financial Control & Risk

## Completed Programs

### Domain 1: Retail Sales Intelligence

The first seven programs have been implemented:

| No. | Program | Main Technologies |
|---|---|---|
| 01 | Sales Performance Dashboard | Pandas, Streamlit, Plotly |
| 02 | Profitability Analysis | Pandas, NumPy, Streamlit |
| 03 | Product Performance Analysis | Pandas, Streamlit, Plotly |
| 04 | Branch and Sales Staff Performance Analysis | Pandas, Streamlit, Plotly |
| 05 | Sales Trend Analysis | Pandas, Matplotlib, Plotly |
| 06 | Sales Forecasting | Scikit-learn, Random Forest, Streamlit |
| 07 | Sales Anomaly Detection | Scikit-learn, Isolation Forest, Streamlit |

Additional programs will be developed progressively across the remaining solution domains.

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
- Git and GitHub

## Project Structure

```text
QORVEX-SarayeTel/
│
├── datasets/
│   └── sales/
│       └── sarayetel.db
│
├── programs/
│   └── 01-retail-sales-intelligence/
│       ├── experiments/
│       ├── models/
│       ├── outputs/
│       ├── app.py
│       ├── profitability_app.py
│       ├── product_performance_app.py
│       ├── branch_staff_dashboard.py
│       ├── sales_trend_dashboard.py
│       ├── sales_forecasting_dashboard.py
│       └── sales_anomaly_dashboard.py
│
├── shared/
│   └── load_sales_data.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation

Clone the repository:

```bash
git clone https://github.com/CSHub-Project/QORVEX-SarayeTel.git
cd QORVEX-SarayeTel
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset Requirements

The current development environment uses a SQLite database located at:

```text
datasets/sales/sarayetel.db
```

The database is not committed to this repository.

To run the programs, the required database must be obtained separately and placed at the expected location.

**Important:** The current SarayeTel dataset is synthetic/demo data, not actual operational SarayeTel records. Revenue and other business metrics are demonstrative estimates.

The shared data-loading module is:

```text
shared/load_sales_data.py
```

## Running the Dashboards

Run the desired Streamlit application from the project root.

Examples:

**Sales Performance Dashboard**

```bash
streamlit run programs/01-retail-sales-intelligence/app.py
```

**Profitability Analysis**

```bash
streamlit run programs/01-retail-sales-intelligence/profitability_app.py
```

**Product Performance Analysis**

```bash
streamlit run programs/01-retail-sales-intelligence/product_performance_app.py
```

**Branch and Sales Staff Performance**

```bash
streamlit run programs/01-retail-sales-intelligence/branch_staff_dashboard.py
```

**Sales Trend Analysis**

```bash
streamlit run programs/01-retail-sales-intelligence/sales_trend_dashboard.py
```

**Sales Forecasting**

```bash
streamlit run programs/01-retail-sales-intelligence/sales_forecasting_dashboard.py
```

**Sales Anomaly Detection**

```bash
streamlit run programs/01-retail-sales-intelligence/sales_anomaly_dashboard.py
```

## Development Workflow

Learn → Build → Run → Review → Improve

## Collaboration

This repository is maintained by the QORVEX team.

Development is organized around modular programs, reusable components, and collaborative Git workflows.