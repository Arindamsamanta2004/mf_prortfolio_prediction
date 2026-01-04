# ML-Driven Mutual Fund Portfolio Allocator

## Overview
This project uses Machine Learning (XGBoost) to predict Mutual Fund returns and optimizes portfolio allocation using Mean-Variance Optimization.

## Features
- **Data**: Fetches historical NAVs from MFapi.in & Market data from Yahoo Finance.
- **ML Model**: Predicts 3-month cumulative returns.
- **Optimization**: Allocates capital across diverse funds (Equity, Debt, Hybrid) with risk diversification constraints.
- **UI**: Interactive Streamlit Dashboard.

## Setup & Run Locally
1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Run ETL (First time only)**:
   ```bash
   python etl.py
   ```
3. **Train Model**:
   ```bash
   python train_model.py
   ```
4. **Launch App**:
   ```bash
   streamlit run app.py
   ```

## Docker Usage
Build and run the container:
```bash
docker build -t mf-app .
docker run -p 8501:8501 mf-app
```
Then visit `http://localhost:8501`.

## Deployment
See [AWS_DEPLOYMENT.md](AWS_DEPLOYMENT.md) for hosting on EC2.
