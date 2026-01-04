import streamlit as st
import pandas as pd
import numpy as np
import pickle
import xgboost as xgb
from scipy.optimize import minimize

# Page Config
st.set_page_config(
    page_title="MF Portfolio AI",
    page_icon="📈",
    layout="wide"
)

# Custom CSS for aesthetics
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    h1 {
        color: #2c3e50;
        font-family: 'Helvetica Neue', sans-serif;
    }
    .stButton>button {
        background-color: #007bff;
        color: white;
        border-radius: 8px;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    df = pd.read_csv("processed_features.csv")
    return df

@st.cache_resource
def load_model():
    with open("xgb_model.pkl", "rb") as f:
        model = pickle.load(f)
    return model

def portfolio_optimization(expected_returns, cov_matrix, risk_tolerance=0.5):
    """
    Mean-Variance Optimization
    risk_tolerance: 0 (Min Risk) to 1 (Max Return)
    """
    num_assets = len(expected_returns)
    args = (expected_returns, cov_matrix, risk_tolerance)
    
    # Constraints: Sum of weights = 1
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    
    # Bounds: 0 <= weight <= 0.3 (Encourage Diversification, max 30% per fund)
    # If num_assets < 4, this might be impossible (0.3 * 3 = 0.9 < 1.0).
    # Dynamic bound
    max_weight = max(0.2, 1.2 / num_assets) # At least 1/N room
    max_weight = min(max_weight, 1.0)
    
    bounds = tuple((0.0, max_weight) for asset in range(num_assets))
    
    # Objective Function: Minimize Risk - (Risk_Tol * Return)
    def objective(weights, exp_rets, cov_mat, risk_tol):
        p_var = np.dot(weights.T, np.dot(cov_mat, weights))
        p_ret = np.dot(weights.T, exp_rets)
        # Higher risk_tol => More weight on Return => Minimize (Var - lambda*Ret)
        # Let's simple objective: Risk - lambda * Return
        # Lambda scaling: 0.1 to 10 based on slider
        lmbda = risk_tol * 10
        return p_var - lmbda * p_ret

    init_guess = num_assets * [1. / num_assets,]
    
    result = minimize(objective, init_guess, args=args, method='SLSQP', bounds=bounds, constraints=constraints)
    return result.x

def main():
    st.title("🚀 AI-Driven Mutual Fund Portfolio Allocator")
    st.markdown("### Optimize your wealth with Machine Learning")
    
    # Sidebar
    st.sidebar.header("Investment Parameters")
    investment_amount = st.sidebar.number_input("Investment Amount (₹)", min_value=5000, value=100000, step=1000)
    risk_profile = st.sidebar.select_slider("Risk Profile", options=["Conservative", "Moderate", "Aggressive"])
    
    risk_map = {"Conservative": 0.1, "Moderate": 0.5, "Aggressive": 0.9}
    risk_tol = risk_map[risk_profile]
    
    # Load Data & Model
    try:
        df = load_data()
        model = load_model()
    except FileNotFoundError:
        st.error("Model or Data not found. Please run ETL and Training first.")
        return

    # User Input: Select Category or Multi-Select
    st.sidebar.subheader("Filter Funds")
    categories = df["category"].dropna().unique()
    selected_cats = st.sidebar.multiselect("Asset Class", categories, default=categories)
    
    if not selected_cats:
        st.warning("Please select at least one category.")
        return
        
    # Latest Data for Prediction (Most recent date for each fund)
    # We need the input features for the model.
    # Group by scheme and take the last available row.
    latest_df = df.sort_values("date").groupby("scheme_code").tail(1)
    
    # Filter by category
    subset = latest_df[latest_df["category"].isin(selected_cats)]
    
    if subset.empty:
        st.write("No funds available for selected categories.")
        return

    # Predictions
    features = ["ret_1m", "vol_1m", "ret_3m", "vol_3m", "ret_6m", "vol_6m", "nifty_return", "avg_aum"]
    # Ensure cols exist
    X_pred = subset[features].fillna(0) # Basic fill
    
    subset = subset.copy()
    subset["predicted_return_3m"] = model.predict(X_pred)
    
    # Ranking
    top_funds = subset.sort_values("predicted_return_3m", ascending=False).head(10)
    
    st.subheader(f"Top 10 Recommended Funds ({risk_profile})")
    
    # Portfolio Allocator
    # We need Covariance Matrix for these top 10 funds
    # Get historical daily returns for these 10 funds
    
    # For accurate cov matrix, we need common date range history.
    # This might be heavy. SImple approach: Use volatility as diagonal approximation or 
    # fetch history from df for these codes.
    
    top_codes = top_funds["scheme_code"].values
    hist_data = df[df["scheme_code"].isin(top_codes)]
    
    # Pivot to get returns matrix
    pivoted = hist_data.pivot(index="date", columns="scheme_code", values="daily_return")
    cov_matrix = pivoted.cov().fillna(0).values
    
    # Mean Returns (Predicted)
    exp_returns = top_funds["predicted_return_3m"].values
    
    # Optimize
    if len(top_codes) > 1:
        weights = portfolio_optimization(exp_returns, cov_matrix, risk_tolerance=risk_tol)
    else:
        weights = np.array([1.0])
        
    top_funds["allocation_weight"] = weights
    top_funds["allocation_amount"] = top_funds["allocation_weight"] * investment_amount
    
    # Display Results
    # Format
    display_cols = ["scheme_name", "category", "predicted_return_3m", "allocation_weight", "allocation_amount"]
    
    fmt_df = top_funds[display_cols].copy()
    fmt_df["predicted_return_3m"] = fmt_df["predicted_return_3m"].apply(lambda x: f"{x*100:.2f}%")
    fmt_df["allocation_weight"] = fmt_df["allocation_weight"].apply(lambda x: f"{x*100:.1f}%")
    fmt_df["allocation_amount"] = fmt_df["allocation_amount"].apply(lambda x: f"₹{x:,.0f}")
    
    st.table(fmt_df)
    
    # Charts
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Portfolio Allocation")
        st.bar_chart(top_funds.set_index("scheme_name")["allocation_amount"])
        
    with c2:
        st.markdown("#### Predicted vs Volatility")
        st.scatter_chart(subset, x="vol_3m", y="predicted_return_3m", color="category")

if __name__ == "__main__":
    main()
