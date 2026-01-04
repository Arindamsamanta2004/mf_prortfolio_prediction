import pandas as pd
import numpy as np
import yfinance as yf
import requests
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import os

# Suppress warnings
warnings.filterwarnings("ignore")

def fetch_nav_history(scheme_code):
    """
    Fetch historical NAV data for a given scheme code from MFapi.in.
    """
    url = f"https://api.mfapi.in/mf/{scheme_code}"
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            data = response.json()
            if "data" in data and len(data["data"]) > 0:
                df = pd.DataFrame(data["data"])
                df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")
                df["nav"] = pd.to_numeric(df["nav"], errors="coerce")
                df["scheme_code"] = scheme_code
                df = df.sort_values("date")
                return df
    except Exception as e:
        return None
    return None

def run_etl():
    print("Starting ETL Process with MFapi.in...")

    # 1. Load Initial List from NAVAll.txt to get Scheme Codes
    print("Loading valid scheme list...")
    NAV_COLUMNS = [
        "scheme_code", "isin_div", "isin_growth", "scheme_name", "nav", "date"
    ]
    
    try:
        nav_meta = pd.read_csv("NAVAll.txt", sep=";", names=NAV_COLUMNS, skiprows=1)
        nav_meta = nav_meta.dropna(subset=["scheme_code", "scheme_name"])
        
        # Filter Usable Schemes (Direct & Growth)
        nav_meta = nav_meta[
            nav_meta["scheme_name"].str.contains("Direct", case=False, na=False) &
            nav_meta["scheme_name"].str.contains("Growth", case=False, na=False)
        ]
        
        nav_meta["scheme_code"] = pd.to_numeric(nav_meta["scheme_code"], errors='coerce')
        nav_meta = nav_meta.dropna(subset=["scheme_code"])
        nav_meta["scheme_code"] = nav_meta["scheme_code"].astype(int)
        
        # Smart Sampling for Diversity (Equity, Debt, Hybrid)
        scheme_names = nav_meta[["scheme_code", "scheme_name"]].drop_duplicates()
        
        def simple_cat(name):
            n = name.lower()
            if "index" in n or "nifty" in n or "equity" in n or "midcap" in n or "smallcap" in n or "large" in n:
                return "Equity"
            if "debt" in n or "bond" in n or "liquid" in n or "gilt" in n:
                return "Debt"
            return "Hybrid"
            
        scheme_names["cat"] = scheme_names["scheme_name"].apply(simple_cat)
        
        # Sample 15 Equity, 15 Debt, 10 Hybrid (Total 40)
        equity_codes = scheme_names[scheme_names["cat"]=="Equity"]["scheme_code"].head(15).values
        debt_codes = scheme_names[scheme_names["cat"]=="Debt"]["scheme_code"].head(15).values
        hybrid_codes = scheme_names[scheme_names["cat"]=="Hybrid"]["scheme_code"].head(10).values
        
        target_schemes = np.concatenate([equity_codes, debt_codes, hybrid_codes])
        print(f"Selecting {len(target_schemes)} diverse schemes (Equity/Debt/Hybrid).")

    except Exception as e:
        print(f"Error reading scheme list: {e}")
        return None

    # 2. Fetch Historical Data
    print("Fetching historical data from MFapi.in...")
    historical_dfs = []
    
    with ThreadPoolExecutor(max_workers=10) as executor:
        future_to_code = {executor.submit(fetch_nav_history, code): code for code in target_schemes}
        for future in as_completed(future_to_code):
            res = future.result()
            if res is not None:
                historical_dfs.append(res)
    
    if not historical_dfs:
        print("No historical data fetched!")
        return None

    full_nav_df = pd.concat(historical_dfs)
    print(f"Fetched {len(full_nav_df)} NAV records.")
    
    # 3. Compute Features (Cumulative Returns via Log Returns)
    print("Computing rolling features...")
    
    # Map scheme names back
    code_name_map = nav_meta.set_index("scheme_code")["scheme_name"].to_dict()
    
    full_nav_df["daily_return"] = full_nav_df.groupby("scheme_code")["nav"].pct_change()
    full_nav_df["log_ret"] = np.log1p(full_nav_df["daily_return"])
    full_nav_df = full_nav_df.reset_index(drop=True)

    def rolling_features(df, window):
        try:
            indexer = df.groupby("scheme_code").rolling(window)
            
            # Cumulative Return: sum(log_ret) -> exp(sum) - 1
            r_sum = indexer["log_ret"].sum().reset_index()
            r_sum["mean"] = np.expm1(r_sum["log_ret"])
            
            # Volatility
            r_std = indexer["daily_return"].std().reset_index()
            r_std = r_std.rename(columns={"daily_return": "std"})
            
            # Merge logic based on index alignment
            # The structure of reset_index from groupby().rolling() usually gives: scheme_code, level_1, values
            # where level_1 matches original df index
            
            cols = r_sum.columns.tolist()
            # Find the 'level_1' equivalent index column
            idx_cols = [c for c in cols if c not in ['scheme_code', 'log_ret', 'mean']]
            if not idx_cols: return None
            idx_c = idx_cols[0]
            
            # Align std column
            r_sum["std"] = r_std["std"]
            
            # Map Date
            indices = r_sum[idx_c].values
            dates = df.loc[indices, 'date'].values
            r_sum['date'] = dates
            
            return r_sum[['scheme_code', 'date', 'mean', 'std']]
        except Exception as e:
            print(f"Rolling Error {window}d: {e}")
            return None

    feat_1m = rolling_features(full_nav_df, 21)
    feat_3m = rolling_features(full_nav_df, 63)
    feat_6m = rolling_features(full_nav_df, 126)

    if feat_1m is None or feat_3m is None or feat_6m is None:
        print("Feature calculation failed.")
        return None

    feat_1m.columns = ["scheme_code", "date", "ret_1m", "vol_1m"]
    feat_3m.columns = ["scheme_code", "date", "ret_3m", "vol_3m"]
    feat_6m.columns = ["scheme_code", "date", "ret_6m", "vol_6m"]

    features_df = feat_1m.merge(feat_3m, on=["scheme_code", "date"])
    features_df = features_df.merge(feat_6m, on=["scheme_code", "date"])

    # 4. NIFTY 50
    print("Fetching NIFTY 50...")
    try:
        nifty = yf.download("^NSEI", start="2015-01-01", progress=False)
        if isinstance(nifty.columns, pd.MultiIndex):
             nifty = nifty.xs('Adj Close', level=0, axis=1) if 'Adj Close' in nifty.columns.get_level_values(0) else nifty.iloc[:, 0].to_frame()
             nifty.columns = ["Adj Close"]
        else:
             if "Adj Close" not in nifty.columns and "Close" in nifty.columns:
                 nifty["Adj Close"] = nifty["Close"]
        
        nifty["nifty_return"] = nifty["Adj Close"].pct_change()
        nifty = nifty.reset_index()
        if 'Date' in nifty.columns: nifty = nifty.rename(columns={'Date': 'date'})
        
        nifty["date"] = pd.to_datetime(nifty["date"]).dt.tz_localize(None)
        features_df["date"] = pd.to_datetime(features_df["date"])
        
        features_df = features_df.merge(nifty[["date", "nifty_return"]], on="date", how="left")
    except Exception as e:
        print(f"NIFTY fetch error: {e}")
        features_df["nifty_return"] = 0

    # 5. Merge Daily Return (Needed for Covariance in App)
    full_nav_df["date"] = pd.to_datetime(full_nav_df["date"])
    features_df = features_df.merge(
        full_nav_df[["scheme_code", "date", "daily_return"]], 
        on=["scheme_code", "date"], 
        how="left"
    )

    # 6. Category Inference
    print("Inferring Categories...")
    features_df["scheme_name"] = features_df["scheme_code"].map(code_name_map)
    
    def infer_category(name):
        if not isinstance(name, str): return "Hybrid"
        name = name.lower()
        if "equity" in name: return "Equity"
        if "debt" in name or "bond" in name: return "Debt"
        return "Hybrid"

    features_df["category"] = features_df["scheme_name"].apply(infer_category)

    # 7. AUM Data
    print("Processing AUM...")
    try:
        aum_df = pd.read_excel(
            "amnov2025repo.xls",
            sheet_name="MCR_MonthlyReport",
            header=2
        )
        aum_clean = aum_df.dropna(subset=["Scheme Name"])
        aum_col = [c for c in aum_clean.columns if "Average AUM" in str(c) or "Average Net Assets" in str(c)]
        
        if aum_col:
            aum_col = aum_col[0]
            aum_features = aum_clean[["Scheme Name", aum_col]]
            aum_features.columns = ["category_name_aum", "avg_aum"]
            
            # Map excel categories to our simple buckets for merging
            aum_features["simple_category"] = aum_features["category_name_aum"].apply(infer_category)
            aum_agg = aum_features.groupby("simple_category")["avg_aum"].mean().reset_index()
            aum_agg.columns = ["category", "avg_aum"]
            
            features_df = features_df.merge(aum_agg, on="category", how="left")
        else:
            features_df["avg_aum"] = 0

    except Exception as e:
        print(f"AUM Error: {e}")
        features_df["avg_aum"] = 0

    # 8. Target (3-m Future Cumulative Return)
    print("Creating target...")
    # Calculate future cum return:
    # Shift log_ret backward by 63 days -> Rolling Sum (future)
    # But rolling is backward looking.
    # Easiest: Shift backward 63 days, then take that row's rolling return? 
    # Current 'ret_3m' is backward 3m return.
    # Future 3m return at date t is 'ret_3m' at date t+63.
    features_df["target_return_3m"] = features_df.groupby("scheme_code")["ret_3m"].shift(-63)
    
    final_df = features_df.dropna()
    print(f"Final Data: {final_df.shape}")
    
    final_df.to_csv("processed_features.csv", index=False)
    print("Saved processed_features.csv")

if __name__ == "__main__":
    run_etl()
