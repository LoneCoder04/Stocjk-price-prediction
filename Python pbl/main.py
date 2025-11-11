# predict_next.py
import datetime as dt
import pickle
import numpy as np
import pandas as pd
import yfinance as yf
from tensorflow.keras.models import load_model

MODEL_PATH = "stmodel3.keras"
SCALER_PATH = "scaler.pkl"
META_PATH = "meta.pkl"

def _compute_features(df):
    """Compute the same indicators as train_model.py; returns a DataFrame with all features."""
    close = df["Close"].astype(float)

    df["SMA10"] = close.rolling(10).mean()
    df["EMA10"] = close.ewm(span=10, adjust=False).mean()

    d = close.diff()
    gain = d.clip(lower=0).rolling(14).mean()
    loss = (-d.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    df["RSI14"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    df["MACD"] = macd
    df["MACDsig"] = signal

    ma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std(ddof=0)
    upper = ma20 + 2 * std20
    lower = ma20 - 2 * std20
    df["BB_pctB"] = (close - lower) / (upper - lower)

    df["Ret1"] = close.pct_change()
    df["Vol10"] = close.pct_change().rolling(10).std(ddof=0)

    return df.dropna().copy()

def _ensure_window_rows(df_feat, window):
    """Ensure we have at least 'window' rows; if not, return None."""
    if len(df_feat) < window:
        return None
    return df_feat.tail(window).copy()

def predict_next_close(ticker="NFLX", lookback_days=120):
    # Load artifacts
    model = load_model(MODEL_PATH, compile=False)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    with open(META_PATH, "rb") as f:
        meta = pickle.load(f)
    feats = meta["features"]
    window = int(meta["window"])

    # Download recent data; request a little extra to survive dropna
    end_dt = dt.datetime.now()
    start_dt = end_dt - dt.timedelta(days=max(lookback_days, 60))

    # Force auto_adjust=True explicitly (yfinance changed default)
    df = yf.download(ticker, start=start_dt, end=end_dt, auto_adjust=True, progress=False)
    if df.empty or "Close" not in df.columns:
        raise ValueError("No market data returned for ticker.")

    df = df[["Close"]].copy()
    df = _compute_features(df)
    last_block = _ensure_window_rows(df, window)
    if last_block is None:
        raise ValueError(f"Not enough rows after indicators. Need >= {window} rows.")

    # Scale using same columns/order as training
    X_raw = last_block[feats].copy()
    # Use DataFrame to preserve names; prevents the sklearn "feature names" warning
    X_scaled = pd.DataFrame(
        scaler.transform(X_raw),
        index=X_raw.index,
        columns=feats
    )

    # Model expects shape (1, window, n_features)
    X = X_scaled.values.reshape(1, window, len(feats))
    y_scaled = model.predict(X, verbose=0)[0, 0]

    # Inverse only the Close via a dummy row trick
    dummy = pd.DataFrame(
        data=np.zeros((1, len(feats))),
        columns=feats
    )
    dummy.iloc[0, dummy.columns.get_loc("Close")] = y_scaled
    inv = scaler.inverse_transform(dummy.values)[0, :]
    pred_close = float(inv[dummy.columns.get_loc("Close")])

    last_close = float(df["Close"].iloc[-1])
    last_dates = list(X_raw.index)

    return {
        "ticker": ticker,
        "pred_close": pred_close,
        "last_close": last_close,
        "last_dates": last_dates,
        "last_close_series": df["Close"].tail(len(last_dates)).copy()
    }

if __name__ == "__main__":
    out = predict_next_close("NFLX")
    print(f"Last close: {out['last_close']:.2f}")
    print(f"Predicted next close: {out['pred_close']:.2f}")
