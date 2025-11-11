# train_model.py
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# =========================
# Config
# =========================
WINDOW = 30
MODEL_PATH = "stmodel3.keras"  # Keras native format
SCALER_PATH = "scaler.pkl"
META_PATH = "meta.pkl"         # stores feature list + window

# =========================
# 1) Load data (CSV you already have)
# =========================
# Expect columns: Date, Close (as in your sample file)
CSV_PATH = "Download Data - STOCK_US_XNAS_NFLX.csv"
df = pd.read_csv(CSV_PATH, thousands=",")
df = df[["Date", "Close"]].copy()
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").set_index("Date")

# =========================
# 2) Indicators (more features for accuracy)
# =========================
close = df["Close"].astype(float)

df["SMA10"] = close.rolling(10).mean()
df["EMA10"] = close.ewm(span=10, adjust=False).mean()

# RSI(14)
d = close.diff()
gain = d.clip(lower=0).rolling(14).mean()
loss = (-d.clip(upper=0)).rolling(14).mean()
rs = gain / loss
df["RSI14"] = 100 - (100 / (1 + rs))

# MACD (12,26,9)
ema12 = close.ewm(span=12, adjust=False).mean()
ema26 = close.ewm(span=26, adjust=False).mean()
macd = ema12 - ema26
signal = macd.ewm(span=9, adjust=False).mean()
df["MACD"] = macd
df["MACDsig"] = signal

# Bollinger %B (20, 2)
ma20 = close.rolling(20).mean()
std20 = close.rolling(20).std(ddof=0)
upper = ma20 + 2 * std20
lower = ma20 - 2 * std20
df["BB_pctB"] = (close - lower) / (upper - lower)

# 1-day return and 10-day volatility
df["Ret1"] = close.pct_change()
df["Vol10"] = close.pct_change().rolling(10).std(ddof=0)

df = df.dropna().copy()

# =========================
# 3) Scaling
# =========================
features = ["Close", "SMA10", "EMA10", "RSI14", "MACD", "MACDsig", "BB_pctB", "Ret1", "Vol10"]
X_all = df[features].copy()

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X_all)
X_scaled = pd.DataFrame(X_scaled, index=X_all.index, columns=features)

# save scaler + meta
with open(SCALER_PATH, "wb") as f:
    pickle.dump(scaler, f)
with open(META_PATH, "wb") as f:
    pickle.dump({"features": features, "window": WINDOW}, f)

# =========================
# 4) Windowing
# =========================
def make_windows(arr, win=WINDOW):
    X, y = [], []
    for i in range(win, len(arr)):
        X.append(arr[i-win:i, :])  # past window rows, all features
        y.append(arr[i, 0])        # predict scaled Close (col 0)
    return np.array(X), np.array(y)

Xv = X_scaled.values
X, y = make_windows(Xv, WINDOW)

# Time-based splits
n = len(X)
i1 = int(n * 0.8)
i2 = int(n * 0.9)
X_train, y_train = X[:i1], y[:i1]
X_val,   y_val   = X[i1:i2], y[i1:i2]
X_test,  y_test  = X[i2:],   y[i2:]

# =========================
# 5) Model
# =========================
model = Sequential([
    Input((WINDOW, len(features))),
    LSTM(128, return_sequences=True),
    Dropout(0.2),
    LSTM(64),
    Dropout(0.2),
    Dense(64, activation="relu"),
    Dense(1)
])

model.compile(optimizer=Adam(1e-3), loss="huber", metrics=["mae"])

es = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
rlr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7, min_lr=1e-5, verbose=1)

print("Training...")
model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=300,
    batch_size=64,
    callbacks=[es, rlr],
    verbose=1
)

model.save(MODEL_PATH)
print(f"Saved model to {MODEL_PATH}")
print(f"Saved scaler to {SCALER_PATH}")
print(f"Saved meta to {META_PATH}")
