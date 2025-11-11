import customtkinter as ctk
import yfinance as yf
import datetime as dt
import numpy as np
from tensorflow.keras.models import load_model
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from tkinter import messagebox
import threading
import time


# ---------------------------------------------------------
# Load Model + Scaler + Meta
# ---------------------------------------------------------
MODEL_PATH = "stmodel3.keras"
SCALER_PATH = "scaler.pkl"
META_PATH = "meta.pkl"

model = load_model(MODEL_PATH, compile=False)

with open(SCALER_PATH, "rb") as f:
    scaler = pickle.load(f)

with open(META_PATH, "rb") as f:
    meta = pickle.load(f)

FEATURES = meta["features"]
WINDOW = meta["window"]


# ---------------------------------------------------------
# Feature Engineering (same as training)
# ---------------------------------------------------------
def compute_features(df):
    close = df["Close"].astype(float)

    df["SMA10"] = close.rolling(10).mean()
    df["EMA10"] = close.ewm(span=10, adjust=False).mean()

    d = close.diff()
    gain = d.clip(lower=0).rolling(14).mean()
    loss = (-d.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    df["RSI14"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12).mean()
    ema26 = close.ewm(span=26).mean()
    macd = ema12 - ema26
    df["MACD"] = macd
    df["MACDsig"] = macd.ewm(span=9).mean()

    ma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std(ddof=0)
    df["BB_pctB"] = (close - (ma20 - 2 * std20)) / (4 * std20)
    df["Ret1"] = close.pct_change()
    df["Vol10"] = close.pct_change().rolling(10).std()

    return df.dropna().copy()


# ---------------------------------------------------------
# Predict Next-Day Close
# ---------------------------------------------------------
def predict_next(ticker):
    end = dt.datetime.now()
    start = end - dt.timedelta(days=150)

    df = yf.download(ticker, start=start, end=end, auto_adjust=True)
    if df.empty:
        raise ValueError("Could not fetch market data.")

    df = df[["Close"]].copy()
    df = compute_features(df)

    if len(df) < WINDOW:
        raise ValueError(f"Not enough data for {ticker}.")

    block = df.tail(WINDOW)[FEATURES].copy()

    scaled = pd.DataFrame(
        scaler.transform(block),
        columns=FEATURES,
        index=block.index
    )

    X = scaled.values.reshape(1, WINDOW, len(FEATURES))
    y_scaled = model.predict(X, verbose=0)[0][0]

    dummy = pd.DataFrame([[0] * len(FEATURES)], columns=FEATURES)
    dummy.loc[0, "Close"] = y_scaled
    inv = scaler.inverse_transform(dummy.values)[0][0]

    return float(df["Close"].iloc[-1]), float(inv), df["Close"].tail(60)


# ---------------------------------------------------------
# GUI
# ---------------------------------------------------------
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

root = ctk.CTk()
root.title("Stock Predictor (Dark Edition)")
root.geometry("900x650")

title = ctk.CTkLabel(root, text="Stock Price Predictor", font=("Arial", 28))
title.pack(pady=15)

dropdown_values = ["AAPL", "TSLA", "NFLX", "MSFT", "AMZN", "GOOGL", "META", "NVDA"]

ticker_var = ctk.StringVar(value="NFLX")
dropdown = ctk.CTkComboBox(
    root,
    values=dropdown_values,
    variable=ticker_var,
    width=200,
    font=("Arial", 16)
)
dropdown.pack(pady=10)

status_label = ctk.CTkLabel(root, text="", font=("Arial", 16))
status_label.pack()

# Matplotlib dark theme
plt.style.use("dark_background")
fig, ax = plt.subplots(figsize=(7, 4), dpi=100)

canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack(pady=20)


# ---------------------------------------------------------
# Loading animation
# ---------------------------------------------------------
loading_flag = [False]

def animate():
    dots = ["", ".", "..", "..."]
    i = 0
    while loading_flag[0]:
        status_label.configure(text=f"Predicting{dots[i % 4]}")
        i += 1
        time.sleep(0.4)


# ---------------------------------------------------------
# Predict button handler (threaded)
# ---------------------------------------------------------
def start_prediction():
    threading.Thread(target=predict_button_action, daemon=True).start()


def predict_button_action():
    ticker = ticker_var.get()

    loading_flag[0] = True
    threading.Thread(target=animate, daemon=True).start()

    try:
        last_close, pred, hist = predict_next(ticker)

        loading_flag[0] = False
        status_label.configure(text="Prediction Complete")

        # Plot refreshed chart
        ax.clear()
        ax.plot(hist.index, hist.values, marker="o", linestyle="-", linewidth=2)
        ax.set_title(f"{ticker} - Last 60 Days", fontsize=14)
        ax.set_xlabel("Date")
        ax.set_ylabel("Close Price")
        ax.grid(True, linestyle="--", alpha=0.3)
        plt.setp(ax.get_xticklabels(), rotation=25)

        # Predicted next point (extended x)
        next_x = hist.index[-1] + (hist.index[-1] - hist.index[-2])
        ax.plot([hist.index[-1], next_x], [last_close, pred],
                linestyle="--", linewidth=2, color="cyan")
        ax.scatter([next_x], [pred], color="cyan", s=60)

        canvas.draw_idle()

        result_label.configure(
            text=f"Last Close: ${last_close:.2f}    |    Predicted: ${pred:.2f}"
        )

    except Exception as e:
        loading_flag[0] = False
        status_label.configure(text="")
        messagebox.showerror("Error", str(e))


predict_btn = ctk.CTkButton(
    root,
    text="Predict",
    command=start_prediction,
    width=200,
    height=40,
    font=("Arial", 18)
)
predict_btn.pack(pady=10)

result_label = ctk.CTkLabel(root, text="", font=("Arial", 18))
result_label.pack(pady=10)

root.mainloop()
