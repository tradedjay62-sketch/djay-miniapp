from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
import numpy as np
import pandas as pd
import yfinance as yf

app = FastAPI(title="TRADEDJAY Signal Mini App API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PAIR_TO_TICKER = {
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
    "GBP/JPY": "GBPJPY=X",
    "AUD/CAD": "AUDCAD=X",
    "GBP/CHF": "GBPCHF=X",
    "EUR/JPY": "EURJPY=X",
    "USD/CHF": "USDCHF=X",
    "AUD/USD": "AUDUSD=X",
    "USD/CAD": "USDCAD=X",
}

INTERVAL_MAP = {
    "1m": ("1m", "2d"),
    "3m": ("2m", "5d"),
    "5m": ("5m", "5d"),
    "15m": ("15m", "10d"),
}


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)


def analyze_market(df: pd.DataFrame) -> dict:
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if len(df) < 25:
        return {
            "signal": "ATTENDRE (PAS DE SETUP)",
            "confidence": 45,
            "structure": "Pas assez de bougies pour analyser la structure",
            "price": round(float(df["Close"].iloc[-1]), 5) if len(df) else None,
        }

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    open_p = df["Open"].astype(float)

    current_price = float(close.iloc[-1])

    # 1. Trendline / EMA structure
    ema_fast = close.ewm(span=8, adjust=False).mean()
    ema_slow = close.ewm(span=21, adjust=False).mean()
    trend_up = bool(ema_fast.iloc[-1] > ema_slow.iloc[-1])
    trend_down = bool(ema_fast.iloc[-1] < ema_slow.iloc[-1])

    # 2. Support / Resistance & Supply / Demand zones (last 20 candles)
    lookback = df.iloc[-21:-1]
    resistance_zone = float(lookback["High"].max())
    support_zone = float(lookback["Low"].min())
    zone_range = max(resistance_zone - support_zone, 1e-6)

    near_support_or_demand = (current_price - support_zone) <= (zone_range * 0.22)
    near_resistance_or_supply = (resistance_zone - current_price) <= (zone_range * 0.22)

    # 3. Candlestick psychology & Price Action on latest closed/current candle
    last_open = float(open_p.iloc[-1])
    last_close = float(close.iloc[-1])
    last_high = float(high.iloc[-1])
    last_low = float(low.iloc[-1])

    total_range = max(last_high - last_low, 1e-9)
    body = abs(last_close - last_open)
    upper_wick = last_high - max(last_open, last_close)
    lower_wick = min(last_open, last_close) - last_low

    body_ratio = body / total_range
    bullish_candle = last_close > last_open
    bearish_candle = last_close < last_open
    strong_bullish = bullish_candle and body_ratio >= 0.45
    strong_bearish = bearish_candle and body_ratio >= 0.45
    bullish_rejection = lower_wick >= (body * 1.2) and lower_wick > upper_wick
    bearish_rejection = upper_wick >= (body * 1.2) and upper_wick > lower_wick

    # 4. RSI indicator
    rsi_val = float(compute_rsi(close, 14).iloc[-1])

    call_score = 0
    put_score = 0
    reasons = []

    if trend_up:
        call_score += 1
        reasons.append("Tendance haussière")
    elif trend_down:
        put_score += 1
        reasons.append("Tendance baissière")

    if near_support_or_demand:
        call_score += 1
        reasons.append("Zone Support/Demand")
    if near_resistance_or_supply:
        put_score += 1
        reasons.append("Zone Résistance/Supply")

    if strong_bullish or bullish_rejection:
        call_score += 1
        reasons.append("Bougie/Rejet haussier")
    if strong_bearish or bearish_rejection:
        put_score += 1
        reasons.append("Bougie/Rejet baissier")

    if rsi_val <= 42:
        call_score += 1
        reasons.append(f"RSI {rsi_val:.1f} (zone basse)")
    elif rsi_val >= 58:
        put_score += 1
        reasons.append(f"RSI {rsi_val:.1f} (zone haute)")

    if call_score >= 2 and call_score > put_score:
        confidence = min(90, 58 + call_score * 8)
        return {
            "signal": "CALL (ACHAT)",
            "confidence": confidence,
            "structure": f"{' + '.join(reasons[:3])} | RSI {rsi_val:.1f}",
            "price": round(current_price, 5),
        }

    if put_score >= 2 and put_score > call_score:
        confidence = min(90, 58 + put_score * 8)
        return {
            "signal": "PUT (VENTE)",
            "confidence": confidence,
            "structure": f"{' + '.join(reasons[:3])} | RSI {rsi_val:.1f}",
            "price": round(current_price, 5),
        }

    return {
        "signal": "ATTENDRE (PAS DE SETUP)",
        "confidence": 50,
        "structure": f"Confluence faible (RSI {rsi_val:.1f} – Marché neutre)",
        "price": round(current_price, 5),
    }


@app.get("/api/signal")
def get_signal(
    pair: str = Query(default="GBP/CHF"),
    timeframe: str = Query(default="1m"),
):
    normalized_pair = pair.strip().upper()
    ticker = PAIR_TO_TICKER.get(normalized_pair)
    if not ticker:
        cleaned = normalized_pair.replace("/", "").replace("-", "")
        ticker = f"{cleaned}=X" if len(cleaned) == 6 else normalized_pair

    interval, period = INTERVAL_MAP.get(timeframe.strip().lower(), ("1m", "2d"))

    try:
        df = yf.download(tickers=ticker, interval=interval, period=period, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        analysis = analyze_market(df)
        now_str = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")

        return {
            "pair": normalized_pair,
            "timeframe": timeframe,
            "signal": analysis["signal"],
            "confidence": analysis["confidence"],
            "structure": analysis["structure"],
            "price": analysis["price"],
            "time": now_str,
        }
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"error": f"Erreur lors de l'analyse du marché: {str(exc)}"},
        )


@app.get("/")
def serve_index():
    index_path = Path(__file__).resolve().parent / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"status": "ok", "message": "TRADEDJAY Mini App backend running"}
