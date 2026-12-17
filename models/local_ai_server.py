from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import yfinance as yf
import pandas as pd
import pandas_ta as ta
import joblib
import numpy as np

import os
import warnings
import uvicorn
import requests
import time


warnings.filterwarnings("ignore")

# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="Stock Prediction AI",
    description="AI stock prediction and virtual trading server",
    version="3.1.0"
)

# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_FILE = os.path.join(BASE_DIR, "stock_news_weather_model.pkl")
PORTFOLIO_FILE = os.path.join(BASE_DIR, "virtual_wallet.csv")

INITIAL_CASH = 10000.0

# Watchlist is kept for reference, but the API now supports ANY ticker
WATCHLIST = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", 
    "META", "NVDA", "JPM", "V", "WMT"
]

# ============================================================
# 12 FEATURES
# ============================================================

FEATURES = [
    "Return_1D",
    "Return_5D",
    "RSI_14",
    "MACD",
    "News_Sentiment",
    "News_Volume",
    "Weather_Temperature",
    "Weather_Precipitation",
    "Weather_Wind",
    "Weather_Humidity",
    "Extreme_Weather",
    "Temperature_Anomaly"
]

# ============================================================
# LOAD AI MODEL
# ============================================================

print("=" * 70)
print("STOCK MARKET AI SERVER")
print("=" * 70)

print(f"Model file: {MODEL_FILE}")
print(f"Portfolio file: {PORTFOLIO_FILE}")

print("Expected features:")
for feature in FEATURES:
    print(f"  - {feature}")

print("=" * 70)

model_package = None
models = {}
default_model = None  # <-- Global fallback model added here
model_features = FEATURES.copy()

try:
    model_package = joblib.load(MODEL_FILE)
    print("AI model package loaded successfully.")

    if isinstance(model_package, dict):
        
        # ----------------------------------------------------
        # Stock models
        # ----------------------------------------------------
        models = model_package.get("models", {})

        # ----------------------------------------------------
        # Feature list stored in model
        # ----------------------------------------------------
        stored_features = model_package.get("features", None)

        if stored_features:
            model_features = list(stored_features)

        # ----------------------------------------------------
        # Pick a fallback model for untrained tickers
        # ----------------------------------------------------
        default_model = model_package.get("default_model", None)

        if default_model is None and models:
            # Use the first available model as fallback
            default_model = list(models.values())[0]

        if default_model is not None:
            print("Fallback/default model available for untrained tickers.")
        else:
            print("WARNING: No fallback model. Only trained tickers will work.")

        print(f"Loaded stock models: {list(models.keys())}")
        print(f"Model features: {model_features}")

        if model_features != FEATURES:
            print("WARNING: The feature order stored in the model is different from the server FEATURES.")
            print("Using the feature order stored inside the trained model.")
            FEATURES = model_features

    else:
        print("WARNING: Model package is not a dictionary.")
        print("The loaded object may be an individual model.")
        models = {}

except Exception as e:
    print("ERROR: Could not load AI model.")
    print(str(e))
    model_package = None

print("=" * 70)

# ============================================================
# MODEL STATUS
# ============================================================

def model_loaded():
    return (
        model_package is not None 
        and 
        (len(models) > 0 or default_model is not None)
    )

# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():
    return {
        "success": True,
        "status": "online",
        "service": "Stock Prediction AI",
        "version": "3.1.0",
        "model_loaded": model_loaded(),
        "model_file": MODEL_FILE,
        "portfolio_file": PORTFOLIO_FILE,
        "features": FEATURES,
        "stock_models": list(models.keys()),
        "default_model_available": default_model is not None,
        "supports_any_ticker": True,
        "endpoints": {
            "health": "/health",
            "prediction": "/predict/{ticker}",
            "trade": "/trade/{ticker}",
            "portfolio": "/portfolio",
            "reset": "/portfolio/reset"
        }
    }

# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():
    return {
        "success": True,
        "status": "healthy",
        "model_loaded": model_loaded(),
        "model_file_exists": os.path.exists(MODEL_FILE),
        "portfolio_file_exists": os.path.exists(PORTFOLIO_FILE),
        "stock_models": list(models.keys()),
        "default_model_available": default_model is not None,
        "features": FEATURES
    }

# ============================================================
# CREATE EMPTY WALLET
# ============================================================

def create_empty_wallet():
    wallet = {"CASH": INITIAL_CASH}
    # No need to pre-fill tickers — wallet is now dynamic
    return wallet

# ============================================================
# LOAD VIRTUAL WALLET
# ============================================================

def load_wallet():
    if not os.path.exists(PORTFOLIO_FILE):
        print("Wallet does not exist.")
        print("Creating new virtual wallet.")
        wallet = create_empty_wallet()
        save_wallet(wallet)
        return wallet

    try:
        df = pd.read_csv(PORTFOLIO_FILE)

        if df.empty:
            print("Wallet file is empty.")
            wallet = create_empty_wallet()
            save_wallet(wallet)
            return wallet

        wallet = {}

        # CASH
        if "CASH" in df.columns:
            cash_value = df.iloc[0]["CASH"]
            wallet["CASH"] = INITIAL_CASH if pd.isna(cash_value) else float(cash_value)
        else:
            wallet["CASH"] = INITIAL_CASH

        # ALL other columns are tickers (dynamic, not limited to WATCHLIST)
        for col in df.columns:
            if col == "CASH":
                continue
            value = df.iloc[0][col]
            wallet[col] = 0 if pd.isna(value) else int(float(value))

        return wallet

    except Exception as e:
        print("Wallet loading error:")
        print(str(e))
        return create_empty_wallet()

# ============================================================
# SAVE VIRTUAL WALLET
# ============================================================

def save_wallet(wallet):
    try:
        directory = os.path.dirname(PORTFOLIO_FILE)
        if directory:
            os.makedirs(directory, exist_ok=True)

        clean_wallet = {}
        clean_wallet["CASH"] = float(wallet.get("CASH", INITIAL_CASH))

        # Save ALL tickers currently in the wallet (dynamic)
        for key, value in wallet.items():
            if key == "CASH":
                continue
            clean_wallet[key] = int(value)

        df = pd.DataFrame([clean_wallet])
        df.to_csv(PORTFOLIO_FILE, index=False)

        if not os.path.exists(PORTFOLIO_FILE):
            print("ERROR: Wallet file was not created.")
            return False

        print("Wallet saved successfully:")
        print(clean_wallet)
        return True

    except Exception as e:
        print("Wallet saving error:")
        print(str(e))
        return False

# ============================================================
# DOWNLOAD STOCK DATA
# ============================================================

def download_stock_data(ticker):
    try:
        ticker = ticker.upper().strip()
        print(f"Downloading market data: {ticker}")

        data = yf.download(
            ticker,
            period="1y",
            interval="1d",
            progress=False,
            auto_adjust=True
        )

        if data is None or data.empty:
            return None

        # HANDLE MULTIINDEX
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        required_columns = ["Open", "High", "Low", "Close", "Volume"]

        for column in required_columns:
            if column not in data.columns:
                print(f"{ticker}: Missing {column}")
                return None

        data = data[required_columns].copy()
        return data

    except Exception as e:
        print(f"Yahoo Finance error for {ticker}:")
        print(str(e))
        return None

# ============================================================
# GET CURRENT STOCK PRICE
# ============================================================

def get_current_price(ticker):
    try:
        ticker = ticker.upper().strip()
        data = yf.download(
            ticker,
            period="5d",
            interval="1d",
            progress=False,
            auto_adjust=True
        )

        if data is None or data.empty:
            return None

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        if "Close" not in data.columns:
            return None

        close_series = data["Close"].dropna()
        if close_series.empty:
            return None

        return float(close_series.iloc[-1])

    except Exception as e:
        print(f"Price error for {ticker}:")
        print(str(e))
        return None

# ============================================================
# NEWS DATA
# ============================================================

def download_gdelt_news(ticker):
    try:
        ticker = ticker.upper().strip()
        print(f"Downloading GDELT news: {ticker}")

        url = "https://api.gdeltproject.org/api/v2/doc/doc"
        params = {
            "query": f'"{ticker}"',
            "mode": "artlist",
            "format": "json",
            "maxrecords": 50,
            "sort": "datedesc"
        }

        response = requests.get(url, params=params, timeout=15)

        if response.status_code != 200:
            print(f"GDELT returned HTTP {response.status_code}")
            return {"News_Sentiment": 0.0, "News_Volume": 0.0}

        result = response.json()
        articles = result.get("articles", [])

        if not articles:
            print(f"No recent news found for {ticker}")
            return {"News_Sentiment": 0.0, "News_Volume": 0.0}

        positive_words = [
            "gain", "gains", "growth", "rise", "rises", "rising", "surge", 
            "surges", "strong", "profit", "profits", "positive", "bullish", 
            "beat", "beats", "upgrade", "upgraded", "success"
        ]
        negative_words = [
            "fall", "falls", "falling", "drop", "drops", "decline", "declines", 
            "loss", "losses", "negative", "bearish", "downgrade", "downgraded", 
            "weak", "risk", "risks", "crisis"
        ]

        sentiment_scores = []

        for article in articles:
            title = str(article.get("title", "")).lower()
            positive_count = sum(title.count(word) for word in positive_words)
            negative_count = sum(title.count(word) for word in negative_words)
            
            total = positive_count + negative_count
            if total == 0:
                score = 0.0
            else:
                score = (positive_count - negative_count) / total
            
            sentiment_scores.append(score)

        if sentiment_scores:
            news_sentiment = float(np.mean(sentiment_scores))
        else:
            news_sentiment = 0.0

        news_volume = float(len(articles))

        print(f"{ticker} News Sentiment: {news_sentiment:.4f}")
        print(f"{ticker} News Volume: {news_volume}")

        return {"News_Sentiment": news_sentiment, "News_Volume": news_volume}

    except Exception as e:
        print(f"GDELT error for {ticker}:")
        print(str(e))
        return {"News_Sentiment": 0.0, "News_Volume": 0.0}

# ============================================================
# WEATHER DATA
# ============================================================

def download_weather_data():
    try:
        print("Downloading weather data...")
        latitude = 6.9271
        longitude = 79.8612

        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
            "timezone": "auto"
        }

        response = requests.get(url, params=params, timeout=15)

        if response.status_code != 200:
            print(f"Weather API error: HTTP {response.status_code}")
            return default_weather()

        result = response.json()
        current = result.get("current", {})

        temperature = float(current.get("temperature_2m", 0.0))
        precipitation = float(current.get("precipitation", 0.0))
        wind = float(current.get("wind_speed_10m", 0.0))
        humidity = float(current.get("relative_humidity_2m", 0.0))

        extreme_weather = 0.0
        if precipitation >= 20 or wind >= 50 or temperature >= 40 or temperature <= 0:
            extreme_weather = 1.0

        temperature_anomaly = temperature - 27.0

        weather = {
            "Weather_Temperature": temperature,
            "Weather_Precipitation": precipitation,
            "Weather_Wind": wind,
            "Weather_Humidity": humidity,
            "Extreme_Weather": extreme_weather,
            "Temperature_Anomaly": temperature_anomaly
        }

        print("Weather:")
        print(weather)
        return weather

    except Exception as e:
        print("Weather download error:")
        print(str(e))
        return default_weather()

def default_weather():
    return {
        "Weather_Temperature": 27.0,
        "Weather_Precipitation": 0.0,
        "Weather_Wind": 0.0,
        "Weather_Humidity": 0.0,
        "Extreme_Weather": 0.0,
        "Temperature_Anomaly": 0.0
    }

# ============================================================
# BUILD TECHNICAL FEATURES
# ============================================================

def calculate_market_features(data):
    try:
        data["Return_1D"] = data["Close"].pct_change(1)
        data["Return_5D"] = data["Close"].pct_change(5)
        data["RSI_14"] = ta.rsi(data["Close"], length=14)

        macd = ta.macd(data["Close"])
        if macd is None:
            return None

        if "MACD_12_26_9" in macd.columns:
            data["MACD"] = macd["MACD_12_26_9"]
        else:
            macd_columns = [
                col for col in macd.columns
                if str(col).startswith("MACD_") and "h_" not in str(col) and "s_" not in str(col)
            ]
            if macd_columns:
                data["MACD"] = macd[macd_columns[0]]
            else:
                return None

        return data

    except Exception as e:
        print("Technical feature error:")
        print(str(e))
        return None

# ============================================================
# FORCE ALL FEATURES TO NUMERIC
# ============================================================

def prepare_features(feature_df):
    try:
        feature_df = feature_df.copy()

        for feature in FEATURES:
            if feature not in feature_df.columns:
                print(f"Missing feature: {feature}")
                return None
            feature_df[feature] = pd.to_numeric(feature_df[feature], errors="coerce")

        feature_df = feature_df.replace([np.inf, -np.inf], np.nan)
        feature_df = feature_df.fillna(0.0)
        feature_df = feature_df.astype(np.float32)

        return feature_df

    except Exception as e:
        print("Feature preparation error:")
        print(str(e))
        return None

# ============================================================
# GET STOCK MODEL (Updated for Fallback)
# ============================================================

def get_stock_model(ticker):
    ticker = ticker.upper().strip()

    # If a ticker-specific model exists, use it
    if ticker in models:
        print(f"Using trained model for {ticker}")
        return models[ticker]

    # Otherwise, fall back to the default model
    if default_model is not None:
        print(f"No trained model for {ticker}. Using fallback/default model.")
        return default_model

    print(f"No model available for {ticker}")
    return None

# ============================================================
# ANALYZE MARKET
# ============================================================

def analyze_market(ticker):
    try:
        ticker = ticker.upper().strip()

        if not model_loaded():
            print("AI model is not loaded.")
            return None

        stock_model = get_stock_model(ticker)
        if stock_model is None:
            return None

        data = download_stock_data(ticker)
        if data is None:
            print(f"No market data for {ticker}")
            return None

        data = calculate_market_features(data)
        if data is None:
            return None

        news = download_gdelt_news(ticker)
        weather = download_weather_data()

        data["News_Sentiment"] = float(news.get("News_Sentiment", 0.0))
        data["News_Volume"] = float(news.get("News_Volume", 0.0))
        
        data["Weather_Temperature"] = float(weather.get("Weather_Temperature", 27.0))
        data["Weather_Precipitation"] = float(weather.get("Weather_Precipitation", 0.0))
        data["Weather_Wind"] = float(weather.get("Weather_Wind", 0.0))
        data["Weather_Humidity"] = float(weather.get("Weather_Humidity", 0.0))
        data["Extreme_Weather"] = float(weather.get("Extreme_Weather", 0.0))
        data["Temperature_Anomaly"] = float(weather.get("Temperature_Anomaly", 0.0))

        latest_data = data.dropna(subset=FEATURES).tail(1)

        if latest_data.empty:
            print(f"No valid feature row for {ticker}")
            return None

        live_features = latest_data[FEATURES].copy()
        live_features = prepare_features(live_features)

        if live_features is None:
            return None

        print()
        print(f"FEATURES FOR {ticker}")
        print(live_features.to_dict(orient="records")[0])

        current_price = float(latest_data["Close"].iloc[0])
        prediction = int(stock_model.predict(live_features)[0])
        probabilities = stock_model.predict_proba(live_features)[0]

        down_probability = float(probabilities[0])
        up_probability = float(probabilities[1])

        up_probability_percent = round(up_probability * 100, 2)
        down_probability_percent = round(down_probability * 100, 2)

        if prediction == 1:
            direction = "UP"
        else:
            direction = "DOWN"

        if up_probability_percent > 52:
            decision = "BUY"
        elif up_probability_percent < 48:
            decision = "SELL"
        else:
            decision = "HOLD"

        if prediction == 1:
            confidence_score = up_probability
        else:
            confidence_score = down_probability

        confidence_percent = round(confidence_score * 100, 2)

        if confidence_score >= 0.80:
            confidence = "Very High"
        elif confidence_score >= 0.65:
            confidence = "High"
        elif confidence_score >= 0.55:
            confidence = "Medium"
        else:
            confidence = "Low"

        result = {
            "ticker": ticker,
            "current_price": round(current_price, 2),
            "prediction": prediction,
            "direction": direction,
            "decision": decision,
            "up_probability": up_probability_percent,
            "down_probability": down_probability_percent,
            "confidence": confidence,
            "confidence_score": confidence_percent,
            "features": {
                feature: float(live_features[feature].iloc[0])
                for feature in FEATURES
            }
        }

        print()
        print("AI Prediction:")
        print(result)
        return result

    except Exception as e:
        print(f"Market analysis error for {ticker}:")
        print(str(e))
        return None

# ============================================================
# PREDICTION ENDPOINT
# ============================================================

@app.get("/predict/{ticker}")
def predict_stock(ticker: str):
    ticker = ticker.upper().strip()
    result = analyze_market(ticker)

    if result is None:
        return {"success": False, "error": f"Could not analyze {ticker}"}

    return {"success": True, **result}

# ============================================================
# PORTFOLIO ENDPOINT
# ============================================================

@app.get("/portfolio")
def get_portfolio():
    try:
        print()
        print("=" * 70)
        print("PORTFOLIO REQUEST")
        print("=" * 70)

        wallet = load_wallet()
        print("WALLET LOADED:")
        print(wallet)

        cash = float(wallet.get("CASH", 0))
        holdings = {}
        invested = 0.0

        # Iterate over ALL tickers in the wallet (not just WATCHLIST)
        tickers_in_wallet = [
            k for k in wallet.keys() if k != "CASH" and int(wallet.get(k, 0)) > 0
        ]

        for ticker in tickers_in_wallet:
            shares = int(wallet.get(ticker, 0))
            if shares <= 0:
                continue

            price = get_current_price(ticker)
            if price is None:
                print(f"Could not get price for {ticker}")
                continue

            value = shares * price
            invested += value

            holdings[ticker] = {
                "shares": shares,
                "price": round(price, 2),
                "value": round(value, 2)
            }

        total_value = cash + invested

        result = {
            "success": True,
            "cash": round(cash, 2),
            "total_value": round(total_value, 2),
            "invested": round(invested, 2),
            "holdings": holdings
        }

        print("PORTFOLIO RESPONSE:")
        print(result)
        print("=" * 70)
        return result

    except Exception as e:
        print("PORTFOLIO ERROR:")
        print(str(e))
        return {"success": False, "error": str(e)}

# ============================================================
# TRADE ENDPOINT
# ============================================================

@app.post("/trade/{ticker}")
def execute_trade(ticker: str):
    try:
        ticker = ticker.upper().strip()
        print()
        print("=" * 70)
        print(f"TRADE REQUEST: {ticker}")
        print("=" * 70)

        # ====================================================
        # WATCHLIST CHECK REMOVED - ANY TICKER IS ALLOWED
        # ====================================================

        wallet = load_wallet()
        cash = float(wallet.get("CASH", 0))
        shares_owned = int(wallet.get(ticker, 0))

        prediction = analyze_market(ticker)
        if prediction is None:
            return {
                "success": False,
                "executed": False,
                "error": f"Could not analyze {ticker}"
            }

        decision = prediction["decision"]
        current_price = float(prediction["current_price"])

        print(f"DECISION: {decision}")
        print(f"PRICE: ${current_price:.2f}")
        print(f"CASH BEFORE: ${cash:.2f}")
        print(f"SHARES BEFORE: {shares_owned}")

        executed = False
        action = "NONE"
        shares_traded = 0
        trade_value = 0.0
        status = ""

        if decision == "BUY":
            if cash < current_price:
                action = "HOLD"
                status = f"BUY signal detected for {ticker}, but insufficient cash. Available: ${cash:.2f}, required: ${current_price:.2f}."
            else:
                investment_amount = cash
                shares_to_buy = int(investment_amount / current_price)

                if shares_to_buy <= 0:
                    action = "HOLD"
                    status = f"BUY signal detected for {ticker}, but available cash cannot purchase one share."
                else:
                    cost = shares_to_buy * current_price
                    wallet["CASH"] = cash - cost
                    wallet[ticker] = shares_owned + shares_to_buy

                    shares_traded = shares_to_buy
                    trade_value = cost
                    executed = True
                    action = "BUY"
                    status = f"Agent BOUGHT {shares_to_buy} shares of {ticker} for ${cost:.2f}."

        elif decision == "SELL":
            if shares_owned <= 0:
                action = "HOLD"
                status = f"SELL signal detected for {ticker}, but agent owns no shares."
            else:
                revenue = shares_owned * current_price
                wallet["CASH"] = cash + revenue
                wallet[ticker] = 0

                shares_traded = shares_owned
                trade_value = revenue
                executed = True
                action = "SELL"
                status = f"Agent SOLD {shares_owned} shares of {ticker} for ${revenue:.2f}."

        else:
            action = "HOLD"
            status = f"AI decision for {ticker} is HOLD. No trade executed."

        saved = save_wallet(wallet)
        if not saved:
            return {
                "success": False,
                "executed": False,
                "error": "Trade was calculated but wallet could not be saved."
            }

        new_cash = float(wallet.get("CASH", 0))
        new_shares = int(wallet.get(ticker, 0))

        print("WALLET AFTER:")
        print(wallet)
        print(f"CASH AFTER: ${new_cash:.2f}")
        print(f"{ticker} SHARES AFTER: {new_shares}")
        print(f"TRADE EXECUTED: {executed}")
        print("=" * 70)

        return {
            "success": True,
            "executed": executed,
            "action": action,
            "ticker": ticker,
            "status": status,
            "decision": decision,
            "direction": prediction["direction"],
            "current_price": current_price,
            "up_probability": prediction["up_probability"],
            "down_probability": prediction["down_probability"],
            "confidence": prediction["confidence"],
            "confidence_score": prediction["confidence_score"],
            "shares_traded": shares_traded,
            "trade_value": round(trade_value, 2),
            "shares": new_shares,
            "cash": round(new_cash, 2)
        }

    except Exception as e:
        print("TRADE ERROR:")
        print(str(e))
        return {"success": False, "executed": False, "error": str(e)}

# ============================================================
# RESET VIRTUAL WALLET
# ============================================================

@app.post("/portfolio/reset")
def reset_portfolio():
    try:
        print()
        print("=" * 70)
        print("RESETTING VIRTUAL PORTFOLIO")

        wallet = create_empty_wallet()
        saved = save_wallet(wallet)

        if not saved:
            return {"success": False, "error": "Could not reset wallet"}

        print("Portfolio reset successfully.")
        print(wallet)
        print("=" * 70)

        return {
            "success": True,
            "message": "Virtual portfolio reset",
            "cash": INITIAL_CASH,
            "holdings": {}
        }

    except Exception as e:
        print("Reset error:", str(e))
        return {"success": False, "error": str(e)}

# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":
    print()
    print("=" * 70)
    print("STOCK PREDICTION AI SERVER")
    print(f"Model: {MODEL_FILE}")
    print(f"Wallet: {PORTFOLIO_FILE}")
    print("http://localhost:8000")
    print("=" * 70)
    print()

    uvicorn.run(
        "local_ai_server:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )