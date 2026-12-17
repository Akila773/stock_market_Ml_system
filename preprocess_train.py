"""
=======================================================================
PART 2 - STOCK MARKET AI
PREPROCESSING + TRAINING
=======================================================================

Loads data downloaded by:

    1_download_data.py

Performs:

    Yahoo data
        ↓
    Technical indicators
        ↓
    News sentiment
        ↓
    News aggregation
        ↓
    Weather features
        ↓
    Information lag
        ↓
    Target creation
        ↓
    Numeric cleaning
        ↓
    Chronological train/test split
        ↓
    XGBoost training

IMPORTANT:
This file DOES NOT perform final test evaluation.

The exact test dataset is saved for:

    3_test_model.py

=======================================================================
"""

import os
import re
import json
import pickle
import warnings

from datetime import datetime

import numpy as np
import pandas as pd

from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBClassifier


warnings.filterwarnings("ignore")


# =====================================================================
# CONFIGURATION
# =====================================================================

STOCKS = [

    "AAPL",
    "AMZN",
    "GOOGL",
    "JPM",
    "META",
    "MSFT",
    "NFLX",
    "NVDA",
    "TSLA",

]


# =====================================================================
# TARGET
# =====================================================================

FUTURE_DAYS = 5

TARGET_RETURN = 0.01


# =====================================================================
# TRAINING
# =====================================================================

TRAIN_RATIO = 0.80

RANDOM_STATE = 42


# =====================================================================
# INFORMATION LAG
# =====================================================================

INFORMATION_LAG_DAYS = 1


# =====================================================================
# DIRECTORIES
# =====================================================================

DATA_DIR = "data"

NEWS_DIR = os.path.join(
    DATA_DIR,
    "news"
)

WEATHER_DIR = os.path.join(
    DATA_DIR,
    "weather"
)

PROCESSED_DIR = os.path.join(
    DATA_DIR,
    "processed"
)

MODEL_DIR = "models"

RESULTS_DIR = "results"


for directory in [

    PROCESSED_DIR,
    MODEL_DIR,
    RESULTS_DIR,

]:

    os.makedirs(
        directory,
        exist_ok=True
    )


# =====================================================================
# OUTPUT FILES
# =====================================================================

COMBINED_DATA_FILE = os.path.join(
    PROCESSED_DIR,
    "news_weather_training_data.csv"
)


TRAINING_DATA_FILE = os.path.join(
    PROCESSED_DIR,
    "training_data.csv"
)


TESTING_DATA_FILE = os.path.join(
    PROCESSED_DIR,
    "testing_data.csv"
)


MODEL_FILE = os.path.join(
    MODEL_DIR,
    "stock_news_weather_model.pkl"
)


METADATA_FILE = os.path.join(
    MODEL_DIR,
    "stock_news_weather_model_metadata.json"
)


FEATURE_IMPORTANCE_FILE = os.path.join(
    RESULTS_DIR,
    "feature_importance.csv"
)


# =====================================================================
# FEATURES
# =====================================================================

FEATURES = [

    # Technical

    "Return_1D",
    "Return_5D",
    "RSI_14",
    "MACD",

    # News

    "News_Sentiment",
    "News_Volume",

    # Weather

    "Weather_Temperature",
    "Weather_Precipitation",
    "Weather_Wind",
    "Weather_Humidity",
    "Extreme_Weather",
    "Temperature_Anomaly",

]


# =====================================================================
# UTILITY
# =====================================================================

def force_numeric(
    df,
    columns
):

    df = df.copy()

    for column in columns:

        if column not in df.columns:

            df[column] = np.nan

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    return df


# =====================================================================
# RSI
# =====================================================================

def calculate_rsi(
    series,
    period=14
):

    series = pd.to_numeric(
        series,
        errors="coerce"
    )

    delta = series.diff()

    gain = delta.clip(
        lower=0
    )

    loss = -delta.clip(
        upper=0
    )


    average_gain = gain.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()


    average_loss = loss.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()


    relative_strength = (
        average_gain /
        average_loss.replace(
            0,
            np.nan
        )
    )


    rsi = 100 - (
        100 /
        (
            1 +
            relative_strength
        )
    )


    return rsi


# =====================================================================
# TECHNICAL FEATURES
# =====================================================================

def calculate_technical_features(df):

    df = df.copy()


    df["Close"] = pd.to_numeric(
        df["Close"],
        errors="coerce"
    )


    # -------------------------------------------------------------
    # Return 1 day
    # -------------------------------------------------------------

    df["Return_1D"] = (
        df["Close"].pct_change()
    )


    # -------------------------------------------------------------
    # Return 5 days
    # -------------------------------------------------------------

    df["Return_5D"] = (
        df["Close"].pct_change(5)
    )


    # -------------------------------------------------------------
    # RSI
    # -------------------------------------------------------------

    df["RSI_14"] = calculate_rsi(
        df["Close"],
        14
    )


    # -------------------------------------------------------------
    # MACD
    # -------------------------------------------------------------

    ema_12 = (
        df["Close"]
        .ewm(
            span=12,
            adjust=False
        )
        .mean()
    )


    ema_26 = (
        df["Close"]
        .ewm(
            span=26,
            adjust=False
        )
        .mean()
    )


    df["MACD"] = (
        ema_12 - ema_26
    )


    return df


# =====================================================================
# SENTIMENT
# =====================================================================

def get_sentiment(text):

    positive_words = {

        "beat",
        "beats",
        "growth",
        "growing",
        "profit",
        "profits",
        "surge",
        "surges",
        "surged",
        "gain",
        "gains",
        "gained",
        "positive",
        "strong",
        "stronger",
        "record",
        "upgrade",
        "upgraded",
        "bullish",
        "rise",
        "rises",
        "rose",
        "success",
        "successful",
        "revenue",
        "innovation",
        "breakthrough",
        "outperform",
        "outperformed",
        "optimistic",
        "expansion",
        "expand",

    }


    negative_words = {

        "loss",
        "losses",
        "decline",
        "declines",
        "declined",
        "fall",
        "falls",
        "fell",
        "drop",
        "drops",
        "dropped",
        "negative",
        "weak",
        "weaker",
        "downgrade",
        "downgraded",
        "bearish",
        "risk",
        "risks",
        "lawsuit",
        "investigation",
        "fine",
        "fines",
        "fraud",
        "warning",
        "warns",
        "recession",
        "layoffs",
        "layoff",
        "crisis",
        "debt",
        "miss",
        "missed",
        "underperform",
        "underperformed",
        "pessimistic",
        "cut",
        "cuts",

    }


    words = re.findall(
        r"\b[a-zA-Z]+\b",
        str(text).lower()
    )


    if not words:

        return 0.0


    positive_count = sum(
        word in positive_words
        for word in words
    )


    negative_count = sum(
        word in negative_words
        for word in words
    )


    score = (
        positive_count -
        negative_count
    ) / max(
        len(words),
        1
    )


    return float(
        score * 100
    )


# =====================================================================
# NEWS AGGREGATION
# =====================================================================

def aggregate_news(news_df):

    if (
        news_df is None
        or
        news_df.empty
    ):

        return pd.DataFrame({

            "Date":
                pd.Series(
                    dtype="datetime64[ns]"
                ),

            "News_Sentiment":
                pd.Series(
                    dtype="float64"
                ),

            "News_Volume":
                pd.Series(
                    dtype="float64"
                ),

        })


    news_df = news_df.copy()


    news_df["Date"] = pd.to_datetime(
        news_df["Date"],
        errors="coerce"
    ).dt.normalize()


    news_df = news_df.dropna(
        subset=["Date"]
    )


    if "Sentiment" not in news_df.columns:

        news_df["Sentiment"] = (
            news_df["Title"]
            .apply(get_sentiment)
        )


    news_df["Sentiment"] = pd.to_numeric(
        news_df["Sentiment"],
        errors="coerce"
    )


    news_df["Sentiment"] = (
        news_df["Sentiment"]
        .fillna(0.0)
    )


    if "Title" not in news_df.columns:

        news_df["Title"] = ""


    daily_news = (

        news_df

        .groupby(
            "Date",
            as_index=False
        )

        .agg({

            "Sentiment": "mean",

            "Title": "count",

        })

    )


    daily_news = daily_news.rename(
        columns={

            "Sentiment":
                "News_Sentiment",

            "Title":
                "News_Volume",

        }
    )


    daily_news["News_Sentiment"] = pd.to_numeric(
        daily_news["News_Sentiment"],
        errors="coerce"
    )


    daily_news["News_Volume"] = pd.to_numeric(
        daily_news["News_Volume"],
        errors="coerce"
    )


    daily_news["News_Sentiment"] = (
        daily_news["News_Sentiment"]
        .fillna(0.0)
        .astype(float)
    )


    daily_news["News_Volume"] = (
        daily_news["News_Volume"]
        .fillna(0.0)
        .astype(float)
    )


    return daily_news


# =====================================================================
# WEATHER FEATURES
# =====================================================================

def calculate_weather_features(
    weather_df
):

    if (
        weather_df is None
        or
        weather_df.empty
    ):

        return pd.DataFrame()


    weather_df = weather_df.copy()


    weather_df["Date"] = pd.to_datetime(
        weather_df["Date"],
        errors="coerce"
    ).dt.normalize()


    numeric_columns = [

        "Weather_Temperature",

        "Weather_Precipitation",

        "Weather_Wind",

        "Weather_Humidity",

    ]


    for column in numeric_columns:

        if column in weather_df.columns:

            weather_df[column] = pd.to_numeric(
                weather_df[column],
                errors="coerce"
            )


    # -------------------------------------------------------------
    # Extreme weather
    #
    # Shift(1) prevents the current day's value from being used
    # to calculate the threshold.
    # -------------------------------------------------------------

    precipitation_threshold = (

        weather_df[
            "Weather_Precipitation"
        ]

        .shift(1)

        .rolling(
            30,
            min_periods=10
        )

        .quantile(0.90)

    )


    wind_threshold = (

        weather_df[
            "Weather_Wind"
        ]

        .shift(1)

        .rolling(
            30,
            min_periods=10
        )

        .quantile(0.90)

    )


    weather_df[
        "Extreme_Weather"
    ] = (

        (

            weather_df[
                "Weather_Precipitation"
            ]

            >

            precipitation_threshold

        )

        |

        (

            weather_df[
                "Weather_Wind"
            ]

            >

            wind_threshold

        )

    ).astype(float)


    # -------------------------------------------------------------
    # Temperature anomaly
    # -------------------------------------------------------------

    historical_temperature_mean = (

        weather_df[
            "Weather_Temperature"
        ]

        .shift(1)

        .expanding(
            min_periods=30
        )

        .mean()

    )


    weather_df[
        "Temperature_Anomaly"
    ] = (

        weather_df[
            "Weather_Temperature"
        ]

        -

        historical_temperature_mean

    )


    return weather_df


# =====================================================================
# TARGET
# =====================================================================

def create_target(df):

    df = df.copy()


    df["Future_Close"] = (
        df["Close"]
        .shift(-FUTURE_DAYS)
    )


    df["Future_Return"] = (
        df["Future_Close"]
        /
        df["Close"]
        - 1
    )


    df["Target"] = (
        df["Future_Return"]
        >
        TARGET_RETURN
    ).astype(int)


    return df


# =====================================================================
# PREPARE ONE STOCK
# =====================================================================

def prepare_stock_data(
    price_df,
    news_df,
    weather_df,
    symbol
):

    print()
    print("-" * 80)
    print(
        f"PREPROCESSING -> {symbol}"
    )
    print("-" * 80)


    df = price_df.copy()


    # -------------------------------------------------------------
    # Date
    # -------------------------------------------------------------

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    ).dt.normalize()


    df = df.dropna(
        subset=["Date"]
    )


    df = df.sort_values(
        "Date"
    ).reset_index(
        drop=True
    )


    # -------------------------------------------------------------
    # Technical indicators
    # -------------------------------------------------------------

    df = calculate_technical_features(
        df
    )


    # -------------------------------------------------------------
    # News
    # -------------------------------------------------------------

    daily_news = aggregate_news(
        news_df
    )


    df = df.merge(
        daily_news,
        on="Date",
        how="left"
    )


    df = force_numeric(
        df,
        [
            "News_Sentiment",
            "News_Volume",
        ]
    )


    df["News_Sentiment"] = (
        df["News_Sentiment"]
        .fillna(0.0)
    )


    df["News_Volume"] = (
        df["News_Volume"]
        .fillna(0.0)
    )


    # -------------------------------------------------------------
    # Weather
    # -------------------------------------------------------------

    weather_df = calculate_weather_features(
        weather_df
    )


    weather_feature_columns = [

        "Weather_Temperature",

        "Weather_Precipitation",

        "Weather_Wind",

        "Weather_Humidity",

        "Extreme_Weather",

        "Temperature_Anomaly",

    ]


    if (
        weather_df is not None
        and
        not weather_df.empty
    ):

        available_columns = [

            "Date"

        ] + [

            column

            for column in weather_feature_columns

            if column in weather_df.columns

        ]


        weather_merge = weather_df[
            available_columns
        ].copy()


        weather_merge["Date"] = pd.to_datetime(
            weather_merge["Date"],
            errors="coerce"
        ).dt.normalize()


        weather_numeric = [

            column

            for column in available_columns

            if column != "Date"

        ]


        weather_merge = force_numeric(
            weather_merge,
            weather_numeric
        )


        weather_merge = weather_merge.drop_duplicates(
            subset=["Date"],
            keep="last"
        )


        df = df.merge(
            weather_merge,
            on="Date",
            how="left"
        )


    # -------------------------------------------------------------
    # Missing weather columns
    # -------------------------------------------------------------

    for column in weather_feature_columns:

        if column not in df.columns:

            df[column] = np.nan


    df = force_numeric(
        df,
        weather_feature_columns
    )


    # -------------------------------------------------------------
    # INFORMATION LAG
    #
    # News and weather from Date T are shifted to Date T+1.
    #
    # Therefore the model does not directly use information from
    # the same trading day.
    # -------------------------------------------------------------

    information_features = [

        "News_Sentiment",

        "News_Volume",

        "Weather_Temperature",

        "Weather_Precipitation",

        "Weather_Wind",

        "Weather_Humidity",

        "Extreme_Weather",

        "Temperature_Anomaly",

    ]


    for column in information_features:

        df[column] = (
            df[column]
            .shift(
                INFORMATION_LAG_DAYS
            )
        )


    # -------------------------------------------------------------
    # Target
    # -------------------------------------------------------------

    df = create_target(
        df
    )


    # -------------------------------------------------------------
    # Final numeric conversion
    # -------------------------------------------------------------

    df = force_numeric(
        df,
        FEATURES
    )


    df[FEATURES] = (
        df[FEATURES]
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
    )


    df["Target"] = pd.to_numeric(
        df["Target"],
        errors="coerce"
    )


    df["Future_Return"] = pd.to_numeric(
        df["Future_Return"],
        errors="coerce"
    )


    # -------------------------------------------------------------
    # Drop invalid rows
    # -------------------------------------------------------------

    before = len(df)


    df = df.dropna(
        subset=
        FEATURES
        +
        [
            "Target",
            "Future_Return",
        ]
    )


    after = len(df)


    # -------------------------------------------------------------
    # Float32
    # -------------------------------------------------------------

    for feature in FEATURES:

        df[feature] = (
            df[feature]
            .astype(np.float32)
        )


    df["Target"] = (
        df["Target"]
        .astype(int)
    )


    df["Symbol"] = symbol


    print(
        f"Rows before cleaning: {before:,}"
    )

    print(
        f"Rows after cleaning : {after:,}"
    )


    return df


# =====================================================================
# XGBOOST
# =====================================================================

def create_model():

    return XGBClassifier(

        objective="binary:logistic",

        n_estimators=500,

        max_depth=4,

        learning_rate=0.03,

        min_child_weight=5,

        subsample=0.80,

        colsample_bytree=0.80,

        gamma=0.10,

        reg_alpha=0.10,

        reg_lambda=2.0,

        random_state=RANDOM_STATE,

        eval_metric="logloss",

        tree_method="hist",

        n_jobs=-1,

        enable_categorical=False,

    )


# =====================================================================
# MAIN
# =====================================================================

def main():

    print()
    print("=" * 80)
    print("PART 2 - PREPROCESSING + TRAINING")
    print("=" * 80)


    all_prepared_data = []


    # ================================================================
    # PREPROCESS ALL STOCKS
    # ================================================================

    for symbol in STOCKS:

        price_file = os.path.join(
            DATA_DIR,
            f"{symbol}.csv"
        )


        news_file = os.path.join(
            NEWS_DIR,
            f"{symbol}_news.csv"
        )


        weather_file = os.path.join(
            WEATHER_DIR,
            f"{symbol}_weather.csv"
        )


        # -------------------------------------------------------------
        # Price
        # -------------------------------------------------------------

        if not os.path.exists(
            price_file
        ):

            print(
                f"WARNING: Missing {price_file}"
            )

            continue


        price_df = pd.read_csv(
            price_file
        )


        # -------------------------------------------------------------
        # News
        # -------------------------------------------------------------

        if os.path.exists(
            news_file
        ):

            news_df = pd.read_csv(
                news_file
            )

        else:

            news_df = pd.DataFrame()


        # -------------------------------------------------------------
        # Weather
        # -------------------------------------------------------------

        if os.path.exists(
            weather_file
        ):

            weather_df = pd.read_csv(
                weather_file
            )

        else:

            weather_df = pd.DataFrame()


        # -------------------------------------------------------------
        # Prepare
        # -------------------------------------------------------------

        prepared_df = prepare_stock_data(

            price_df,

            news_df,

            weather_df,

            symbol

        )


        if not prepared_df.empty:

            all_prepared_data.append(
                prepared_df
            )


    if not all_prepared_data:

        raise RuntimeError(
            "No prepared training data."
        )


    # ================================================================
    # COMBINE
    # ================================================================

    combined_df = pd.concat(
        all_prepared_data,
        ignore_index=True
    )


    combined_df = combined_df.sort_values(
        [
            "Symbol",
            "Date",
        ]
    ).reset_index(
        drop=True
    )


    # ================================================================
    # FINAL CLEANING
    # ================================================================

    combined_df = force_numeric(
        combined_df,
        FEATURES
    )


    combined_df[FEATURES] = (
        combined_df[FEATURES]
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
    )


    combined_df = combined_df.dropna(
        subset=
        FEATURES
        +
        [
            "Target",
            "Future_Return",
        ]
    )


    combined_df["Target"] = (
        combined_df["Target"]
        .astype(int)
    )


    # ================================================================
    # SAVE PROCESSED DATA
    # ================================================================

    combined_df.to_csv(
        COMBINED_DATA_FILE,
        index=False
    )


    print()
    print(
        f"Processed dataset saved:"
    )

    print(
        COMBINED_DATA_FILE
    )


    print(
        f"Total rows: {len(combined_df):,}"
    )


    # ================================================================
    # TRAIN EACH STOCK
    # ================================================================

    trained_models = {}

    feature_importance_rows = []

    training_rows = []

    testing_rows = []


    for symbol in STOCKS:

        print()
        print("=" * 80)
        print(
            f"TRAINING MODEL -> {symbol}"
        )
        print("=" * 80)


        stock_df = combined_df[
            combined_df["Symbol"] == symbol
        ].copy()


        if stock_df.empty:

            print(
                "No data. Skipping."
            )

            continue


        stock_df = stock_df.sort_values(
            "Date"
        ).reset_index(
            drop=True
        )


        if len(stock_df) < 250:

            print(
                f"Only {len(stock_df)} rows."
            )

            print(
                "Skipping."
            )

            continue


        # -------------------------------------------------------------
        # Chronological split
        # -------------------------------------------------------------

        split_index = int(
            len(stock_df)
            *
            TRAIN_RATIO
        )


        train_df = stock_df.iloc[
            :split_index
        ].copy()


        test_df = stock_df.iloc[
            split_index:
        ].copy()


        print(
            f"Total: {len(stock_df):,}"
        )

        print(
            f"Train: {len(train_df):,}"
        )

        print(
            f"Test : {len(test_df):,}"
        )


        print(
            f"Train: "
            f"{train_df['Date'].min().date()} -> "
            f"{train_df['Date'].max().date()}"
        )


        print(
            f"Test : "
            f"{test_df['Date'].min().date()} -> "
            f"{test_df['Date'].max().date()}"
        )


        # -------------------------------------------------------------
        # X / y
        # -------------------------------------------------------------

        X_train = train_df[
            FEATURES
        ].copy()


        y_train = train_df[
            "Target"
        ].astype(int)


        X_test = test_df[
            FEATURES
        ].copy()


        y_test = test_df[
            "Target"
        ].astype(int)


        # -------------------------------------------------------------
        # Numeric
        # -------------------------------------------------------------

        X_train = force_numeric(
            X_train,
            FEATURES
        )


        X_test = force_numeric(
            X_test,
            FEATURES
        )


        X_train = X_train.replace(
            [np.inf, -np.inf],
            np.nan
        )


        X_test = X_test.replace(
            [np.inf, -np.inf],
            np.nan
        )


        # -------------------------------------------------------------
        # Valid rows
        # -------------------------------------------------------------

        train_valid = X_train.notna().all(
            axis=1
        )


        test_valid = X_test.notna().all(
            axis=1
        )


        X_train = X_train.loc[
            train_valid
        ].copy()


        y_train = y_train.loc[
            train_valid
        ].copy()


        X_test = X_test.loc[
            test_valid
        ].copy()


        y_test = y_test.loc[
            test_valid
        ].copy()


        train_df = train_df.loc[
            train_valid
        ].copy()


        test_df = test_df.loc[
            test_valid
        ].copy()


        # -------------------------------------------------------------
        # float32
        # -------------------------------------------------------------

        for feature in FEATURES:

            X_train[feature] = (
                X_train[feature]
                .astype(np.float32)
            )


            X_test[feature] = (
                X_test[feature]
                .astype(np.float32)
            )


        # -------------------------------------------------------------
        # Class check
        # -------------------------------------------------------------

        train_classes = np.unique(
            y_train
        )


        if len(train_classes) < 2:

            print(
                "Only one class in training."
            )

            print(
                "Skipping."
            )

            continue


        print()
        print(
            f"Train UP: "
            f"{y_train.mean() * 100:.2f}%"
        )


        print(
            f"Test UP: "
            f"{y_test.mean() * 100:.2f}%"
        )


        # ============================================================
        # SAVE EXACT TRAIN / TEST ROWS
        # ============================================================

        training_rows.append(
            train_df
        )


        testing_rows.append(
            test_df
        )


        # ============================================================
        # MODEL
        # ============================================================

        model = create_model()


        sample_weights = compute_sample_weight(
            class_weight="balanced",
            y=y_train
        )


        print()
        print(
            "Training XGBoost..."
        )


        model.fit(

            X_train,

            y_train,

            sample_weight=sample_weights,

            verbose=False,

        )


        print(
            "Training complete."
        )


        trained_models[symbol] = model


        # ============================================================
        # FEATURE IMPORTANCE
        # ============================================================

        importances = (
            model.feature_importances_
        )


        for feature, importance in zip(
            FEATURES,
            importances
        ):

            feature_importance_rows.append({

                "Symbol":
                    symbol,

                "Feature":
                    feature,

                "Importance":
                    float(
                        importance
                    ),

            })


    # ================================================================
    # CHECK
    # ================================================================

    if not trained_models:

        raise RuntimeError(
            "No models were successfully trained."
        )


    # ================================================================
    # SAVE TRAIN / TEST DATA
    # ================================================================

    training_data_df = pd.concat(
        training_rows,
        ignore_index=True
    )


    testing_data_df = pd.concat(
        testing_rows,
        ignore_index=True
    )


    training_data_df.to_csv(
        TRAINING_DATA_FILE,
        index=False
    )


    testing_data_df.to_csv(
        TESTING_DATA_FILE,
        index=False
    )


    print()
    print(
        f"Training dataset saved:"
    )

    print(
        TRAINING_DATA_FILE
    )


    print(
        f"Testing dataset saved:"
    )

    print(
        TESTING_DATA_FILE
    )


    # ================================================================
    # FEATURE IMPORTANCE
    # ================================================================

    feature_importance_df = pd.DataFrame(
        feature_importance_rows
    )


    feature_importance_df.to_csv(
        FEATURE_IMPORTANCE_FILE,
        index=False
    )


    # ================================================================
    # MODEL PACKAGE
    # ================================================================

    model_package = {

        "models":
            trained_models,

        "features":
            FEATURES,

        "stocks":
            list(
                trained_models.keys()
            ),

        "target_column":
            "Target",

        "target_names": {

            0: "DOWN",
            1: "UP",

        },

        "future_days":
            FUTURE_DAYS,

        "target_threshold":
            TARGET_RETURN,

        "target_definition":
            (
                f"Future {FUTURE_DAYS}-day "
                f"return > "
                f"{TARGET_RETURN * 100:.2f}%"
            ),

        "train_ratio":
            TRAIN_RATIO,

        "information_lag_days":
            INFORMATION_LAG_DAYS,

        "random_state":
            RANDOM_STATE,

        "price_source":
            "Yahoo Finance",

        "news_source":
            "GDELT",

        "weather_source":
            "Open-Meteo",

        "model_type":
            "XGBClassifier",

        "feature_dtypes":
            {
                feature: "float32"
                for feature in FEATURES
            },

        "created_at":
            datetime.now().isoformat(),

    }


    with open(
        MODEL_FILE,
        "wb"
    ) as file:

        pickle.dump(
            model_package,
            file
        )


    print()
    print(
        f"Model saved:"
    )

    print(
        MODEL_FILE
    )


    # ================================================================
    # METADATA
    # ================================================================

    metadata = {

        "model_file":
            MODEL_FILE,

        "stocks":
            list(
                trained_models.keys()
            ),

        "features":
            FEATURES,

        "target": {

            "name":
                "Target",

            "DOWN":
                0,

            "UP":
                1,

            "future_days":
                FUTURE_DAYS,

            "threshold":
                TARGET_RETURN,

        },

        "information_lag_days":
            INFORMATION_LAG_DAYS,

        "training": {

            "train_ratio":
                TRAIN_RATIO,

            "random_state":
                RANDOM_STATE,

        },

        "model_parameters": {

            "objective":
                "binary:logistic",

            "n_estimators":
                500,

            "max_depth":
                4,

            "learning_rate":
                0.03,

            "min_child_weight":
                5,

            "subsample":
                0.80,

            "colsample_bytree":
                0.80,

            "gamma":
                0.10,

            "reg_alpha":
                0.10,

            "reg_lambda":
                2.0,

            "eval_metric":
                "logloss",

            "tree_method":
                "hist",

        },

        "created_at":
            datetime.now().isoformat(),

    }


    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )


    # ================================================================
    # FINAL
    # ================================================================

    print()
    print("=" * 80)
    print("PART 2 COMPLETE")
    print("=" * 80)

    print()

    print(
        "Successfully trained:"
    )


    for symbol in trained_models:

        print(
            f"   [OK] {symbol}"
        )


    print()

    print(
        f"[OK] {COMBINED_DATA_FILE}"
    )

    print(
        f"[OK] {TRAINING_DATA_FILE}"
    )

    print(
        f"[OK] {TESTING_DATA_FILE}"
    )

    print(
        f"[OK] {FEATURE_IMPORTANCE_FILE}"
    )

    print(
        f"[OK] {MODEL_FILE}"
    )

    print(
        f"[OK] {METADATA_FILE}"
    )

    print()


if __name__ == "__main__":
    main()