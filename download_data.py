"""
=======================================================================
PART 1 - STOCK MARKET AI
DATA DOWNLOAD
=======================================================================

Downloads:

1. Yahoo Finance stock prices
2. GDELT historical news
3. Open-Meteo historical weather

NO preprocessing
NO feature engineering
NO model training
NO testing

Run:

    python 1_download_data.py
=======================================================================
"""

import os
import re
import time
import warnings

import numpy as np
import pandas as pd
import requests
import yfinance as yf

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

YF_PERIOD = "5y"
YF_INTERVAL = "1d"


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


for directory in [
    DATA_DIR,
    NEWS_DIR,
    WEATHER_DIR,
]:
    os.makedirs(
        directory,
        exist_ok=True
    )


# =====================================================================
# WEATHER LOCATIONS
# =====================================================================

WEATHER_LOCATIONS = {

    "AAPL": {
        "name": "Cupertino",
        "latitude": 37.3230,
        "longitude": -122.0322,
        "timezone": "America/Los_Angeles",
    },

    "AMZN": {
        "name": "Seattle",
        "latitude": 47.6062,
        "longitude": -122.3321,
        "timezone": "America/Los_Angeles",
    },

    "GOOGL": {
        "name": "Mountain View",
        "latitude": 37.3861,
        "longitude": -122.0839,
        "timezone": "America/Los_Angeles",
    },

    "JPM": {
        "name": "New York",
        "latitude": 40.7128,
        "longitude": -74.0060,
        "timezone": "America/New_York",
    },

    "META": {
        "name": "Menlo Park",
        "latitude": 37.4848,
        "longitude": -122.1484,
        "timezone": "America/Los_Angeles",
    },

    "MSFT": {
        "name": "Redmond",
        "latitude": 47.6740,
        "longitude": -122.1215,
        "timezone": "America/Los_Angeles",
    },

    "NFLX": {
        "name": "Los Gatos",
        "latitude": 37.2358,
        "longitude": -121.9624,
        "timezone": "America/Los_Angeles",
    },

    "NVDA": {
        "name": "Santa Clara",
        "latitude": 37.3541,
        "longitude": -121.9552,
        "timezone": "America/Los_Angeles",
    },

    "TSLA": {
        "name": "Austin",
        "latitude": 30.2672,
        "longitude": -97.7431,
        "timezone": "America/Chicago",
    },
}


# =====================================================================
# COMPANY NAMES
# =====================================================================

COMPANY_NAMES = {

    "AAPL": "Apple",
    "AMZN": "Amazon",
    "GOOGL": "Google",
    "JPM": "JPMorgan",
    "META": "Meta",
    "MSFT": "Microsoft",
    "NFLX": "Netflix",
    "NVDA": "Nvidia",
    "TSLA": "Tesla",

}


# =====================================================================
# CLEAN TEXT
# =====================================================================

def clean_text(text):

    if text is None:
        return ""

    text = str(text)

    text = re.sub(
        r"<[^>]+>",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# =====================================================================
# DOWNLOAD YAHOO FINANCE
# =====================================================================

def download_stock_data(symbol):

    print()
    print("=" * 70)
    print(f"YAHOO FINANCE -> {symbol}")
    print("=" * 70)

    try:

        df = yf.download(
            symbol,
            period=YF_PERIOD,
            interval=YF_INTERVAL,
            auto_adjust=True,
            progress=False,
        )

        if df is None or df.empty:

            print(
                f"ERROR: No Yahoo data for {symbol}"
            )

            return None


        # -------------------------------------------------------------
        # Handle MultiIndex
        # -------------------------------------------------------------

        if isinstance(
            df.columns,
            pd.MultiIndex
        ):

            df.columns = (
                df.columns
                .get_level_values(0)
            )


        df = df.reset_index()


        # -------------------------------------------------------------
        # Normalize columns
        # -------------------------------------------------------------

        df.columns = [
            str(column)
            .strip()
            .lower()
            for column in df.columns
        ]


        rename_map = {

            "date": "Date",
            "datetime": "Date",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",

        }


        df = df.rename(
            columns=rename_map
        )


        required_columns = [
            "Date",
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
        ]


        missing = [
            column
            for column in required_columns
            if column not in df.columns
        ]


        if missing:

            print(
                f"ERROR: Missing columns: {missing}"
            )

            return None


        df = df[
            required_columns
        ].copy()


        # -------------------------------------------------------------
        # Date
        # -------------------------------------------------------------

        df["Date"] = pd.to_datetime(
            df["Date"],
            errors="coerce"
        )


        try:

            if df["Date"].dt.tz is not None:

                df["Date"] = (
                    df["Date"]
                    .dt
                    .tz_localize(None)
                )

        except Exception:
            pass


        # -------------------------------------------------------------
        # Numeric
        # -------------------------------------------------------------

        numeric_columns = [
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
        ]


        for column in numeric_columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )


        # -------------------------------------------------------------
        # Clean
        # -------------------------------------------------------------

        df = df.dropna(
            subset=required_columns
        )

        df = df.replace(
            [np.inf, -np.inf],
            np.nan
        )

        df = df.dropna(
            subset=required_columns
        )


        # -------------------------------------------------------------
        # Sort
        # -------------------------------------------------------------

        df = df.sort_values(
            "Date"
        )


        df = df.drop_duplicates(
            subset=["Date"],
            keep="last"
        )


        df["Symbol"] = symbol


        # -------------------------------------------------------------
        # Save
        # -------------------------------------------------------------

        output_file = os.path.join(
            DATA_DIR,
            f"{symbol}.csv"
        )


        df.to_csv(
            output_file,
            index=False
        )


        print(
            f"Rows : {len(df):,}"
        )

        print(
            f"From : {df['Date'].min().date()}"
        )

        print(
            f"To   : {df['Date'].max().date()}"
        )

        print(
            f"Saved: {output_file}"
        )


        return df


    except Exception as error:

        print(
            f"Yahoo error for {symbol}: {error}"
        )

        return None


# =====================================================================
# GDELT NEWS
# =====================================================================

def download_gdelt_news(
    symbol,
    start_date,
    end_date
):

    print()
    print("=" * 70)
    print(f"GDELT NEWS -> {symbol}")
    print("=" * 70)


    company = COMPANY_NAMES.get(
        symbol,
        symbol
    )


    all_articles = []


    current_date = (
        pd.Timestamp(start_date)
        .normalize()
    )


    final_date = (
        pd.Timestamp(end_date)
        .normalize()
    )


    while current_date <= final_date:

        window_end = min(
            current_date + pd.Timedelta(days=30),
            final_date
        )


        start_string = (
            current_date
            .strftime("%Y%m%d%H%M%S")
        )


        end_string = (
            (
                window_end
                + pd.Timedelta(days=1)
            )
            .strftime("%Y%m%d%H%M%S")
        )


        query = (
            f'"{company}" '
            f'OR "{symbol}" '
            f'OR "{company} stock" '
            f'OR "{company} regulation" '
            f'OR "{company} technology" '
            f'OR "{company} AI" '
            f'OR "{company} government" '
            f'OR "{company} policy" '
            f'OR "{company} tariffs"'
        )


        params = {

            "query": query,

            "mode": "ArtList",

            "format": "json",

            "maxrecords": 250,

            "startdatetime":
                start_string,

            "enddatetime":
                end_string,

            "sort":
                "HybridRel",

        }


        url = (
            "https://api.gdeltproject.org/"
            "api/v2/doc/doc"
        )


        try:

            response = requests.get(
                url,
                params=params,
                timeout=30,
                headers={
                    "User-Agent":
                    "StockMarketAI/1.0"
                },
            )


            if response.status_code == 200:

                try:
                    data = response.json()
                except Exception:
                    data = {}


                articles = data.get(
                    "articles",
                    []
                )


                for article in articles:

                    title = clean_text(
                        article.get(
                            "title",
                            ""
                        )
                    )


                    if not title:
                        continue


                    date_string = article.get(
                        "seendate",
                        ""
                    )


                    article_date = pd.to_datetime(
                        date_string,
                        format="%Y%m%dT%H%M%SZ",
                        errors="coerce"
                    )


                    if pd.isna(article_date):
                        continue


                    all_articles.append({

                        "Date":
                            article_date.normalize(),

                        "Symbol":
                            symbol,

                        "Title":
                            title,

                        "Source":
                            article.get(
                                "domain",
                                ""
                            ),

                        "URL":
                            article.get(
                                "url",
                                ""
                            ),

                    })


            else:

                print(
                    f"GDELT HTTP "
                    f"{response.status_code}"
                )


        except Exception as error:

            print(
                f"GDELT error: {error}"
            )


        current_date = (
            window_end
            + pd.Timedelta(days=1)
        )


        time.sleep(0.25)


    # -----------------------------------------------------------------
    # Empty
    # -----------------------------------------------------------------

    if not all_articles:

        print(
            "WARNING: No GDELT news found."
        )

        empty_df = pd.DataFrame({

            "Date":
                pd.Series(
                    dtype="datetime64[ns]"
                ),

            "Symbol":
                pd.Series(
                    dtype="object"
                ),

            "Title":
                pd.Series(
                    dtype="object"
                ),

            "Source":
                pd.Series(
                    dtype="object"
                ),

            "URL":
                pd.Series(
                    dtype="object"
                ),

        })


        output_file = os.path.join(
            NEWS_DIR,
            f"{symbol}_news.csv"
        )


        empty_df.to_csv(
            output_file,
            index=False
        )


        return empty_df


    news_df = pd.DataFrame(
        all_articles
    )


    news_df["Date"] = pd.to_datetime(
        news_df["Date"],
        errors="coerce"
    ).dt.normalize()


    news_df = news_df.dropna(
        subset=["Date"]
    )


    news_df = news_df.drop_duplicates(
        subset=[
            "Date",
            "Title",
            "URL",
        ]
    )


    output_file = os.path.join(
        NEWS_DIR,
        f"{symbol}_news.csv"
    )


    news_df.to_csv(
        output_file,
        index=False
    )


    print(
        f"Articles: {len(news_df):,}"
    )

    print(
        f"Saved: {output_file}"
    )


    return news_df


# =====================================================================
# OPEN-METEO
# =====================================================================

def download_weather_data(
    symbol,
    start_date,
    end_date
):

    print()
    print("=" * 70)
    print(f"OPEN-METEO WEATHER -> {symbol}")
    print("=" * 70)


    if symbol not in WEATHER_LOCATIONS:

        print(
            f"No weather location for {symbol}"
        )

        return pd.DataFrame()


    location = WEATHER_LOCATIONS[
        symbol
    ]


    url = (
        "https://archive-api.open-meteo.com/"
        "v1/archive"
    )


    params = {

        "latitude":
            location["latitude"],

        "longitude":
            location["longitude"],

        "start_date":
            pd.Timestamp(
                start_date
            ).strftime(
                "%Y-%m-%d"
            ),

        "end_date":
            pd.Timestamp(
                end_date
            ).strftime(
                "%Y-%m-%d"
            ),

        "daily":
            ",".join([

                "temperature_2m_mean",

                "temperature_2m_max",

                "temperature_2m_min",

                "precipitation_sum",

                "wind_speed_10m_mean",

                "relative_humidity_2m_mean",

            ]),

        "timezone":
            location["timezone"],

        "temperature_unit":
            "celsius",

        "wind_speed_unit":
            "kmh",

        "precipitation_unit":
            "mm",

    }


    try:

        response = requests.get(
            url,
            params=params,
            timeout=60,
            headers={
                "User-Agent":
                "StockMarketAI/1.0"
            },
        )


        if response.status_code != 200:

            print(
                f"Open-Meteo HTTP "
                f"{response.status_code}"
            )

            return pd.DataFrame()


        data = response.json()


        if "daily" not in data:

            print(
                "ERROR: No daily weather data."
            )

            return pd.DataFrame()


        daily = data["daily"]


        weather_df = pd.DataFrame({

            "Date":
                daily.get(
                    "time",
                    []
                ),

            "Weather_Temperature":
                daily.get(
                    "temperature_2m_mean",
                    []
                ),

            "Weather_Temperature_Max":
                daily.get(
                    "temperature_2m_max",
                    []
                ),

            "Weather_Temperature_Min":
                daily.get(
                    "temperature_2m_min",
                    []
                ),

            "Weather_Precipitation":
                daily.get(
                    "precipitation_sum",
                    []
                ),

            "Weather_Wind":
                daily.get(
                    "wind_speed_10m_mean",
                    []
                ),

            "Weather_Humidity":
                daily.get(
                    "relative_humidity_2m_mean",
                    []
                ),

        })


        weather_df["Date"] = pd.to_datetime(
            weather_df["Date"],
            errors="coerce"
        ).dt.normalize()


        numeric_columns = [

            "Weather_Temperature",

            "Weather_Temperature_Max",

            "Weather_Temperature_Min",

            "Weather_Precipitation",

            "Weather_Wind",

            "Weather_Humidity",

        ]


        for column in numeric_columns:

            weather_df[column] = pd.to_numeric(
                weather_df[column],
                errors="coerce"
            )


        weather_df = weather_df.dropna(
            subset=["Date"]
        )


        weather_df = weather_df.sort_values(
            "Date"
        )


        weather_df["Symbol"] = symbol


        output_file = os.path.join(
            WEATHER_DIR,
            f"{symbol}_weather.csv"
        )


        weather_df.to_csv(
            output_file,
            index=False
        )


        print(
            f"Rows: {len(weather_df):,}"
        )

        print(
            f"Location: {location['name']}"
        )

        print(
            f"Saved: {output_file}"
        )


        return weather_df


    except Exception as error:

        print(
            f"Open-Meteo error: {error}"
        )

        return pd.DataFrame()


# =====================================================================
# MAIN
# =====================================================================

def main():

    print()
    print("=" * 80)
    print("PART 1 - DATA DOWNLOAD")
    print("=" * 80)

    stock_data = {}


    # -----------------------------------------------------------------
    # Yahoo
    # -----------------------------------------------------------------

    for symbol in STOCKS:

        df = download_stock_data(
            symbol
        )

        if df is not None and not df.empty:

            stock_data[symbol] = df


    if not stock_data:

        raise RuntimeError(
            "No Yahoo Finance data downloaded."
        )


    # -----------------------------------------------------------------
    # Overall range
    # -----------------------------------------------------------------

    global_start = min(
        df["Date"].min()
        for df in stock_data.values()
    )


    global_end = max(
        df["Date"].max()
        for df in stock_data.values()
    )


    print()
    print(
        f"Overall period: "
        f"{global_start.date()} -> "
        f"{global_end.date()}"
    )


    # -----------------------------------------------------------------
    # News + Weather
    # -----------------------------------------------------------------

    for symbol in stock_data:

        download_gdelt_news(
            symbol,
            global_start,
            global_end
        )


        download_weather_data(
            symbol,
            global_start,
            global_end
        )


    # -----------------------------------------------------------------
    # Complete
    # -----------------------------------------------------------------

    print()
    print("=" * 80)
    print("PART 1 COMPLETE")
    print("=" * 80)

    print()
    print("Downloaded:")

    for symbol in stock_data:

        print(
            f"   [OK] {symbol}.csv"
        )

        print(
            f"   [OK] news/{symbol}_news.csv"
        )

        print(
            f"   [OK] weather/{symbol}_weather.csv"
        )

    print()


if __name__ == "__main__":
    main()