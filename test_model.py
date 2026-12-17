"""
=======================================================================
PART 3 - STOCK MARKET AI
MODEL TESTING
=======================================================================

Loads:

    models/stock_news_weather_model.pkl

and:

    data/processed/testing_data.csv

Then evaluates the already-trained models.

IMPORTANT:

This file DOES NOT TRAIN the models.

=======================================================================
"""

import os
import pickle
import warnings

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBClassifier


warnings.filterwarnings("ignore")


# =====================================================================
# FILES
# =====================================================================

MODEL_FILE = os.path.join(
    "models",
    "stock_news_weather_model.pkl"
)


TESTING_DATA_FILE = os.path.join(
    "data",
    "processed",
    "testing_data.csv"
)


RESULTS_DIR = "results"


TEST_RESULTS_FILE = os.path.join(
    RESULTS_DIR,
    "test_results.csv"
)


STOCK_SUMMARY_FILE = os.path.join(
    RESULTS_DIR,
    "stock_test_summary.csv"
)


os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)


# =====================================================================
# LOAD MODEL
# =====================================================================

if not os.path.exists(
    MODEL_FILE
):

    raise FileNotFoundError(
        f"Model not found: {MODEL_FILE}\n"
        "Run 2_preprocess_train.py first."
    )


if not os.path.exists(
    TESTING_DATA_FILE
):

    raise FileNotFoundError(
        f"Testing data not found: "
        f"{TESTING_DATA_FILE}\n"
        "Run 2_preprocess_train.py first."
    )


print()
print("=" * 80)
print("PART 3 - MODEL TESTING")
print("=" * 80)


# =====================================================================
# LOAD
# =====================================================================

with open(
    MODEL_FILE,
    "rb"
) as file:

    model_package = pickle.load(
        file
    )


testing_df = pd.read_csv(
    TESTING_DATA_FILE
)


# =====================================================================
# MODEL INFORMATION
# =====================================================================

models = model_package[
    "models"
]


FEATURES = model_package[
    "features"
]


STOCKS = model_package[
    "stocks"
]


FUTURE_DAYS = model_package.get(
    "future_days",
    5
)


TARGET_THRESHOLD = model_package.get(
    "target_threshold",
    0.01
)


print()
print(
    f"Models loaded : {len(models)}"
)

print(
    f"Test rows     : {len(testing_df):,}"
)

print(
    f"Features      : {len(FEATURES)}"
)

print(
    f"Future days   : {FUTURE_DAYS}"
)

print(
    f"Target >      : "
    f"{TARGET_THRESHOLD * 100:.2f}%"
)


# =====================================================================
# FORCE NUMERIC
# =====================================================================

for feature in FEATURES:

    testing_df[feature] = pd.to_numeric(
        testing_df[feature],
        errors="coerce"
    )


testing_df["Target"] = pd.to_numeric(
    testing_df["Target"],
    errors="coerce"
)


testing_df["Future_Return"] = pd.to_numeric(
    testing_df["Future_Return"],
    errors="coerce"
)


testing_df = testing_df.replace(
    [np.inf, -np.inf],
    np.nan
)


testing_df = testing_df.dropna(
    subset=
    FEATURES
    +
    [
        "Target",
        "Future_Return",
    ]
)


testing_df["Target"] = (
    testing_df["Target"]
    .astype(int)
)


# =====================================================================
# RESULTS
# =====================================================================

all_test_results = []

stock_summaries = []


# =====================================================================
# TEST EACH STOCK
# =====================================================================

for symbol in STOCKS:

    print()
    print("=" * 80)
    print(
        f"TESTING -> {symbol}"
    )
    print("=" * 80)


    if symbol not in models:

        print(
            "No trained model for this stock."
        )

        continue


    stock_df = testing_df[
        testing_df["Symbol"] == symbol
    ].copy()


    if stock_df.empty:

        print(
            "No testing data."
        )

        continue


    stock_df = stock_df.sort_values(
        "Date"
    ).reset_index(
        drop=True
    )


    model = models[
        symbol
    ]


    # -------------------------------------------------------------
    # X / y
    # -------------------------------------------------------------

    X_test = stock_df[
        FEATURES
    ].copy()


    y_test = stock_df[
        "Target"
    ].astype(int)


    # -------------------------------------------------------------
    # float32
    # -------------------------------------------------------------

    for feature in FEATURES:

        X_test[feature] = (
            X_test[feature]
            .astype(np.float32)
        )


    # -------------------------------------------------------------
    # Prediction probability
    # -------------------------------------------------------------

    probabilities = (
        model
        .predict_proba(
            X_test
        )[:, 1]
    )


    # -------------------------------------------------------------
    # Prediction
    # -------------------------------------------------------------

    predictions = (
        probabilities >= 0.50
    ).astype(int)


    # -------------------------------------------------------------
    # Metrics
    # -------------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions
    )


    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )


    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )


    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )


    try:

        roc_auc = roc_auc_score(
            y_test,
            probabilities
        )

    except Exception:

        roc_auc = np.nan


    matrix = confusion_matrix(
        y_test,
        predictions
    )


    # -------------------------------------------------------------
    # Results
    # -------------------------------------------------------------

    print()
    print(
        f"Test rows : {len(stock_df):,}"
    )


    print(
        f"Test date : "
        f"{stock_df['Date'].min()} -> "
        f"{stock_df['Date'].max()}"
    )


    print()
    print(
        f"Actual UP : "
        f"{y_test.mean() * 100:.2f}%"
    )


    print(
        f"Predicted UP : "
        f"{predictions.mean() * 100:.2f}%"
    )


    print()
    print(
        "TEST RESULTS"
    )


    print(
        f"Accuracy  : "
        f"{accuracy * 100:.2f}%"
    )


    print(
        f"Precision : "
        f"{precision * 100:.2f}%"
    )


    print(
        f"Recall    : "
        f"{recall * 100:.2f}%"
    )


    print(
        f"F1        : "
        f"{f1 * 100:.2f}%"
    )


    if pd.notna(roc_auc):

        print(
            f"ROC-AUC   : "
            f"{roc_auc:.4f}"
        )

    else:

        print(
            "ROC-AUC   : N/A"
        )


    print()
    print(
        "Confusion Matrix:"
    )

    print(
        matrix
    )


    # -------------------------------------------------------------
    # Prediction rows
    # -------------------------------------------------------------

    for index in range(
        len(stock_df)
    ):

        row = stock_df.iloc[
            index
        ]


        actual = int(
            row["Target"]
        )


        predicted = int(
            predictions[index]
        )


        probability = float(
            probabilities[index]
        )


        all_test_results.append({

            "Symbol":
                symbol,

            "Date":
                row["Date"],

            "Close":
                float(
                    row["Close"]
                ),

            "Actual_Target":
                actual,

            "Actual_Label":
                "UP"
                if actual == 1
                else
                "DOWN",

            "Actual_Future_Return":
                float(
                    row["Future_Return"]
                ),

            "Predicted_Target":
                predicted,

            "Predicted_Label":
                "UP"
                if predicted == 1
                else
                "DOWN",

            "Prediction_Probability_UP":
                probability,

            "Prediction_Probability_DOWN":
                1.0 - probability,

            "Correct":
                int(
                    actual == predicted
                ),

        })


    # -------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------

    stock_summaries.append({

        "Symbol":
            symbol,

        "Test_Rows":
            len(stock_df),

        "Test_Start":
            stock_df["Date"].min(),

        "Test_End":
            stock_df["Date"].max(),

        "Actual_UP_Percent":
            y_test.mean() * 100,

        "Predicted_UP_Percent":
            predictions.mean() * 100,

        "Accuracy":
            accuracy,

        "Precision":
            precision,

        "Recall":
            recall,

        "F1":
            f1,

        "ROC_AUC":
            roc_auc,

        "True_Down":
            int(matrix[0, 0])
            if matrix.shape == (2, 2)
            else 0,

        "False_Up":
            int(matrix[0, 1])
            if matrix.shape == (2, 2)
            else 0,

        "False_Down":
            int(matrix[1, 0])
            if matrix.shape == (2, 2)
            else 0,

        "True_Up":
            int(matrix[1, 1])
            if matrix.shape == (2, 2)
            else 0,

    })


# =====================================================================
# SAVE RESULTS
# =====================================================================

print()
print("=" * 80)
print("SAVING TEST RESULTS")
print("=" * 80)


if all_test_results:

    test_results_df = pd.DataFrame(
        all_test_results
    )


    test_results_df.to_csv(
        TEST_RESULTS_FILE,
        index=False
    )


    print()
    print(
        f"Detailed test results:"
    )

    print(
        TEST_RESULTS_FILE
    )


if stock_summaries:

    summary_df = pd.DataFrame(
        stock_summaries
    )


    summary_df.to_csv(
        STOCK_SUMMARY_FILE,
        index=False
    )


    print()
    print(
        f"Stock test summary:"
    )

    print(
        STOCK_SUMMARY_FILE
    )


# =====================================================================
# GLOBAL SUMMARY
# =====================================================================

print()
print("=" * 80)
print("FINAL TEST SUMMARY")
print("=" * 80)


if stock_summaries:

    summary_df = pd.DataFrame(
        stock_summaries
    )


    for _, row in summary_df.iterrows():

        print()

        print(
            f"{row['Symbol']}"
        )

        print(
            f"   Accuracy : "
            f"{row['Accuracy'] * 100:.2f}%"
        )

        print(
            f"   Precision: "
            f"{row['Precision'] * 100:.2f}%"
        )

        print(
            f"   Recall   : "
            f"{row['Recall'] * 100:.2f}%"
        )

        print(
            f"   F1       : "
            f"{row['F1'] * 100:.2f}%"
        )

        if pd.notna(
            row["ROC_AUC"]
        ):

            print(
                f"   ROC-AUC  : "
                f"{row['ROC_AUC']:.4f}"
            )


    print()

    print(
        "-" * 80
    )


    print(
        f"Average Accuracy: "
        f"{summary_df['Accuracy'].mean() * 100:.2f}%"
    )


    print(
        f"Average Precision: "
        f"{summary_df['Precision'].mean() * 100:.2f}%"
    )


    print(
        f"Average Recall: "
        f"{summary_df['Recall'].mean() * 100:.2f}%"
    )


    print(
        f"Average F1: "
        f"{summary_df['F1'].mean() * 100:.2f}%"
    )


    print(
        f"Average ROC-AUC: "
        f"{summary_df['ROC_AUC'].mean():.4f}"
    )


# =====================================================================
# COMPLETE
# =====================================================================

print()
print("=" * 80)
print("PART 3 COMPLETE")
print("=" * 80)

print()
print(
    "Model was NOT retrained."
)

print(
    "The saved test dataset was used."
)

print()