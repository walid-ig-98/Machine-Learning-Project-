"""
preparation.py
Data preparation functions for the hotel booking cancellation project.

The same functions are used in the notebook (training) and in app.py (API),
so a new booking is prepared exactly like the training data.
"""

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PowerTransformer


# Columns known only after the booking (data leakage): never used
LEAKAGE_COLS = [
    "reservation_status",
    "reservation_status_date",
    "assigned_room_type",
    "booking_changes",
    "days_in_waiting_list",
]

# Strongly skewed numerical variables -> Yeo-Johnson
SKEWED_COLS = ["lead_time", "adr", "total_price", "total_nights",
               "stays_in_weekend_nights", "stays_in_week_nights"]

# Other numerical variables -> standardisation
NUMERIC_COLS = ["arrival_date_month", "arrival_date_week_number",
                "arrival_date_day_of_month", "adults", "children",
                "babies", "total_guests", "is_family",
                "is_repeated_guest", "previous_cancellations",
                "previous_bookings_not_canceled",
                "required_car_parking_spaces",
                "total_of_special_requests", "has_agent", "has_company"]

# Categorical variables -> one-hot encoding
CATEGORICAL_COLS = ["hotel", "meal", "country", "market_segment",
                    "distribution_channel", "reserved_room_type",
                    "deposit_type", "customer_type", "lead_time_band"]

# All the variables given to the model
FEATURES = SKEWED_COLS + NUMERIC_COLS + CATEGORICAL_COLS


def clean_data(df):
    """Fixed rules (they learn nothing from the data: no leakage)."""
    df = df.copy()

    # agent and company: empty = no agent / no company
    df["has_agent"] = df["agent"].notna().astype(int)
    df["has_company"] = df["company"].notna().astype(int)
    df = df.drop(columns=["agent", "company"])

    # "Undefined" and "SC" mean the same thing: no meal package
    df["meal"] = df["meal"].replace("Undefined", "SC")

    # Month name -> month number
    months = {"January": 1, "February": 2, "March": 3, "April": 4,
              "May": 5, "June": 6, "July": 7, "August": 8,
              "September": 9, "October": 10, "November": 11, "December": 12}
    df["arrival_date_month"] = df["arrival_date_month"].map(months)

    return df


def create_features(df):
    """New variables with a business meaning."""
    df = df.copy()

    # Total number of nights
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]

    # Total number of guests
    df["total_guests"] = df["adults"] + df["children"].fillna(0) + df["babies"]

    # Total price of the stay (revenue lost if the booking is cancelled)
    df["total_price"] = df["adr"] * df["total_nights"]

    # Family = at least one child or baby
    df["is_family"] = ((df["children"].fillna(0) + df["babies"]) > 0).astype(int)

    # Booking horizon split into bands
    df["lead_time_band"] = pd.cut(
        df["lead_time"],
        bins=[-1, 7, 30, 90, 180, 10000],
        labels=["<1 week", "1-4 weeks", "1-3 months", "3-6 months", ">6 months"],
    ).astype(str)

    return df


def build_preprocessor():
    """Everything that learns from the data, to put inside a Pipeline."""
    skewed_branch = Pipeline([
        ("imputation", SimpleImputer(strategy="constant", fill_value=0)),
        ("yeo_johnson", PowerTransformer(method="yeo-johnson")),
    ])

    numeric_branch = Pipeline([
        ("imputation", SimpleImputer(strategy="constant", fill_value=0)),
        ("scaling", StandardScaler()),
    ])

    categorical_branch = Pipeline([
        ("imputation", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("one_hot", OneHotEncoder(min_frequency=100,
                                  handle_unknown="infrequent_if_exist",
                                  sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("skew", skewed_branch, SKEWED_COLS),
        ("num", numeric_branch, NUMERIC_COLS),
        ("cat", categorical_branch, CATEGORICAL_COLS),
    ])

    return preprocessor


def prepare(df):
    """Apply the fixed rules and return the model inputs (X)."""
    df = create_features(clean_data(df))
    X = df[FEATURES].copy()

    # Numbers as decimals, as in the training data
    # (a JSON booking may send 0 instead of 0.0)
    numeric = SKEWED_COLS + NUMERIC_COLS
    X[numeric] = X[numeric].astype(float)
    return X
