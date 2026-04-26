"""
Feature engineering and cleaning for the Ames housing dataset.
Used in the notebook - keeping it here so it's reusable.
"""

import pandas as pd
import numpy as np


# Many "missing" values actually mean "feature absent" - filling with 'None' or 0 makes more sense
NONE_FILL = [
    "Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    "FireplaceQu", "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "PoolQC", "Fence", "MiscFeature", "MasVnrType",
]

ZERO_FILL = [
    "MasVnrArea", "GarageYrBlt", "GarageArea", "GarageCars",
    "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
    "BsmtFullBath", "BsmtHalfBath",
]

# Quality columns are ordinal - map them to numbers preserving the order
QUAL_MAP = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0, np.nan: 0}
QUAL_COLS = [
    "ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
    "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC",
]


def fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for col in NONE_FILL:
        if col in df.columns:
            df[col] = df[col].fillna("None")

    for col in ZERO_FILL:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # LotFrontage - fill with median by neighborhood (similar houses have similar frontage)
    if "LotFrontage" in df.columns:
        df["LotFrontage"] = df.groupby("Neighborhood")["LotFrontage"].transform(
            lambda x: x.fillna(x.median())
        )

    # remaining numeric NaNs - just fill with median
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # any leftover object NaNs
    obj_cols = df.select_dtypes(include="object").columns
    df[obj_cols] = df[obj_cols].fillna("None")

    return df


def encode_quality(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in QUAL_COLS:
        if col in df.columns:
            df[col] = df[col].map(QUAL_MAP).fillna(0).astype(int)
    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # total square footage - this is the strongest signal in my testing
    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]

    # ages
    df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
    df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
    df["GarageAge"] = df["YrSold"] - df["GarageYrBlt"].replace(0, df["YrSold"])

    # binary flags
    df["HasPool"] = (df["PoolArea"] > 0).astype(int)
    df["Has2ndFloor"] = (df["2ndFlrSF"] > 0).astype(int)
    df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
    df["HasBsmt"] = (df["TotalBsmtSF"] > 0).astype(int)
    df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)

    # total bathrooms (full + 0.5 * half)
    df["TotalBath"] = (
        df["FullBath"] + 0.5 * df["HalfBath"] +
        df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"]
    )

    return df


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Full pipeline - cleaning + feature engineering."""
    df = fill_missing(df)
    df = encode_quality(df)
    df = add_engineered_features(df)
    return df
