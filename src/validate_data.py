import pandas as pd
from load_initial_data import df as raw_df
import numpy as np


def test_columns_exist(df: pd.DataFrame):  # ensure all columns present
    for column in raw_df.columns:
        if not (column in df.columns):
            return False
    return True


def test_numeric_columns(df: pd.DataFrame):  # ensure numeric columns only have numbers
    num_cols = [
        "id",
        "years_current_job",
        "number_connections"
    ]
    for column in num_cols:
        df[column] = pd.to_numeric(df[column])
        df[column] = df[column].fillna("")
        if not (
            df[column]
            .apply(
                lambda x: isinstance(x, (int, float, np.number)) or x == "" or x == " "
            )
            .all()
        ):
            return False
    return True


def test_year_rationality(
    df: pd.DataFrame,
):  # ensure rationality in years at current job
    if not (df["years_current_job"].min() >= 0 and df["years_current_job"].max() <= 75):
        return False
    else:
        return True


def run_tests(df):
    return (
        test_columns_exist(df)
        and test_numeric_columns(df)
        and test_year_rationality(df)
    )
