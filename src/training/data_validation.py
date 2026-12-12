"""Validation helpers for the AgentWeather training data pipeline."""

import pandas as pd
from src.preprocessing.target_engineering import TARGET_MAPPING


HOUR = pd.Timedelta(hours=1)


def validate_processed_features(
     df: pd.DataFrame,
     expected_city: str = "Karachi",
) -> pd.DataFrame:
     """Validate and sort the single-city hourly Feature Group snapshot."""
     if not isinstance(df, pd.DataFrame):
          raise TypeError("The processed Feature Group must return a pandas DataFrame.")

     if df.empty:
          raise ValueError("The processed Feature Group is empty.")

     required_columns = {
          "city",
          "timestamp",
          *TARGET_MAPPING.values(),
     }
     missing_columns = required_columns - set(df.columns)

     if missing_columns:
          raise ValueError(
               "Processed Feature Group is missing required columns: "
               f"{sorted(missing_columns)}"
          )

     data = df.copy()
     data["timestamp"] = pd.to_datetime(
          data["timestamp"],
          utc=True,
          errors="coerce",
     )

     if data["timestamp"].isna().any():
          invalid_count = int(data["timestamp"].isna().sum())
          raise ValueError(
               f"Found {invalid_count} rows with invalid timestamps."
          )

     if data["city"].isna().any():
          raise ValueError("City contains missing values.")

     cities = data["city"].astype(str).str.strip().unique().tolist()

     if len(cities) != 1:
          raise ValueError(
               "This training pipeline currently expects exactly one city. "
               f"Found: {cities}"
          )

     if cities[0] != expected_city:
          raise ValueError(
               f"Expected city '{expected_city}', but found '{cities[0]}'."
          )

     if data.duplicated(subset=["city", "timestamp"]).any():
          duplicates = int(
               data.duplicated(subset=["city", "timestamp"]).sum()
          )
          raise ValueError(
               f"Found {duplicates} duplicate city/timestamp records."
          )

     data = data.sort_values("timestamp").reset_index(drop=True)

     gaps = data["timestamp"].diff().dropna()
     irregular = gaps.ne(HOUR)

     if irregular.any():
          first_position = irregular[irregular].index[0]
          previous_timestamp = data.loc[first_position - 1, "timestamp"]
          current_timestamp = data.loc[first_position, "timestamp"]
          raise ValueError(
               "The processed Feature Group is not a continuous hourly series. "
               f"Gap found between {previous_timestamp} and {current_timestamp}. "
               "Run the preprocessing pipeline and inspect the missing hour."
          )

     return data


def validate_target_timestamps(
     df: pd.DataFrame,
     horizon_hours: int,
     ) -> None:
     """Ensure every generated label points to exactly t + horizon_hours."""
     if "target_timestamp" not in df.columns:
          raise ValueError("The target dataset has no target_timestamp column.")

     expected = df["timestamp"] + pd.Timedelta(hours=horizon_hours)
     mismatch = df["target_timestamp"].ne(expected)

     if mismatch.any():
          raise ValueError(
               "Target timestamp validation failed: one or more labels do not "
               f"refer to exactly {horizon_hours} hours after their feature timestamp."
          )


def get_numeric_feature_columns(
     df: pd.DataFrame,
     excluded_columns: set[str],
) -> list[str]:
     """Return numeric model input columns, excluding keys and target labels."""
     return [
          column
          for column in df.columns
          if column not in excluded_columns
          and pd.api.types.is_numeric_dtype(df[column])
     ]
