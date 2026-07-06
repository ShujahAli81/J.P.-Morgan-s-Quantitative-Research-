import pandas as pd

# ======================================================
# Load Customer Loan Data (CSV)
# ======================================================

FILE_NAME = "loan_Data.csv"

try:
    df = pd.read_csv(FILE_NAME)
except FileNotFoundError:
    print(f"Error: '{FILE_NAME}' not found.")
    exit()

# ======================================================
# Check Required Columns
# ======================================================

required_columns = ["fico_score", "default"]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(
            f"Missing required column: {col}\n"
            f"Available columns are: {list(df.columns)}"
        )

# ======================================================
# Create FICO Buckets
# ======================================================

NUMBER_OF_BUCKETS = 5

df["Bucket"] = pd.qcut(
    df["fico_score"],
    q=NUMBER_OF_BUCKETS,
    duplicates="drop"
)

# ======================================================
# Bucket Statistics
# ======================================================

bucket_summary = (
    df.groupby("Bucket")
      .agg(
          Min_FICO=("fico_score", "min"),
          Max_FICO=("fico_score", "max"),
          Customers=("default", "count"),
          Defaults=("default", "sum"),
          Default_Rate=("default", "mean")
      )
      .reset_index()
)

# ======================================================
# Assign Ratings
# ======================================================

ratings = ["A", "B", "C", "D", "E"]

bucket_summary = bucket_summary.sort_values("Default_Rate")

bucket_summary["Rating"] = ratings[:len(bucket_summary)]

bucket_summary = bucket_summary.sort_values("Min_FICO")

print("\n========== Bucket Summary ==========\n")
print(bucket_summary)

# ======================================================
# Rating Lookup
# ======================================================

rating_table = bucket_summary.to_dict("records")


def fico_to_rating(fico_score):
    """
    Returns credit rating and estimated probability of default.
    """

    for row in rating_table:
        if row["Min_FICO"] <= fico_score <= row["Max_FICO"]:
            return row["Rating"], row["Default_Rate"]

    return "Out of Range", None


# ======================================================
# Example Predictions
# ======================================================

print("\n========== Sample Predictions ==========\n")

sample_scores = [520, 600, 670, 720, 800]

for score in sample_scores:

    rating, pd_estimate = fico_to_rating(score)

    print(
        f"FICO Score: {score}"
        f" --> Rating: {rating}"
        f" | Estimated PD: {pd_estimate:.2%}"
        if pd_estimate is not None
        else f"FICO Score: {score} --> Out of Range"
    )