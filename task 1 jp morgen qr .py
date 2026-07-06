import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# -----------------------------
# Load Data
# -----------------------------
df = pd.read_csv("Nat_Gas.csv")

# Convert Dates
df["Dates"] = pd.to_datetime(df["Dates"])

# Sort data
df = df.sort_values("Dates")

print("\nFirst 5 rows:\n")
print(df.head())

# -----------------------------
# Plot Historical Prices
# -----------------------------
plt.figure(figsize=(12,6))

plt.plot(
    df["Dates"],
    df["Prices"],
    marker="o",
    linewidth=2,
    color="blue"
)

plt.title("Natural Gas Prices")
plt.xlabel("Date")
plt.ylabel("Price")
plt.grid(True)

plt.show()

# -----------------------------
# Build Prediction Model
# -----------------------------
x = df["Dates"].map(pd.Timestamp.toordinal)

y = df["Prices"]

model = interp1d(
    x,
    y,
    kind="linear",
    fill_value="extrapolate"
)

# -----------------------------
# Prediction Function
# -----------------------------
def estimate_price(date):

    date = pd.to_datetime(date)

    return float(model(date.toordinal()))

# -----------------------------
# Example Prediction
# -----------------------------
print("\nPrediction Example")
print("------------------")

price = estimate_price("2025-05-15")

print(f"Estimated Price = {price:.2f}")

# -----------------------------
# Forecast Next 12 Months
# -----------------------------
future_dates = pd.date_range(
    start="2024-10-31",
    periods=12,
    freq="ME"
)

future_prices = model(
    future_dates.map(pd.Timestamp.toordinal)
)

forecast = pd.DataFrame({
    "Date": future_dates,
    "Forecast Price": future_prices
})

print("\nForecast")
print("------------------")

print(forecast)

# -----------------------------
# Plot Forecast
# -----------------------------
plt.figure(figsize=(12,6))

plt.plot(
    df["Dates"],
    df["Prices"],
    marker="o",
    label="Historical"
)

plt.plot(
    future_dates,
    future_prices,
    marker="o",
    linestyle="--",
    label="Forecast"
)

plt.title("Historical + Forecast")

plt.xlabel("Date")

plt.ylabel("Price")

plt.grid(True)

plt.legend()

plt.show()

# -----------------------------
# User Input
# -----------------------------
while True:

    date = input("\nEnter date (YYYY-MM-DD) or exit: ")

    if date.lower() == "exit":
        break

    try:
        print(f"Estimated Price = {estimate_price(date):.2f}")
    except:
        print("Invalid date.")

