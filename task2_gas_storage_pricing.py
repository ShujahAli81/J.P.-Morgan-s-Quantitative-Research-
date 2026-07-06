import pandas as pd
import numpy as np
from scipy.interpolate import interp1d


# =====================================================
# Load Price Data
# =====================================================

data = pd.read_csv("Nat_Gas.csv")

data["Dates"] = pd.to_datetime(data["Dates"])

# Convert dates to numeric values
x = data["Dates"].map(pd.Timestamp.toordinal)
y = data["Prices"]

# Linear interpolation function
price_function = interp1d(
    x,
    y,
    kind="linear",
    fill_value="extrapolate"
)


def get_price(date):
    """
    Returns estimated gas price for any date.
    """
    date = pd.to_datetime(date)
    return float(price_function(date.toordinal()))


# =====================================================
# Storage Contract Pricing Function
# =====================================================

def price_storage_contract(
    injection_dates,
    withdrawal_dates,
    injection_rate,
    withdrawal_rate,
    max_storage_volume,
    storage_cost_per_month
):
    """
    Prices a natural gas storage contract.

    Parameters
    ----------
    injection_dates : list
    withdrawal_dates : list
    injection_rate : float
        Units injected each transaction
    withdrawal_rate : float
        Units withdrawn each transaction
    max_storage_volume : float
    storage_cost_per_month : float

    Returns
    -------
    float
        Contract value
    """

    if len(injection_dates) != len(withdrawal_dates):
        raise ValueError("Injection and withdrawal lists must have equal length.")

    total_purchase_cost = 0
    total_sale_revenue = 0
    total_storage_cost = 0

    current_storage = 0

    for inject, withdraw in zip(injection_dates, withdrawal_dates):

        inject = pd.to_datetime(inject)
        withdraw = pd.to_datetime(withdraw)

        if withdraw <= inject:
            raise ValueError("Withdrawal must occur after injection.")

        buy_price = get_price(inject)
        sell_price = get_price(withdraw)

        volume = min(
            injection_rate,
            withdrawal_rate,
            max_storage_volume - current_storage
        )

        current_storage += volume

        purchase_cost = volume * buy_price
        sale_revenue = volume * sell_price

        storage_days = (withdraw - inject).days
        storage_months = storage_days / 30

        storage_cost = (
            storage_months
            * storage_cost_per_month
            * volume
        )

        total_purchase_cost += purchase_cost
        total_sale_revenue += sale_revenue
        total_storage_cost += storage_cost

        current_storage -= volume

    contract_value = (
        total_sale_revenue
        - total_purchase_cost
        - total_storage_cost
    )

    return contract_value


# =====================================================
# Example Test
# =====================================================

injection_dates = [
    "2024-03-01",
    "2024-06-15"
]

withdrawal_dates = [
    "2024-08-01",
    "2024-10-15"
]

value = price_storage_contract(
    injection_dates=injection_dates,
    withdrawal_dates=withdrawal_dates,
    injection_rate=100000,
    withdrawal_rate=100000,
    max_storage_volume=500000,
    storage_cost_per_month=0.08
)

print("=" * 50)
print("Estimated Contract Value")
print(f"${value:,.2f}")
print("=" * 50)