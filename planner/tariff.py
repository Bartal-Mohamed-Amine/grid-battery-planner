"""The bill: ONEE's optional tariff for 60 kV clients, in dirhams excluding VAT.

Three prices by time of day, plus a yearly charge on the power subscribed in each
period, plus a penalty each month the client goes above it. Published prices
include 20% VAT, which a company recovers, so it is removed here.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

PEAK, DAY, NIGHT = 0, 1, 2
VAT = 1.20
OVERRUN = 1.5                          # penalty multiplier on the monthly charge
SHARE = np.array([0.4, 0.2, 0.4])      # weight of each subscribed power in the fixed charge
OVER_SHARE = np.array([1.0, 0.6, 0.4]) # weight of each overrun in the penalty


@dataclass(frozen=True)
class Tariff:
    name: str
    fixed: float       # DH per kW per year, VAT included, as published
    energy: tuple      # DH per kWh for peak, day, night, VAT included

    @property
    def per_mw_year(self):
        return self.fixed * 1000 / VAT

    @property
    def per_mwh(self):
        return np.array(self.energy) * 1000 / VAT


OPTIONS = {
    'long use': Tariff('long use', 2379.13, (0.8265, 0.6613, 0.6263)),
    'medium use': Tariff('medium use', 952.76, (1.3561, 0.7988, 0.6263)),
    'short use': Tariff('short use', 475.46, (1.8101, 0.9388, 0.6567)),
}
MEDIUM = OPTIONS['medium use']


def period(utc):
    """Billing period of each half hour. ONEE defines them in GMT, with two seasons."""
    utc = pd.DatetimeIndex(utc)
    winter = (utc.month >= 10) | (utc.month <= 3)
    peak = np.where(winter, (utc.hour >= 17) & (utc.hour < 22), (utc.hour >= 18) & (utc.hour < 23))
    day = np.where(winter, (utc.hour >= 7) & (utc.hour < 17), (utc.hour >= 7) & (utc.hour < 18))
    return np.select([peak, day], [PEAK, DAY], NIGHT)


def monthly_peaks(load, utc):
    """Highest power drawn in each month (rows) and period (columns)."""
    table = pd.Series(np.asarray(load)).groupby([pd.DatetimeIndex(utc).to_period('M').astype(str), period(utc)]).max()
    return table.unstack(fill_value=0).to_numpy()


def best_subscription(peaks, tariff=MEDIUM):
    """Powers to subscribe that make fixed charge plus penalties cheapest.

    They must rise from peak to day to night, so this is a small linear program.
    """
    from scipy.optimize import linprog
    months = len(peaks)
    monthly = tariff.per_mw_year / 12
    cost = np.concatenate([SHARE * monthly * months, np.tile(OVER_SHARE * OVERRUN * monthly, months)])
    rows, limits = [], []
    for m in range(months):
        for p in range(3):
            row = np.zeros(3 + 3 * months)
            row[p] = row[3 + 3 * m + p] = -1
            rows.append(row), limits.append(-peaks[m, p])
    for p in range(2):
        row = np.zeros(3 + 3 * months)
        row[p], row[p + 1] = 1, -1
        rows.append(row), limits.append(0)
    return linprog(cost, A_ub=np.array(rows), b_ub=limits).x[:3]


def bill(load, utc, tariff=MEDIUM, subscribed=None, step=0.5):
    """Energy, fixed charge and penalties in DH. Without `subscribed`, uses the best one."""
    load = np.asarray(load, float)
    peaks = monthly_peaks(load, utc)
    if subscribed is None:
        subscribed = best_subscription(peaks, tariff)
    monthly = tariff.per_mw_year / 12
    parts = {
        'energy': float((load * tariff.per_mwh[period(utc)]).sum() * step),
        'fixed': float(monthly * len(peaks) * SHARE @ subscribed),
        'penalties': float(OVERRUN * monthly * (np.clip(peaks - subscribed, 0, None) @ OVER_SHARE).sum()),
    }
    return {**parts, 'total': sum(parts.values()), 'subscribed': np.asarray(subscribed)}
