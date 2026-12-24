"""Run the battery for real: plan with a forecast, act for an hour, look again."""
import numpy as np
import pandas as pd

from .battery import follow, plan
from .tariff import MEDIUM, PEAK, NIGHT, period


def by_the_clock(battery, utc):
    """No forecast, no maths: charge at night, empty during peak hours."""
    slot = period(utc)
    return np.select([slot == PEAK, slot == NIGHT], [battery.power, -battery.power], 0.0)


def replan(battery, load, utc, issues, forecasts, subscribed, tariff=MEDIUM, margin=0.0, guard=True):
    """Every hour: solve the next 24 hours with the latest forecast, apply the first hour.

    `margin` inflates the forecast, because missing a peak costs far more than
    keeping a little energy in reserve. `guard` watches the meter: when demand beats
    the forecast, the battery covers what would exceed the peak of the current plan.
    It defends that level and no lower: aiming lower empties the battery too early.
    Returns the grid load over the period.
    """
    utc = pd.DatetimeIndex(utc)
    months, slot = utc.to_period('M'), period(utc)
    grid, stored = [], 0.0
    reached, current = np.zeros(3), None
    for issue, forecast in zip(issues, forecasts):
        if months[issue] != current:
            reached, current = np.zeros(3), months[issue]
        window = slice(issue, issue + len(forecast))
        wanted, _ = plan(battery, forecast * (1 + margin), utc[window], tariff, stored, subscribed=subscribed, floor=reached)
        now = slice(issue, issue + 2)
        power = wanted[:2]
        if guard:
            level = np.maximum(subscribed, reached)
            np.maximum.at(level, slot[window], forecast * (1 + margin) - wanted)
            power = np.maximum(power, load[now] - level[slot[now]])
        drawn, path = follow(battery, power, load[now], stored)
        stored = path[-1]
        grid.append(drawn)
        for value, p in zip(drawn, slot[now]):
            reached[p] = max(reached[p], value)
    return np.concatenate(grid)
