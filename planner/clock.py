"""Which time zone is the file in? It does not say, and prices depend on the hour.

The light sensor answers. The middle of the day's light is solar noon, and
astronomy gives solar noon in UTC for any place and date. The difference is the
offset of the clock that wrote the file.
"""
import numpy as np
import pandas as pd

LONGITUDE = -5.37  # Tetouan


def solar_noon_utc(days):
    """Hour of solar noon in UTC (Spencer's equation of time, good to a minute)."""
    b = 2 * np.pi * (days.dayofyear.to_numpy() - 1) / 365
    minutes = 229.18 * (0.000075 + 0.001868 * np.cos(b) - 0.032077 * np.sin(b) - 0.014615 * np.cos(2 * b) - 0.040849 * np.sin(2 * b))
    return 12 - LONGITUDE / 15 - minutes / 60


def measured_noon(light, threshold=5):
    """Middle of each day's light, in the clock of the file."""
    lit = light[light > threshold]
    hour = lit.index.hour + lit.index.minute / 60
    ends = pd.Series(hour, index=lit.index).groupby(lit.index.normalize()).agg(['min', 'max'])
    return ends.mean(axis=1)


def offset_by_month(light):
    noon = measured_noon(light)
    gap = noon - solar_noon_utc(noon.index)
    return gap.groupby(gap.index.month).median()
