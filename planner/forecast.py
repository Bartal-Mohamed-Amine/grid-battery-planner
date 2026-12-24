"""Demand for the next 24 hours, issued every hour, using only what is known then."""
import holidays
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

AHEAD = 48  # half hours


def calendar(utc):
    """How people live: legal time, weekday, holidays, Ramadan."""
    # The meter clock never moves, but people follow legal time, which changed four
    # times in 2017: summer time was suspended during Ramadan.
    legal = pd.DatetimeIndex(utc).tz_localize('UTC').tz_convert('Africa/Casablanca')
    days_off = holidays.country_holidays('MA', years=range(legal.year.min(), legal.year.max() + 1))
    date = pd.Series(legal.date)
    return pd.DataFrame({
        'hour': legal.hour + legal.minute / 60,
        'weekday': legal.weekday,
        'day_off': date.isin(set(days_off)).to_numpy(),
        'ramadan': ((date >= pd.Timestamp('2017-05-27').date()) & (date <= pd.Timestamp('2017-06-25').date())).to_numpy(),
    })


def features(load, temperature, utc, issues):
    """One row per issue time and horizon. `issues` are positions; data before them is known."""
    issue = np.repeat(np.asarray(issues), AHEAD)
    ahead = np.tile(np.arange(AHEAD), len(issues))
    target = issue + ahead
    # Positions after the end of the data only exist for the last day: the calendar still knows them
    span = pd.date_range(utc[0], periods=len(utc) + AHEAD, freq='30min')
    known = calendar(span)
    recent = pd.Series(load).rolling
    day, week = recent(48).mean().to_numpy(), recent(336).mean().to_numpy()
    drift = np.asarray(load) - np.concatenate([np.full(48, np.nan), load[:-48]])
    drift_3h = pd.Series(drift).rolling(6).mean().to_numpy()
    yesterday, last_week = load[target - 48], load[target - 336]
    return pd.DataFrame({
        'ahead': ahead,
        'yesterday': yesterday,
        'week_gap': last_week - yesterday,
        'day_vs_week': day[issue - 1] - week[issue - 1],
        'drift': drift[issue - 1],
        'drift_3h': drift_3h[issue - 1],
        'warming': temperature[issue - 1] - temperature[issue - 49],
        'temperature': temperature[target - 48],
        **{c: known[c].to_numpy()[target] for c in known},
        'yesterday_off': known['day_off'].to_numpy()[target - 48],
        'yesterday_weekday': known['weekday'].to_numpy()[target - 48],
        'yesterday_ramadan': known['ramadan'].to_numpy()[target - 48],
    })


def model(seed=0):
    return LGBMRegressor(n_estimators=400, learning_rate=.04, num_leaves=31, min_child_samples=80, subsample=.7, subsample_freq=1,
                         colsample_bytree=.7, objective='l1', random_state=seed, verbose=-1, deterministic=True, force_row_wise=True)


def backtest(table, first='2017-03-01', days=7, make=model):
    """Refit every `days` days with the past only, then forecast that stretch hour by hour.

    Returns the issue positions and one 48-step forecast per issue.
    """
    load, temperature = table['load_mw'].to_numpy(), table['temperature'].to_numpy()
    utc = table.index
    issues, blocks = [], []
    begin = utc.get_loc(pd.Timestamp(first))
    for start in range(begin, len(utc) - AHEAD, days * 48):
        # A training row is allowed only if its whole 24 hours ended before the refit
        past = np.arange(385, start - AHEAD + 1, 2)
        X = features(load, temperature, utc, past)
        y = load[np.repeat(past, AHEAD) + np.tile(np.arange(AHEAD), len(past))]
        fitted = make().fit(X, y - X['yesterday'])
        now = np.arange(start, min(start + days * 48, len(utc) - AHEAD + 1), 2)
        F = features(load, temperature, utc, now)
        issues.append(now)
        blocks.append((fitted.predict(F) + F['yesterday'].to_numpy()).reshape(-1, AHEAD))
    return np.concatenate(issues), np.vstack(blocks)


def naive(load, issues, lag):
    """Same half hour `lag` steps earlier: yesterday (48) or last week (336)."""
    return np.stack([load[i - lag:i - lag + AHEAD] for i in issues])


def truth(load, issues):
    return np.stack([load[i:i + AHEAD] for i in issues])
