"""Reproduce every number of the study: python run.py (about ten minutes on two cores)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from planner.battery import Battery, follow, plan
from planner.clock import offset_by_month
from planner.control import by_the_clock, replan
from planner.data import half_hours, light
from planner.forecast import AHEAD, backtest, naive, truth
from planner.invest import Assumptions, value
from planner.tariff import OPTIONS, bill, monthly_peaks, period

SIZES = [25, 50, 75, 100, 150, 200]
MARGINS = [0, .01, .02, .03, .04, .05, .06, .08]
MILLION = 1e6

table = half_hours()
load, utc = table['load_mw'].to_numpy(), table.index
out = {'clock': offset_by_month(light()).round(2).tolist()}

# 1. The contract, before any battery
peaks = monthly_peaks(load, utc)
today = bill(load, utc)
cautious = bill(load, utc, subscribed=np.maximum.accumulate(peaks.max(axis=0)))
curve = [(int(p), bill(load, utc, subscribed=np.full(3, float(p)))['total'] / MILLION) for p in range(80, 146, 3)]
out['contract'] = {
    'options': {name: bill(load, utc, t)['total'] / MILLION for name, t in OPTIONS.items()},
    'cautious': cautious['total'] / MILLION, 'best': today['total'] / MILLION, 'level': float(today['subscribed'][0]),
    'peak': float(load.max()), 'curve': curve,
    'parts': {k: today[k] / MILLION for k in ('energy', 'fixed', 'penalties')},
}

# 2. The forecast
issues, model = backtest(table)
real = truth(load, issues)
rivals = {'model': model, 'yesterday': naive(load, issues, 48), 'last week': naive(load, issues, 336)}
error = lambda f, keep=slice(None): float(100 * np.abs(f[keep] - real[keep]).mean() / real[keep].mean())
months = utc.month.to_numpy()[issues]
out['forecast'] = {name: error(f) for name, f in rivals.items()}
out['forecast_by_month'] = {name: [error(f, months == m) for m in range(3, 13)] for name, f in rivals.items() if name != 'last week'}

# 3. Running the battery. Settings are chosen on March to June, then judged on July to December.
span = slice(issues[0], issues[0] + 2 * len(issues))
l, u = load[span], utc[span]
spring = np.asarray(u.month <= 6)


def saved(grid, keep=slice(None)):
    return (bill(l[keep], u[keep])['total'] - bill(grid[keep], u[keep])['total']) / MILLION


def ideal(battery, keep=slice(None)):
    wanted, contract = plan(battery, l[keep], u[keep])
    return (bill(l[keep], u[keep])['total'] - bill(follow(battery, wanted, l[keep])[0], u[keep])['total']) / MILLION, contract


main = Battery(100)
_, contract = ideal(main)
trials = [(name, m) for name in ('model', 'yesterday') for m in MARGINS]
grids = Parallel(n_jobs=-1)(delayed(replan)(main, load, utc, issues, rivals[n], contract, margin=m) for n, m in trials)
chosen, results = {}, {}
for name in ('model', 'yesterday'):
    options = [(saved(g, spring), m, g) for (n, m), g in zip(trials, grids) if n == name]
    _, margin, grid = max(options, key=lambda o: o[0])
    chosen[name], results[name] = margin, grid
    out.setdefault('margins', {})[name] = [(m, saved(g, spring), saved(g, ~spring)) for _, m, g in options]
unguarded = replan(main, load, utc, issues, model, contract, margin=0, guard=False)
results['trusting the forecast'] = unguarded
results['clock rule'] = follow(main, by_the_clock(main, u), l)[0]
best_rest, _ = ideal(main, ~spring)
out['margin'] = chosen
out['control'] = {name: {'rest': saved(g, ~spring), 'share': saved(g, ~spring) / best_rest} for name, g in results.items()}
out['control']['perfect foresight'] = {'rest': best_rest, 'share': 1.0}

# Does the answer depend on the contract level given to the controller?
levels = Parallel(n_jobs=-1)(delayed(replan)(main, load, utc, issues, model, contract * k, margin=chosen['model']) for k in (.9, 1.1))
out['contract_level_test'] = {k: saved(g, ~spring) for k, g in zip(('-10%', '+10%'), levels)}

# What if the clock of the file had been taken for GMT?
wrong, _ = plan(main, load, utc + pd.Timedelta('1h'))
right, _ = plan(main, load, utc)
total = lambda w: (today['total'] - bill(follow(main, w, load)[0], utc)['total']) / MILLION
out['wrong_clock'] = {'saving': total(wrong), 'right': total(right)}

# 4. Which size?
def size(e):
    battery = Battery(e)
    wanted, _ = plan(battery, load, utc)
    year = (today['total'] - bill(follow(battery, wanted, load)[0], utc)['total']) / MILLION
    perfect, c = ideal(battery)
    grid = replan(battery, load, utc, issues, model, c, margin=chosen['model'])
    share = saved(grid) / perfect
    return {'energy': e, 'perfect': year, 'share': share, 'saving': year * share, **value(e, year * share * MILLION)}


out['sizes'] = Parallel(n_jobs=-1)(delayed(size)(e) for e in SIZES)
out['assumptions'] = Assumptions().__dict__

# 5. A few days to look at
grid = results['model']
days = {}
for name, day in {'August peak': '2017-08-01', 'Spring day': '2017-04-12', 'Ramadan': '2017-06-08', 'Winter day': '2017-12-05'}.items():
    at = np.flatnonzero(u.normalize() == pd.Timestamp(day))
    first = np.searchsorted(issues, span.start + at[0])
    days[name] = {'date': day, 'load': l[at].round(1).tolist(), 'grid': grid[at].round(1).tolist(),
                  'forecast': model[first].round(1).tolist(), 'period': period(u[at]).tolist()}
out['days'] = days
Path('docs/results.json').write_text(json.dumps(out, indent=1, default=float))

print(json.dumps({k: v for k, v in out.items() if k not in ('days', 'margins', 'forecast_by_month')}, indent=1, default=float))
