"""The battery, and the best way to run it when the future is known."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, diags, hstack, identity, vstack

from .tariff import MEDIUM, OVER_SHARE, OVERRUN, SHARE, period


@dataclass(frozen=True)
class Battery:
    energy: float               # MWh it can hold
    hours: float = 4.0          # hours to empty it at full power
    round_trip: float = 0.86    # share of the energy that comes back

    @property
    def power(self):
        return self.energy / self.hours

    @property
    def one_way(self):
        return self.round_trip ** 0.5


def follow(battery, wanted, load, start=0.0, step=0.5):
    """Run a wish list of powers (MW, positive = discharge) within physical limits.

    Returns the grid load and the energy stored after each step. The battery never
    sends power back to the grid.
    """
    stored, grid, path = start, np.empty(len(load)), np.empty(len(load))
    eta = battery.one_way
    for t, (power, need) in enumerate(zip(wanted, load)):
        if power >= 0:
            power = min(power, battery.power, stored * eta / step, need)
            stored -= power * step / eta
        else:
            power = -min(-power, battery.power, (battery.energy - stored) / (eta * step))
            stored -= power * step * eta
        stored = min(max(stored, 0.0), battery.energy)
        grid[t], path[t] = need - power, stored
    return grid, path


def plan(battery, load, utc, tariff=MEDIUM, start=0.0, end=None, subscribed=None, floor=None, step=0.5):
    """Cheapest schedule for a known load: a linear program solved exactly.

    `subscribed` fixes the contract (otherwise it is chosen too). `floor` holds the
    peaks already reached this month, which cost nothing to reach again.
    Returns power (positive = discharge) and the subscribed powers.
    """
    load = np.asarray(load, float)
    n, eta = len(load), battery.one_way
    slot = period(utc)
    month = pd.factorize(pd.DatetimeIndex(utc).to_period('M'))[0]
    months = month.max() + 1
    monthly = tariff.per_mw_year / 12
    price = tariff.per_mwh[slot] * step

    # Variables: charge, discharge, stored, subscribed (3), overrun (months x 3)
    eye, none = identity(n, format='csr'), csr_matrix((n, n))
    fixed_cost = SHARE * monthly * months if subscribed is None else np.zeros(3)
    cost = np.concatenate([price, -price, np.zeros(n), fixed_cost, np.tile(OVER_SHARE * OVERRUN * monthly, months)])

    # stored[t] = stored[t-1] + charge * eta - discharge / eta
    balance = hstack([-eta * step * eye, step / eta * eye, eye - diags([1.0], [-1], shape=(n, n)), csr_matrix((n, 3 + 3 * months))])
    first = np.zeros(n)
    first[0] = start

    # load + charge - discharge <= subscribed[slot] + overrun[month, slot]
    rows = np.arange(n)
    limit = hstack([eye, -eye, none, -coo_matrix((np.ones(n), (rows, slot)), (n, 3)),
                    -coo_matrix((np.ones(n), (rows, 3 * month + slot)), (n, 3 * months))])
    rising = np.zeros((2, 3 * n + 3 + 3 * months))
    rising[0, 3 * n:3 * n + 2], rising[1, 3 * n + 1:3 * n + 3] = (1, -1), (1, -1)

    contract = [(0, None)] * 3 if subscribed is None else [(s, s) for s in subscribed]
    reached = np.zeros((months, 3))
    if floor is not None:
        reached[0] = np.clip(np.asarray(floor) - subscribed, 0, None)
    bounds = ([(0, battery.power)] * n + [(0, min(battery.power, x)) for x in load] + [(0, battery.energy)] * n
              + contract + [(r, None) for r in reached.ravel()])
    if end is not None:
        bounds[3 * n - 1] = (min(end, battery.energy), battery.energy)

    found = linprog(cost, A_ub=vstack([limit, csr_matrix(rising)]).tocsr(), b_ub=np.concatenate([-load, [0, 0]]),
                    A_eq=balance.tocsr(), b_eq=first, bounds=bounds, method='highs')
    if found.status != 0:
        raise RuntimeError(found.message)
    return found.x[n:2 * n] - found.x[:n], found.x[3 * n:3 * n + 3]
