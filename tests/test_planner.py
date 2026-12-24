import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from planner.battery import Battery, follow, plan
from planner.clock import offset_by_month, solar_noon_utc
from planner.control import by_the_clock, replan
from planner.data import half_hours, light
from planner.forecast import AHEAD, features
from planner.invest import Assumptions, value
from planner.tariff import DAY, MEDIUM, NIGHT, PEAK, best_subscription, bill, monthly_peaks, period


@pytest.fixture(scope='module')
def table():
    return half_hours()


def test_the_file_runs_one_hour_ahead_all_year():
    assert offset_by_month(light()).between(0.85, 1.05).all()


def test_solar_noon_matches_the_almanac():
    # Longitude 5.37 W is 21.5 min after Greenwich; the equation of time is +16.4 min on 3 November
    noon = solar_noon_utc(pd.DatetimeIndex(['2017-11-03']))[0]
    assert noon == pytest.approx(12 + (21.5 - 16.4) / 60, abs=1.5 / 60)


def test_clean_data(table):
    assert table.index.is_monotonic_increasing and table.index[0] == pd.Timestamp('2017-01-01')
    assert not table.isna().any().any()


@pytest.mark.parametrize('when, expected', [
    ('2017-01-10 16:30', DAY), ('2017-01-10 17:00', PEAK), ('2017-01-10 22:00', NIGHT),
    ('2017-07-10 17:30', DAY), ('2017-07-10 22:30', PEAK), ('2017-07-10 23:00', NIGHT), ('2017-07-10 06:30', NIGHT),
])
def test_billing_periods(when, expected):
    assert period([pd.Timestamp(when)])[0] == expected


def test_a_flat_load_can_be_billed_by_hand():
    utc = pd.date_range('2017-01-01', '2017-02-01', freq='30min', inclusive='left')
    b = bill(np.full(len(utc), 10.0), utc)
    hours = 31 * np.array([5, 10, 9])
    assert b['energy'] == pytest.approx(10 * hours @ np.array([1.3561, .7988, .6263]) * 1000 / 1.2)
    assert b['fixed'] == pytest.approx(10 * 952.76 * 1000 / 1.2 / 12)
    assert b['penalties'] == pytest.approx(0, abs=1e-3)


def test_no_subscription_beats_the_best_one(table):
    load, utc = table['load_mw'], table.index
    best = bill(load, utc)
    rng = np.random.default_rng(0)
    tries = np.sort(rng.uniform(80, 140, (200, 3)), axis=1)
    assert all(bill(load, utc, subscribed=t)['total'] >= best['total'] - 1 for t in tries)
    assert (np.diff(best_subscription(monthly_peaks(load, utc))) >= -1e-6).all()


def test_the_battery_obeys_physics():
    b = Battery(20, hours=2, round_trip=.81)
    rng = np.random.default_rng(1)
    wanted, load = rng.uniform(-30, 30, 500), rng.uniform(5, 40, 500)
    grid, stored = follow(b, wanted, load)
    power = load - grid
    assert (np.abs(power) <= b.power + 1e-9).all() and (grid >= -1e-9).all()
    assert stored.min() >= 0 and stored.max() <= b.energy
    change = np.diff(np.concatenate([[0], stored]))
    assert np.allclose(change, np.where(power > 0, -power / .9, -power * .9) * .5)


def test_the_plan_beats_every_simple_schedule(table):
    week = table['2017-08-01':'2017-08-07']
    load, utc, b = week['load_mw'].to_numpy(), week.index, Battery(100)
    cost = lambda wanted: bill(follow(b, wanted, load)[0], utc)['total']
    best = cost(plan(b, load, utc)[0])
    clock = by_the_clock(b, utc)
    assert all(cost(clock * k) >= best - 1 for k in np.linspace(0, 1, 11))


def test_a_plan_is_feasible_as_written(table):
    day = table['2017-05-03':'2017-05-04']
    load, b = day['load_mw'].to_numpy(), Battery(50)
    wanted, _ = plan(b, load, day.index)
    assert np.allclose(load - wanted, follow(b, wanted, load)[0], atol=1e-6)


def test_the_forecast_cannot_see_the_future(table):
    load, temperature = table['load_mw'].to_numpy().copy(), table['temperature'].to_numpy().copy()
    issue = 5000
    before = features(load, temperature, table.index, [issue])
    load[issue:], temperature[issue:] = 999, 999
    pd.testing.assert_frame_equal(before, features(load, temperature, table.index, [issue]))


def test_the_controller_cannot_see_the_future(table):
    load, utc = table['load_mw'].to_numpy()[:2000].copy(), table.index[:2000]
    issues = np.arange(960, 1008, 2)
    yesterday = np.stack([load[i - 48:i - 48 + AHEAD] for i in issues])
    run = lambda l: replan(Battery(50), l, utc, issues, yesterday, np.full(3, 80.0), margin=.05)
    first = run(load)
    changed = load.copy()
    changed[984:] += 15
    assert np.allclose(first[:24], run(changed)[:24])


def test_investment_by_hand():
    a = Assumptions(equipment_usd_per_kwh=100, installation=0, dirhams_per_usd=10, years=2, fade=0, upkeep=0, discount=0)
    v = value(1, 750_000, a)
    assert v['cost'] == 1_000_000 and v['npv'] == pytest.approx(500_000) and v['payback'] == pytest.approx(4 / 3)


def test_the_page_shows_results_of_this_code(table):
    published = json.loads((Path(__file__).parent.parent / 'docs' / 'results.json').read_text())
    assert published['contract']['best'] == pytest.approx(bill(table['load_mw'], table.index)['total'] / 1e6, rel=1e-6)
    for row in published['sizes']:
        assert row['npv'] == pytest.approx(value(row['energy'], row['saving'] * 1e6)['npv'], rel=1e-6)
