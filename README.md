# Should Tetouan buy a battery?

[![Tests](https://github.com/Bartal-Mohamed-Amine/grid-battery-planner/actions/workflows/tests.yml/badge.svg)](https://github.com/Bartal-Mohamed-Amine/grid-battery-planner/actions/workflows/tests.yml)

A decision study on real data: one year of the city's electricity demand, the prices ONEE publishes, a forecast, an optimiser, and an answer in dirhams.

![The decision page](docs/page.jpg)

## The answer

1. **Fix the power contract first.** Subscribing to 100 MW instead of the 134 MW record, and paying the penalty in summer, saves **18 million DH a year**. It needs no equipment.
2. **Then a 100 MWh battery is worth buying.** It saves about 28 million DH a year more, costs about 150 million, and pays for itself in **about 6 years**.
3. **Wait if the price is wrong.** The [decision page](https://bartal-mohamed-amine.github.io/grid-battery-planner/) shows where the answer flips, for any price, size, lifetime and discount rate.

## What I learned building it

**The file was one hour off.** It never says which time zone it uses, and prices follow GMT. The light sensor settles it: the middle of the day comes about an hour after true solar noon in every month, so the clock is GMT+1. Missing this would have wasted 17% of the battery's value. ([`clock.py`](planner/clock.py))

**An accurate forecast was not enough.** The model is wrong by 2.2% on average, against 3.2% for copying yesterday. Trusted blindly, it still lost to a simple timer, because one missed peak sets the power charge for a month.

| Way to run the battery | Share of the possible savings, July to December |
|---|---|
| Trust the forecast | 62% |
| Timer: charge at night, empty in the evening | 71% |
| Copy yesterday, with the two safety rules | 83% |
| **Forecast, with the two safety rules** | **85%** |

The two rules: plan for 5% more demand than forecast, and cover any surprise that would break the plan's own peak. They matter far more than the choice of model. ([`control.py`](planner/control.py))

## How it works

| Step | Method | Code |
|---|---|---|
| Clean | SQL in DuckDB, from 10-minute readings to half hours, with checks | [`half_hours.sql`](sql/half_hours.sql) |
| Bill | Energy by time of day, subscribed power, penalties, as ONEE defines them | [`tariff.py`](planner/tariff.py) |
| Forecast | LightGBM, 24 hours ahead, issued every hour, refitted every week on the past only | [`forecast.py`](planner/forecast.py) |
| Optimise | Linear program solved with HiGHS | [`battery.py`](planner/battery.py) |
| Operate | Plan a day, act for an hour, look again | [`control.py`](planner/control.py) |
| Decide | Net present value and payback | [`invest.py`](planner/invest.py) |

The safety margin was chosen on March to June, then judged on July to December.

## Run it

```bash
pip install -r requirements.txt
python -m pytest                      # 19 tests, a few seconds
python run.py                         # every number above, about ten minutes
python -m http.server -d docs 8000    # the decision page
```

## Limits

- The city is treated as one 60 kV client on the optional "medium use" tariff. The real supply contract is not public.
- Demand is from 2017 and prices are from 2026. The source gives no unit for demand: I read it as kilowatts, which fits a city of this size.
- One year of data is one August. A hotter one would change the best contract.
- The best contract is found looking back. The bill stays within 1% of the best from about 92 to 113 MW, so the exact figure matters little.
- The equipment price is a world average. Installation (50% on top), exchange rate (9.2 DH per dollar), lifetime, ageing and upkeep are my assumptions, all in [`invest.py`](planner/invest.py).
- Readings are half-hour averages. Shorter spikes would raise the power charge.

## Sources

- Demand: Salam, A. and El Hibaoui, A. (2018), *Power Consumption of Tetouan City*, UCI Machine Learning Repository, [doi:10.24432/C5B034](https://doi.org/10.24432/C5B034), CC BY 4.0. Copied here from a GitHub mirror, compressed and otherwise unchanged.
- Prices and billing rules: [ONEE](https://www.onee.ma), optional tariff for high-voltage clients.
- Equipment price: BloombergNEF, Energy Storage System Cost Survey, December 2026.
