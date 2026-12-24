"""Load the readings and check them."""
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).parent.parent
SOURCE = ROOT / 'data' / 'tetouan_2017.csv.gz'
STEP = 0.5  # hours


def light():
    raw = pd.read_csv(SOURCE, usecols=['DateTime', 'general diffuse flows'])
    return pd.Series(raw['general diffuse flows'].to_numpy(), index=pd.to_datetime(raw['DateTime'], format='%m/%d/%Y %H:%M'))


def half_hours():
    query = (ROOT / 'sql' / 'half_hours.sql').read_text()
    table = duckdb.execute(query, [str(SOURCE)]).df().set_index('utc')
    gaps = table.index.to_series().diff().dropna()
    if not (gaps == pd.Timedelta('30min')).all():
        raise ValueError('there are missing half hours')
    if not table['load_mw'].between(20, 200).all():
        raise ValueError('some loads are not plausible for this city')
    return table
