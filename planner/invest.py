"""Is it worth the money? Yearly savings against the price of the battery."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Assumptions:
    equipment_usd_per_kwh: float = 109   # BloombergNEF, world average turnkey price, December 2026
    installation: float = 0.5            # civil works, grid connection and studies, as a share of equipment
    dirhams_per_usd: float = 9.2
    years: int = 15
    fade: float = 0.02                   # capacity, and so savings, lost each year
    upkeep: float = 0.015                # yearly cost, as a share of the investment
    discount: float = 0.08

    @property
    def cost_per_mwh(self):
        """Installed cost in DH per MWh of storage."""
        return self.equipment_usd_per_kwh * (1 + self.installation) * 1000 * self.dirhams_per_usd


def value(energy, saving, a=Assumptions()):
    """Net present value and simple payback of a battery of `energy` MWh saving `saving` DH in year one."""
    cost = energy * a.cost_per_mwh
    years = np.arange(1, a.years + 1)
    cash = saving * (1 - a.fade) ** (years - 1) - a.upkeep * cost
    total = np.cumsum(cash)
    paid = np.nonzero(total >= cost)[0]
    if len(paid):
        k = paid[0]
        payback = float(k + (cost - (total[k - 1] if k else 0)) / cash[k])
    else:
        payback = None
    return {'cost': cost, 'npv': float((cash / (1 + a.discount) ** years).sum() - cost), 'payback': payback}
