"""Regions the scheduler can place jobs in.

Grid data per region is real (Energy-Charts). GPU capacity is synthetic: it stands in for
the clusters an ML platform team would rent or own in each country.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Region:
    code: str          # our region id
    country: str       # Energy-Charts country code for carbon intensity
    bidding_zone: str  # Energy-Charts bidding zone for day-ahead price
    gpus: int          # synthetic: GPUs available in every hour


REGIONS: list[Region] = [
    Region("FR", "fr", "FR", 96),
    Region("DE", "de", "DE-LU", 96),
    Region("ES", "es", "ES", 48),
    Region("NL", "nl", "NL", 48),
    Region("BE", "be", "BE", 24),
    Region("AT", "at", "AT", 24),
    Region("PL", "pl", "PL", 32),
    Region("PT", "pt", "PT", 24),
    Region("SE", "se", "SE3", 64),
    Region("NO", "no", "NO2", 48),
    Region("DK", "dk", "DK1", 24),
    Region("FI", "fi", "FI", 48),
    Region("CH", "ch", "CH", 16),
    Region("CZ", "cz", "CZ", 16),
    Region("IT", "it", "IT-North", 32),
]

BY_CODE = {r.code: r for r in REGIONS}
CAPACITY = {r.code: r.gpus for r in REGIONS}
