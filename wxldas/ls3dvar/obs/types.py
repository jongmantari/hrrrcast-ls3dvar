# ls3dvar/obs/types.py  (extracted from mantari/observations.py)
"""Surface observation containers."""
from dataclasses import dataclass
from typing import Optional

import numpy as np


# =====================================================
# OBSERVATION
# =====================================================

@dataclass
class SurfaceObservation:
    """
    One report of one variable: station, lat, lon, variable (IODA name), value (physical units), error,
    source (network), time (datetime64[s] or None), elevation (m or None), and the observation file and
    Location index it was read from (None for manual or JSON input).
    """

    station: str

    lat: float

    lon: float

    variable: str

    value: float

    error: float = 1.0

    source: str = "unknown"

    #
    # observation valid time, numpy datetime64[s] (None if not in file)
    #
    time: Optional[np.datetime64] = None

    #
    # station elevation [m] (None if not in file); for pressure height correction
    #
    elevation: Optional[float] = None

    #
    # where the report came from: observation file and its Location index (None for manual/JSON input);
    # used to write the diagnostics in the layout of the input file (obs.diag.write_like_input)
    #
    file: Optional[str] = None

    loc: Optional[int] = None


# =====================================================
# OBS SET
# =====================================================

class SurfaceObservationSet:
    """A list of SurfaceObservation with array accessors."""

    def __init__(
        self,
        observations,
    ):
        """Wrap a list of observations."""

        self.observations = observations

    def values(self):
        """Values as a float32 array."""
        return np.array([obs.value for obs in self.observations], dtype=np.float32)

    def errors(self):
        """Errors as a float32 array."""
        return np.array([obs.error for obs in self.observations], dtype=np.float32)

    def latitudes(self):
        """Latitudes as a float32 array."""
        return np.array([obs.lat for obs in self.observations], dtype=np.float32)

    def longitudes(self):
        """Longitudes as a float32 array."""
        return np.array([obs.lon for obs in self.observations], dtype=np.float32)

    def stations(self):
        """Station ids, in order."""
        return [obs.station for obs in self.observations]

    def times(self):
        """Report times as datetime64[s] (NaT when missing)."""
        return np.array(
            [obs.time if obs.time is not None else np.datetime64("NaT")
             for obs in self.observations],
            dtype="datetime64[s]",
        )

    def filter_variable(
        self,
        variable,
    ):
        """New set with the reports of one variable."""
        return SurfaceObservationSet(
            [obs for obs in self.observations if obs.variable == variable]
        )

    def count(self):
        """Number of reports."""
        return len(self.observations)

    def variable_counts(self):
        """Number of reports per variable, as a dict."""
        counts = {}
        for obs in self.observations:
            counts[obs.variable] = counts.get(obs.variable, 0) + 1
        return counts

    def summary(self):
        """Print the total count and the count per variable."""
        print()
        print("=" * 80)
        print("SURFACE OBSERVATIONS")
        print("=" * 80)
        print("count:", self.count())
        print()
        for variable, count in sorted(self.variable_counts().items()):
            print(f"{variable:30s} {count:8d}")
        print()
