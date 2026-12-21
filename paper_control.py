"""Whole-pair RMF/HeRMF commands from the manuscript's relative currents.

No serial or UI dependencies. CP amplitudes are relative to 3:3:3. The
phase offsets come from the local XY calibration, not a paper PWM table.
"""
import math


COIL_PAIRS = ((0, 3), (2, 5), (4, 1))
REFERENCE = 3.0
BOOSTS = (4.0, 4.5, 5.0)
PAPER_SHAPES = ("paper_rmf", "paper_hermf")


def preset(pair, strength):
    """Boost one CP, restoring the other two to the reference."""
    if pair not in range(3):
        raise ValueError("Expected CP index 0..2")
    return tuple(strength if i == pair else REFERENCE for i in range(3))


def effective_gains(peak, maximum, gains):
    """One constant factor for all pairs over the entire revolution."""
    if len(gains) != 3 or any(not math.isfinite(g) or g < 0 for g in gains):
        raise ValueError("Expected three finite nonnegative CP gains")
    largest = peak * max(gains)
    if largest <= 0 or maximum <= 0:
        return (0.0,) * 3
    scale = min(1.0, maximum / largest)
    return tuple(g * scale for g in gains)


def phase_offsets(xy_weights):
    """Model rows describe a0, a1, a2. CP3's positive reference is a1."""
    rows = (xy_weights[min(pair)] for pair in COIL_PAIRS)
    return tuple(math.atan2(y, x) for x, y in rows)


def currents(phase, offsets, peak, gains):
    """Signed sinusoidal targets in serial order, with no intra-pair steering."""
    values = [0] * 6
    for pair, offset, gain in zip(COIL_PAIRS, offsets, gains, strict=True):
        a, b = sorted(pair)
        v = round(peak * gain * math.cos(phase - offset))
        values[a], values[b] = v, -v
    return tuple(values)
