"""Static translation presets along the OctoMag model's X and Y axes."""

# a0..a5, from the local dipole model at (0, 0, 0) mm. Each solution
# targets B=(0, 0, -10) mT and a 10 µN force along the selected axis.
# The signed values are wire commands. A fixed preset does not track position.
AXES = {0: "+X", 90: "+Y", 180: "-X", 270: "-Y"}

PRESETS = {
    0: (-15, 13, 41, -40, -12, 16),   # +X
    90: (27, -21, 27, 2, -46, 2),    # +Y
    180: (42, 14, -14, 17, -11, -39),  # -X
    270: (-2, 46, -2, -27, 21, -27),  # -Y
}


def commands(angle, maximum):
    preset = PRESETS[angle]
    scale = min(1.0, maximum / max(map(abs, preset)))
    return tuple(round(value * scale) for value in preset)
