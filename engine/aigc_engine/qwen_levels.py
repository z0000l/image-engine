"""The noise levels of Qwen-Image-2.1-Turbo's steps, for either backend and for what is held to a picture by them."""
import numpy as np

# The noise levels the turbo model was made for.
LEVELS = (1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0)


def sigmas(steps):
    """The noise level each step starts at, and 0 at the end; another number of steps than 8 is spread over the same
    curve."""
    if steps == len(LEVELS) - 1:
        return np.array(LEVELS, np.float32)
    return np.interp(np.linspace(0, 1, steps + 1), np.linspace(0, 1, len(LEVELS)), LEVELS).astype(np.float32)
