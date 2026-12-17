"""Pure rendering functions for the push world.

Draws the agent, object and goal marker into separate color channels with no occlusion, so a
channel's pixel-mask centroid recovers its entity's position exactly (design decision 4).
Implements task 2.4 of the change `add-synthetic-fixture`: `render_state`, `rotate_pixels`,
`channel_centroids`, matching the contract pinned by `tests/synthetic/test_render.py`.

Pixel-grid convention (chosen here so quarter-turn rotation is exact bitwise, design decision
5; the design leaves the choice of axis/sign to whichever makes render and rotation agree):
row 0 is the top of the canvas (largest y), row `canvas_size - 1` the bottom (smallest y);
column 0 is the left (smallest x), column `canvas_size - 1` the right (largest x) — the
standard image-array layout. Pixel centers are built from indices centered about the middle
of the array (`i - (canvas_size - 1) / 2`) rather than from a `-1 + (i + 0.5) * width` offset
formula, so that `centers[canvas_size - 1 - i]` equals `-centers[i]` bitwise, for any
`canvas_size` (exact float negation of an exact index difference, then exact sign-flip
through multiplication) — not merely to floating-point tolerance. That identity, plus
squared-distance disc membership (no `sqrt`, so only exact float `+`/`-`/`*`/negation are
used), is what makes `render_state(dynamics.rotate_state(state, k), ...)` equal
`rotate_pixels(render_state(state, ...), k)` bitwise for `k` in 0..3: under this layout,
`numpy.rot90` is exactly the same counterclockwise quarter turn as `dynamics.rotate_state`'s
integer swap-and-negate matrices.
"""

import numpy as np

AGENT_CHANNEL = 0
OBJECT_CHANNEL = 1
GOAL_CHANNEL = 2


def _pixel_centers(canvas_size: int) -> np.ndarray:
    """Return the `canvas_size` pixel-center coordinates along one canvas axis.

    The canvas spans [-1, 1]; pixel width is `2 / canvas_size`. Centered indexing
    (`arange(n) - (n - 1) / 2`) keeps `centers[n - 1 - i] == -centers[i]` exact for any
    `canvas_size`, which the rotation-commutation property above relies on.
    """
    pixel_width = 2.0 / canvas_size
    centered_index = np.arange(canvas_size, dtype=np.float64) - (canvas_size - 1) / 2.0
    return centered_index * pixel_width


def _pixel_grid(canvas_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the (x, y) canvas coordinate of every pixel, each shape (canvas_size, canvas_size).

    `x[r, c]` and `y[r, c]` are the canvas coordinates of the pixel at row `r`, column `c`,
    under the image-array layout documented at module level.
    """
    centers = _pixel_centers(canvas_size)
    x = np.broadcast_to(centers[np.newaxis, :], (canvas_size, canvas_size))
    y = np.broadcast_to(-centers[:, np.newaxis], (canvas_size, canvas_size))
    return x, y


def _disc_mask(x: np.ndarray, y: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray:
    """Boolean mask of pixels whose center lies within `radius` of `center` (x, y)."""
    dx = x - center[0]
    dy = y - center[1]
    return (dx * dx + dy * dy) <= radius * radius


def render_state(state: np.ndarray, goal_position: np.ndarray, config) -> np.ndarray:
    """Render agent, object and goal marker into separate, non-occluding color channels.

    `state` is the dynamics 4-vector `[agent_x, agent_y, object_x, object_y]`. `goal_position`
    is a bare 2-vector, the canvas position of the blue goal marker (design decision 4);
    independent of `state` so a caller renders the `goal` info key by placing the object at
    the goal position with the marker at that same position. Returns uint8 pixels of shape
    `(config.canvas_size, config.canvas_size, 3)`: channel 0 the agent (red), channel 1 the
    object (green), channel 2 the goal marker (blue) — additive, no occlusion. A pixel is "on"
    (255) in a channel iff its center lies within that entity's disc radius.
    """
    state = np.asarray(state, dtype=np.float64)
    goal_position = np.asarray(goal_position, dtype=np.float64)
    agent = state[0:2]
    obj = state[2:4]

    x, y = _pixel_grid(config.canvas_size)
    pixels = np.zeros((config.canvas_size, config.canvas_size, 3), dtype=np.uint8)
    pixels[..., AGENT_CHANNEL][_disc_mask(x, y, agent, config.agent_radius)] = 255
    pixels[..., OBJECT_CHANNEL][_disc_mask(x, y, obj, config.object_radius)] = 255
    pixels[..., GOAL_CHANNEL][_disc_mask(x, y, goal_position, config.goal_radius)] = 255
    return pixels


def rotate_pixels(pixels: np.ndarray, k: int) -> np.ndarray:
    """Rotate a rendered pixel array by `k` quarter turns, matching `dynamics.rotate_state`.

    Rotates only the two spatial axes, leaving the channel axis untouched. Under the
    image-array layout documented at module level, `numpy.rot90` is exactly the
    counterclockwise quarter turn `dynamics.rotate_state`/`rotate_action` use.
    """
    return np.ascontiguousarray(np.rot90(pixels, k=k, axes=(0, 1)))


def channel_centroids(pixels: np.ndarray) -> np.ndarray:
    """Return the (x, y) canvas-coordinate mass centroid of each channel's on-mask.

    Shape `(pixels.shape[-1], 2)`, in the same [agent, object, goal] channel order as
    `render_state`. Pure function of the pixel array; `canvas_size` is read from its shape.
    """
    canvas_size = pixels.shape[0]
    x, y = _pixel_grid(canvas_size)

    n_channels = pixels.shape[-1]
    centroids = np.zeros((n_channels, 2), dtype=np.float64)
    for channel in range(n_channels):
        mask = pixels[..., channel] > 0
        count = mask.sum()
        if count == 0:
            continue
        centroids[channel, 0] = (x * mask).sum() / count
        centroids[channel, 1] = (y * mask).sum() / count
    return centroids
