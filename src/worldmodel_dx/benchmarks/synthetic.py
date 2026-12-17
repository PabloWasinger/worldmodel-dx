"""The synthetic benchmark: a readout benchmark rendered from the push world (design decision 7;
`add-benchmarks` design.md, "Synthetic benchmark").

`write_synthetic_benchmark` rolls the synthetic world with random actions and renders frames at
the fixture canvas, one rollout per group. A group's clips are non-overlapping windows of that
rollout, with lengths drawn from `clip_lengths` so readout windows differ across clips; each
clip's readout window is its last `min(clip_lengths)` frames, so `min_readout_length` is the same
number for every clip regardless of its own length. Groups are split 70/30 into `train` and
`test` by a seeded draw, so a group never crosses a split (design decision 7).

Labels:
- `above`: 1 when the object's x at the readout window's last frame exceeds the median of that
  quantity over all clips. The split is by rank, not by comparing to a computed threshold, so the
  classes are exactly balanced by construction rather than merely by chance.
- `state`: the object's `(x, y)` at the readout window's last frame (regression).
- `direction`: the sign of the object's x displacement across the readout window. Every clip is
  stored together with its time reversal -- the same window frames, reordered -- in the same
  group, with the exactly opposite label; a clip whose displacement magnitude falls below
  `_DIRECTION_FLOOR` is dropped so the sign is always defined. Only the window's own frames are
  reversed (not the whole clip), so the two clips of a pair "share the same set of frames".

`SyntheticBenchmarkAdapter` reads a benchmark this function wrote (`manifest()`, `clip_ids`,
`readout_window`, `load`) and registers under the name `"synthetic"`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from worldmodel_dx.core.benchmarks.manifest import BenchmarkManifest, build_manifest, load_manifest
from worldmodel_dx.core.benchmarks.protocol import ClipBatch
from worldmodel_dx.core.benchmarks.registry import register
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.world import PushWorld

CLIPS_DIRNAME = "clips"
INDEX_FILENAME = "index.json"

_LABELS = ("above", "state", "direction")
_TRAIN_FRACTION = 0.7
# Minimum |x displacement| across a `direction` clip's readout window, in canvas half-extent
# units, for its sign to count. Below this, the sign is noise and the clip is dropped.
_DIRECTION_FLOOR = 0.02

_OBJECT_X = 2
_OBJECT_XY = slice(2, 4)


def write_synthetic_benchmark(
    root: str | Path,
    *,
    label: Literal["above", "state", "direction"],
    n_groups: int,
    clips_per_group: int,
    clip_lengths: tuple[int, ...],
    seed: int,
) -> BenchmarkManifest:
    """Roll the synthetic world and write a benchmark of `label` clips to `root`.

    `n_groups` rollouts are drawn, each cut into `clips_per_group` non-overlapping clips whose
    lengths are drawn (with replacement) from `clip_lengths`. Returns the written manifest.
    """
    if label not in _LABELS:
        raise ValueError(f"label must be one of {_LABELS}, got {label!r}")
    if n_groups < 2:
        raise ValueError(
            f"n_groups must be at least 2, to leave a train and a test group, got {n_groups}"
        )

    root_path = Path(root)
    clips_dir = root_path / CLIPS_DIRNAME
    clips_dir.mkdir(parents=True, exist_ok=True)

    min_readout_length = min(clip_lengths)
    config = SyntheticConfig()
    rng = np.random.default_rng(seed)

    raw_clips = _roll_clips(config, rng, n_groups, clips_per_group, clip_lengths)

    if label == "direction":
        raw_clips = _attach_direction_pairs(raw_clips, min_readout_length)
        label_schema: dict[str, Any] = {
            "kind": "classification",
            "n_classes": 2,
            "names": ["backward", "forward"],
        }
        clip_labels: list[Any] = [clip["direction_label"] for clip in raw_clips]
    elif label == "above":
        last_x = np.array([clip["state"][-1, _OBJECT_X] for clip in raw_clips])
        clip_labels = _rank_split_labels(last_x).tolist()
        label_schema = {"kind": "classification", "n_classes": 2, "names": ["below", "above"]}
    else:  # "state"
        clip_labels = [clip["state"][-1, _OBJECT_XY].tolist() for clip in raw_clips]
        label_schema = {"kind": "regression", "dim": 2, "names": ["x", "y"]}

    train_groups = _split_groups(raw_clips, rng)

    index_entries: list[dict[str, Any]] = []
    splits_count = {"train": 0, "test": 0}
    for i, clip in enumerate(raw_clips):
        clip_id = f"clip_{i:05d}"
        split = "train" if clip["group"] in train_groups else "test"
        pixels = clip["pixels"]
        length = pixels.shape[0]
        readout_window = (length - min_readout_length, length)
        np.save(clips_dir / f"{clip_id}.npy", pixels)
        index_entries.append(
            {
                "clip_id": clip_id,
                "split": split,
                "group": int(clip["group"]),
                "label": clip_labels[i],
                "readout_window": list(readout_window),
            }
        )
        splits_count[split] += 1

    (root_path / INDEX_FILENAME).write_text(json.dumps({"clips": index_entries}, indent=2) + "\n")

    return build_manifest(
        root_path,
        name="synthetic",
        frame_size=(config.canvas_size, config.canvas_size),
        min_readout_length=min_readout_length,
        splits=splits_count,
        label=label_schema,
    )


def _roll_clips(
    config: SyntheticConfig,
    rng: np.random.Generator,
    n_groups: int,
    clips_per_group: int,
    clip_lengths: tuple[int, ...],
) -> list[dict[str, Any]]:
    """One rollout per group, cut into `clips_per_group` non-overlapping clips."""
    raw_clips: list[dict[str, Any]] = []
    for group in range(n_groups):
        lengths = rng.choice(clip_lengths, size=clips_per_group).tolist()
        pixels, state = _rollout(config, rng, total_steps=sum(lengths))
        offset = 0
        for length in lengths:
            raw_clips.append(
                {
                    "group": group,
                    "pixels": pixels[offset : offset + length],
                    "state": state[offset : offset + length],
                }
            )
            offset += length
    return raw_clips


def _rollout(
    config: SyntheticConfig, rng: np.random.Generator, total_steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """Roll the push world for `total_steps` steps under noisy actions biased toward the object.

    The object only moves through kinematic contact with the agent (`dynamics._push_object`);
    a fully random walk over a clip's few steps rarely reaches it. Each action is mostly the
    unit vector from the agent toward the object, plus uniform noise, so the agent reliably
    drives into the object and pushes it -- still stochastic (the noise share, and the object's
    own resulting motion, both vary run to run), just not undirected. Returns `(pixels, state)`:
    `pixels` uint8 `(total_steps, H, W, C)`, `state` float64 `(total_steps, 4)`
    (`[agent_x, agent_y, object_x, object_y]`).
    """
    world = PushWorld(config)
    world_seed = int(rng.integers(0, 2**32 - 1))
    _, info = world.reset(seed=world_seed)
    pixels = [info["pixels"]]
    state = [info["state"]]
    for _ in range(total_steps - 1):
        current = world.get_state()
        toward_object = current[2:4] - current[0:2]
        distance = np.linalg.norm(toward_object)
        direction = toward_object / distance if distance > 1e-9 else np.zeros(2)
        noise = rng.uniform(-1.0, 1.0, size=2)
        action = (0.7 * direction + 0.3 * noise) * config.max_speed
        _, _, _, _, info = world.step(action)
        pixels.append(info["pixels"])
        state.append(info["state"])
    return (
        np.stack(pixels).astype(np.uint8),
        np.stack(state).astype(np.float64),
    )


def _rank_split_labels(values: np.ndarray) -> np.ndarray:
    """0/1 labels splitting `values` by rank at the median: exactly balanced when `len(values)`
    is even (the lower half gets 0, the upper half gets 1), regardless of the values' spread."""
    order = np.argsort(values, kind="stable")
    labels = np.zeros(len(values), dtype=np.int64)
    labels[order[len(values) // 2 :]] = 1
    return labels


def _attach_direction_pairs(
    raw_clips: list[dict[str, Any]], min_readout_length: int
) -> list[dict[str, Any]]:
    """For each clip, keep it and its time-reversed counterpart (window frames reordered,
    same group, opposite label), dropping clips whose readout-window displacement is too
    small for the sign to be meaningful."""
    paired: list[dict[str, Any]] = []
    for clip in raw_clips:
        state = clip["state"]
        pixels = clip["pixels"]
        length = state.shape[0]
        start = length - min_readout_length

        window_state = state[start:length]
        dx = float(window_state[-1, _OBJECT_X] - window_state[0, _OBJECT_X])
        if abs(dx) < _DIRECTION_FLOOR:
            continue

        forward = {
            "group": clip["group"],
            "pixels": pixels,
            "state": state,
            "direction_label": 1 if dx > 0 else 0,
        }
        paired.append(forward)

        reversed_pixels = pixels.copy()
        reversed_pixels[start:length] = pixels[start:length][::-1]
        reversed_state = state.copy()
        reversed_state[start:length] = state[start:length][::-1]
        reversed_dx = -dx
        paired.append(
            {
                "group": clip["group"],
                "pixels": reversed_pixels,
                "state": reversed_state,
                "direction_label": 1 if reversed_dx > 0 else 0,
            }
        )
    return paired


def _split_groups(raw_clips: list[dict[str, Any]], rng: np.random.Generator) -> set[int]:
    """A seeded 70/30 draw of whole groups into train, leaving at least one group for test."""
    groups = sorted({clip["group"] for clip in raw_clips})
    shuffled = rng.permutation(groups)
    n_train = max(1, round(len(groups) * _TRAIN_FRACTION))
    n_train = min(n_train, len(groups) - 1)
    return {int(g) for g in shuffled[:n_train]}


@dataclass
class SyntheticBenchmarkAdapter:
    """Reads a benchmark `write_synthetic_benchmark` wrote at `root`."""

    root: Path
    name: str = "synthetic"
    _manifest: BenchmarkManifest = field(init=False, repr=False)
    _index: dict[str, dict[str, Any]] = field(init=False, repr=False)
    _by_split: dict[str, list[str]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self._manifest = load_manifest(self.root)
        payload = json.loads((self.root / INDEX_FILENAME).read_text())
        self._index = {entry["clip_id"]: entry for entry in payload["clips"]}
        by_split: dict[str, list[str]] = {}
        for clip_id, entry in self._index.items():
            by_split.setdefault(entry["split"], []).append(clip_id)
        for clip_ids in by_split.values():
            clip_ids.sort()
        self._by_split = by_split

    def manifest(self) -> BenchmarkManifest:
        return self._manifest

    def clip_ids(self, split: str) -> list[str]:
        if split not in self._by_split:
            raise KeyError(f"Unknown split {split!r}; available: {sorted(self._by_split)}")
        return list(self._by_split[split])

    def readout_window(self, clip_id: str) -> tuple[int, int]:
        start, end = self._index[clip_id]["readout_window"]
        return int(start), int(end)

    def group_names(self) -> dict[int, str]:
        """`"rollout-<code>"` for every group code in the index (design decision 1): a group
        is one rollout for this adapter, and the name is stable across loads since it is
        derived from the code alone, never from split membership or clip order."""
        groups = {int(entry["group"]) for entry in self._index.values()}
        return {group: f"rollout-{group}" for group in sorted(groups)}

    def load(self, clip_ids: list[str], frame_indices: list[list[int]]) -> ClipBatch:
        frame_size = self._manifest.frame_size
        rows = []
        labels = []
        groups = []
        for clip_id, indices in zip(clip_ids, frame_indices, strict=True):
            entry = self._index[clip_id]
            pixels = np.load(self.root / CLIPS_DIRNAME / f"{clip_id}.npy")  # (T, H, W, C)
            actual_size = (int(pixels.shape[1]), int(pixels.shape[2]))
            if actual_size != tuple(frame_size):
                raise ValueError(
                    f"Clip {clip_id!r} has frame size {actual_size}, "
                    f"manifest declares {tuple(frame_size)}"
                )
            selected = pixels[list(indices)]  # (frames, H, W, C)
            rows.append(selected.transpose(0, 3, 1, 2))  # -> (frames, C, H, W)
            labels.append(entry["label"])
            groups.append(entry["group"])

        pixels_batch = np.stack(rows).astype(np.uint8)
        label_dtype = np.int64 if self._manifest.label["kind"] == "classification" else np.float32
        return ClipBatch(
            pixels=pixels_batch,
            labels=np.asarray(labels, dtype=label_dtype),
            groups=np.asarray(groups, dtype=np.int64),
        )


register("synthetic", SyntheticBenchmarkAdapter)
