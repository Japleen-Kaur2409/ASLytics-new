"""Build A-Z fingerspelling clips in the canonical pose layout.

Source: ASLNow! (https://huggingface.co/datasets/sid220/asl-now-fingerspelling,
MIT licence): MediaPipe hand landmarks of people holding up each letter. The
recordings mix left and right hands and were made by learners, not fluent
signers, so each letter is reduced to one typical handshape (the medoid),
mirrored to a right hand. The handshape is then attached to a neutral body pose taken from the
sign dictionary, with the hand held in front of the right shoulder.

J and Z are movements: they reuse a static handshape and trace the letter.
These clips are synthetic. They have not been reviewed by an ASL signer.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import landmarks as lm
from .posefile import Clip, load_clip, save_clip

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SOURCE_REPO = "https://huggingface.co/datasets/sid220/asl-now-fingerspelling"

ASPECT = 16 / 9          # the source normalises x and y by image width and height; this undoes it
HAND_SIZE = 0.276        # wrist -> middle knuckle in dictionary units (median over the dictionary)
WRIST_TARGET = np.array([-0.52, 0.2])  # right wrist while spelling: in front of the right shoulder, just below it
HOLD_FRAMES = 3
DEPTH = 0.5              # MediaPipe hand depth is noisy; keep the handshape but flatten it a little

# Optional in-plane rotation (degrees, counter-clockwise on screen) per letter, for correcting a
# handshape's orientation after review. Empty: the source's orientations looked right on a contact sheet.
ROTATE: dict[str, float] = {}

_WRIST, _INDEX, _MIDDLE, _PINKY = 0, 5, 9, 17
_TIPS_AND_KNUCKLES = ((8, 5), (12, 9), (16, 13), (20, 17))


def load_samples(folder: Path) -> np.ndarray:
    """All 21-point samples for one letter, as (n, 21, 3) in image coordinates."""
    out = []
    for path in sorted(folder.glob("*.json")):
        try:
            pts = np.array([[p["x"], p["y"], p["z"]] for p in json.loads(path.read_text())], dtype=float)
        except (ValueError, KeyError, TypeError):
            continue
        if pts.shape == (lm.HAND_POINTS, 3) and np.isfinite(pts).all():
            out.append(pts)
    return np.array(out)


def normalise(samples: np.ndarray) -> np.ndarray:
    """Wrist at the origin, wrist -> middle knuckle of length 1, square pixels."""
    s = samples.copy()
    s[..., 0] *= ASPECT
    s[..., 2] *= ASPECT
    s -= s[:, _WRIST:_WRIST + 1]
    size = np.linalg.norm(s[:, _MIDDLE], axis=1)
    s = s[size > 1e-6]
    return s / size[size > 1e-6, None, None]


def mirror(shape: np.ndarray) -> np.ndarray:
    out = shape.copy()
    out[..., 0] *= -1
    return out


def handedness(shape: np.ndarray) -> float:
    """> 0 for a right hand in the dictionary's coordinates (x right, y down, z away from the camera).

    The palm normal from wrist/index/pinky points out of the palm for one hand and
    out of the back for the other; curled fingertips say which side the palm is on.
    """
    normal = np.cross(shape[_INDEX] - shape[_WRIST], shape[_PINKY] - shape[_WRIST])
    curl = sum(shape[tip] - shape[knuckle] for tip, knuckle in _TIPS_AND_KNUCKLES)
    return float(normal @ curl)


def medoid(shapes: np.ndarray) -> int:
    flat = shapes.reshape(len(shapes), -1)
    dist = np.linalg.norm(flat[:, None] - flat[None], axis=2)
    return int(dist.sum(axis=1).argmin())


def typical_handshape(samples: np.ndarray) -> np.ndarray:
    """One right-hand handshape (21, 3) representing a letter's samples."""
    shapes = normalise(samples)
    if len(shapes) == 0:
        raise ValueError("no usable samples")
    ref = shapes[medoid(shapes)]
    for _ in range(3):
        # The source mixes left and right hands: flip each sample to whichever side matches the reference.
        flipped = mirror(shapes)
        keep = np.linalg.norm((shapes - ref).reshape(len(shapes), -1), axis=1)
        flip = np.linalg.norm((flipped - ref).reshape(len(shapes), -1), axis=1)
        aligned = np.where((flip < keep)[:, None, None], flipped, shapes)
        ref = aligned[medoid(aligned)]
    if np.median([handedness(s) for s in aligned]) < 0:
        aligned = mirror(aligned)
    # Use the medoid of the closest half so a second cluster (another way of holding the letter) cannot win.
    centre = aligned[medoid(aligned)]
    dist = np.linalg.norm((aligned - centre).reshape(len(aligned), -1), axis=1)
    core = aligned[np.argsort(dist)[: max(1, len(aligned) // 2)]]
    return core[medoid(core)]


def rotate(shape: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate about the wrist in the image plane; positive is counter-clockwise as seen on screen."""
    a = np.deg2rad(-degrees)  # y points down
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return shape @ rot.T


def neutral_frame(lexicon_dir: Path, sample: int = 400, seed: int = 0) -> np.ndarray:
    """A dictionary frame with the right hand raised near WRIST_TARGET and the left hand down."""
    rng = np.random.default_rng(seed)
    files = sorted(lexicon_dir.glob("*__0.npz"))
    files = [files[i] for i in rng.choice(len(files), size=min(sample, len(files)), replace=False)]
    frames = []
    for path in files:
        clip = load_clip(path)
        xyz = clip.xyz[clip.mask[:, 0] & clip.mask[:, 2]]
        if len(xyz) == 0:
            continue
        near = np.linalg.norm(xyz[:, lm.R_WRIST, :2] - WRIST_TARGET, axis=1) < 0.2
        left_down = xyz[:, lm.L_WRIST, 1] > 1.0
        frames.append(xyz[near & left_down])
    frames = np.concatenate(frames) if frames else np.empty((0, lm.NUM_POINTS, 3))
    if len(frames) == 0:
        raise RuntimeError("no dictionary frame has the right hand in the spelling position")
    body = frames[:, lm.BODY].reshape(len(frames), -1)
    return frames[np.linalg.norm(body - np.median(body, axis=0), axis=1).argmin()].copy()


def pose_with_hand(base: np.ndarray, shape: np.ndarray, offset=(0.0, 0.0)) -> np.ndarray:
    """`base` with its right hand replaced by `shape`, wrist at WRIST_TARGET + offset."""
    frame = base.copy()
    wrist = np.array([WRIST_TARGET[0] + offset[0], WRIST_TARGET[1] + offset[1], base[lm.R_WRIST, 2]])
    hand = shape * HAND_SIZE
    hand[:, 2] *= DEPTH
    frame[lm.RIGHT_HAND] = wrist + hand
    frame[lm.R_WRIST] = wrist
    return frame


def letter_frames(letter: str, shapes: dict[str, np.ndarray], base: np.ndarray) -> np.ndarray:
    if letter == "J":
        # Little finger draws a J: down, then hooking in towards the body (screen right), wrist turning.
        path = [(0.0, -0.06, 0), (0.0, 0.0, 0), (0.0, 0.07, 10), (0.03, 0.12, 30), (0.08, 0.13, 55), (0.12, 0.09, 70)]
        return np.stack([pose_with_hand(base, rotate(shapes["I"], -r), (x, y)) for x, y, r in path])
    if letter == "Z":
        # Index finger draws a Z as the signer sees it: out, diagonally back down, out again.
        path = [(0.07, -0.08), (0.0, -0.08), (-0.07, -0.08), (0.0, 0.0), (0.07, 0.07), (0.0, 0.07), (-0.07, 0.07)]
        return np.stack([pose_with_hand(base, shapes["Z"], p) for p in path])
    return np.stack([pose_with_hand(base, shapes[letter])] * HOLD_FRAMES)


def build_letters(source_dir: str | Path, lexicon_dir: str | Path, out_dir: str | Path) -> dict:
    """Write one clip per letter to `out_dir/<LETTER>.npz`. Returns per-letter sample counts."""
    source_dir, out_dir = Path(source_dir), Path(out_dir)
    counts, shapes = {}, {}
    for letter in LETTERS:
        samples = load_samples(source_dir / letter)
        counts[letter] = len(samples)
        shapes[letter] = rotate(typical_handshape(samples), ROTATE.get(letter, 0.0))
    base = neutral_frame(Path(lexicon_dir))
    for letter in LETTERS:
        xyz = letter_frames(letter, shapes, base).astype(np.float32)
        save_clip(Clip(xyz, np.ones((len(xyz), len(lm.COMPONENTS)), dtype=bool)), out_dir / f"{letter}.npz")
    return counts
