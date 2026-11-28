"""Kinematics: the band-limiting filter, the five dials, and the words for them.

Three things that belong together, because each is defined in terms of the one
before it.

FILTER. Real dance motion is essentially band-limited: 99.9% of its position
power is below 4 Hz and only 0.02% above 6 Hz, while generated motion carries
20-300x more high-frequency power than that. Velocity, acceleration and jerk
weight the spectrum by w^2, w^4, w^6, so anything built on unfiltered finite
differences measures the generator's jitter, not the choreography. Positions are
therefore low-passed ONCE (zero-phase 4th-order Butterworth at 6 Hz, the
standard biomechanics choice) before any differencing.

DIALS. Five plain kinematic statistics of a 2-second clip, for any skeleton:
joints are addressed by canonical NAME, using only joints every dataset has, and
lengths are divided by the body's own size, so a value means the same thing on
SMPL, LaFAN1, 100STYLE or Motorica bodies.

    energy   RMS body-relative, yaw-removed joint speed        [heights/s]
    travel   mean horizontal pelvis speed                      [heights/s]
    level    mean pelvis height / leg length                   [1 ~ standing]
    reach    mean wrist/ankle distance from the pelvis         [heights]
    updown   upper vs lower body share of kinetic energy       [-1, 1]

They are LMA-inspired proxies, not Laban Effort factors. make_dataset.py
measures them on every training window and stores percentile tables.

CAPTIONS. No dataset here has free-text descriptions, so the training text is
built from what is known for every window: WHAT it is (the label the dataset
ships with: a dance genre, a walking style, a LaFAN1 theme; about 850 phrases)
and HOW it is done (each dial's percentile as a graded manner word; a dial in
the middle of its range says nothing and is omitted).

    "popping dance, fast, low to the ground, limbs stretched wide"

`level` is ranked within its own dataset by the caller: skeletons place the
pelvis joint differently, so across datasets it partly measures the body.
"""
import re

import numpy as np
from scipy.signal import butter, sosfiltfilt

FPS = 30
CUTOFF_HZ = 6.0
FILTER_ORDER = 4
NAMES = ["energy", "travel", "level", "reach", "updown"]


# ------------------------------------------------------------------ filter
def lowpass(x, cutoff=CUTOFF_HZ, fps=FPS, order=FILTER_ORDER, axis=0):
    """Zero-phase Butterworth low-pass on positions."""
    x = np.asarray(x, np.float64)
    if cutoff is None or cutoff >= fps / 2:
        return x
    n = x.shape[axis]
    sos = butter(order, cutoff / (fps / 2), btype="low", output="sos")
    padlen = min(3 * (2 * len(sos) + 1), n - 1)
    if n < 9:
        return x
    return sosfiltfilt(sos, x, axis=axis, padlen=padlen)


# ------------------------------------------------------------------- dials
# Wrists, ankles, toes and hands are left out of the articulation sums, as in the
# original: AIST++ has their rotations frozen. Spine joints beyond the second are
# left out because not every skeleton has them.
UPPER = ["spine1", "spine2", "neck", "head", "l_collar", "r_collar",
         "l_shoulder", "r_shoulder", "l_elbow", "r_elbow"]
LOWER = ["l_hip", "r_hip", "l_knee", "r_knee"]
ENDS = ["l_wrist", "r_wrist", "l_ankle", "r_ankle"]
WINDOW, STRIDE = 60, 15


def body_height(names, parents, offsets):
    """(standing height, leg length) in metres.

    Height is pelvis-to-head plus pelvis-to-ankle bone length. Leg length is the
    pelvis-to-ankle part alone; pelvis height is divided by it, not by height,
    because datasets place the pelvis joint differently along the trunk and
    dividing by full height would make `level` a property of the skeleton.
    """
    bone = np.linalg.norm(offsets, axis=-1)

    def chain(j):
        total = 0.0
        while parents[j] >= 0 and j != 0:
            total += bone[j]
            j = parents[j]
        return total

    return chain(names.index("head")) + chain(names.index("l_ankle")), chain(names.index("l_ankle"))


def descriptors(joints, names, height, leg):
    """Raw dial vector for one clip or a batch of clips.

    joints [..., T, J, 3], positions in metres with the floor at y = 0 -> [..., 5].
    Any leading dimensions are clips measured independently, so every window of
    a sequence can be measured in one call.
    """
    idx = lambda ns: [names.index(n) for n in ns]
    p = lowpass(np.asarray(joints, np.float64), axis=-3)
    q = p - p[..., :1, :]
    across = q[..., names.index("r_hip"), :] - q[..., names.index("l_hip"), :]
    yaw = np.arctan2(-across[..., 2], across[..., 0])
    c, s = np.cos(-yaw)[..., None], np.sin(-yaw)[..., None]
    x, z = q[..., 0].copy(), q[..., 2].copy()
    q[..., 0], q[..., 2] = c * x + s * z, -s * x + c * z

    dt = 1.0 / FPS
    qd = np.gradient(q, dt, axis=-3)
    up, lo = idx(UPPER), idx(LOWER)
    power = lambda js: (qd[..., js, :] ** 2).sum(-1).mean((-2, -1))     # over time and joints
    energy = np.sqrt(power(up + lo)) / height
    rd = np.gradient(p[..., 0, :], dt, axis=-2)
    travel = np.linalg.norm(rd[..., [0, 2]], axis=-1).mean(-1) / height
    level = p[..., 0, 1].mean(-1) / leg
    reach = np.linalg.norm(q[..., idx(ENDS), :], axis=-1).mean((-2, -1)) / height
    pu, pl = power(up), power(lo)
    updown = (pu - pl) / (pu + pl + 1e-3 * (energy * height) ** 2 + 1e-12)
    return np.stack([energy, travel, level, reach, updown], -1)


def percentile(raw, quantiles):
    """Raw dials [...,5] -> percentile in [0,1] against the training tables."""
    raw = np.asarray(raw)
    return np.stack([np.searchsorted(quantiles[k], raw[..., k]) / 100.0
                     for k in range(len(NAMES))], -1)


# ---------------------------------------------------------------- captions
# Percentile bin edges -> (very low, low, [middle omitted], high, very high)
EDGES = (0.12, 0.35, 0.65, 0.88)
MANNER = {
    "energy": ("very slowly", "slowly", "fast", "very fast"),
    "travel": ("staying in one spot", "barely travelling", "travelling",
               "covering a lot of ground"),
    "level": ("very low to the ground", "low", "upright", "tall and upright"),
    "reach": ("limbs tucked in", "compact", "open", "limbs stretched wide"),
    "updown": ("almost all footwork", "legs leading", "arms leading",
               "almost all upper body"),
}

AIST = {"gBR": "break dance", "gPO": "popping dance", "gLO": "locking dance",
        "gMH": "middle hip-hop dance", "gLH": "hip-hop dance", "gHO": "house dance",
        "gWA": "waacking dance", "gKR": "krump dance", "gJS": "street jazz dance",
        "gJB": "ballet jazz dance"}
MOTORICA = {"gLH": "hip-hop dance", "gKR": "krump dance", "gPO": "popping dance",
            "gLO": "locking dance", "gJZ": "jazz dance", "gCH": "charleston dance",
            "gTP": "tap dance", "gCA": "casual dancing"}
LAFAN = {"aiming": "moving while aiming a weapon", "dance": "free dancing",
         "fallAndGetUp": "falling and getting up", "fight": "fighting",
         "fightAndSports": "fighting and sports moves",
         "ground": "crawling and crouching on the ground", "jumps": "jumping",
         "multipleActions": "a mix of everyday actions",
         "obstacles": "moving over obstacles", "push": "pushing",
         "pushAndFall": "being pushed and falling",
         "pushAndStumble": "being pushed and stumbling", "run": "running",
         "sprint": "sprinting", "walk": "walking"}
STYLE_MOVE = {"BR": "running backwards", "BW": "walking backwards", "FR": "running forwards",
              "FW": "walking forwards", "ID": "standing idle", "SR": "running sideways",
              "SW": "walking sideways", "TR": "changing pace and direction"}
FD_FAMILY = {"Classic": "classical chinese {} dance", "Folk": "{} folk dance",
             "Street": "{} street dance", "Mix": "{} style dance", "jiewu": "{} street dance"}


def _words(camel):
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", camel).lower()


def label_phrase(dataset, label, name):
    """The 'what' part of a caption."""
    if dataset == "aistpp":
        return AIST[label]
    if dataset == "motorica":
        return MOTORICA[label]
    if dataset == "lafan1":
        return LAFAN[label]
    if dataset == "100style":
        move = STYLE_MOVE[re.sub(r"\d", "", name.split("_")[-1])]
        return f"{move}, {_words(label)} style"
    if dataset == "finedance":
        family, genre = label.split("/")
        return FD_FAMILY[family].format(_words(genre))
    raise ValueError(dataset)


def manner_phrases(pct):
    """Percentiles [5] in [0,1] -> list of (dial, phrase) for the non-middle dials."""
    out = []
    for k, n in enumerate(NAMES):
        b = int(np.searchsorted(EDGES, pct[k]))
        if b != 2:
            out.append((n, MANNER[n][b if b < 2 else b - 1]))
    return out


def caption(dataset, label, name, pct, rng=None, drop=0.3):
    """Full caption. With rng, manner phrases are randomly dropped and shuffled."""
    parts = [p for _, p in manner_phrases(pct)]
    if rng is not None:
        parts = [p for p in parts if rng.random() >= drop]
        rng.shuffle(parts)
    return ", ".join([label_phrase(dataset, label, name)] + parts)
