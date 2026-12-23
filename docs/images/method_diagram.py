"""Draws docs/images/method.png, the method overview at the top of the README.

    python docs/images/method_diagram.py            # draw from docs/images/method_assets.npz
    python docs/images/method_diagram.py --collect  # rebuild that file first (needs results/ and data/)
    python docs/images/method_diagram.py --fonts D  # use the Inter-*.ttf files in folder D for the text

--collect reads this clip:
    python src/generate.py "a tired robot warming up, then dancing hard" --plan --out results/prompt_test/robot_plan.npz

The captions, codes, poses and noise profile are real model outputs and data; only
the sound trace is synthetic.
"""
import os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
import render
ASSETS = os.path.join(HERE, "method_assets.npz")
INK, MUTED, LINE = "#343a46", "#6b7482", "#a9b2bf"
BLUE_FILL, BLUE, AMBER_FILL, AMBER, CARD, BAND = "#eaf4fb", "#2684be", "#fef6e4", "#e09826", "#f5f7f9", "#f8f9fb"
GREY = (128, 138, 153)
HALF = 7 + 15 * np.arange(16)                      # the middle frame of each half-second chunk


def collect():
    """Gather the few poses the picture needs into one small file."""
    unified = "data/processed/unified"
    robot = np.load("results/prompt_test/robot_plan.npz")
    between = np.load("results/demo/between_1.npz")
    out = dict(robot=robot["joints"][HALF], robot_parents=robot["parents"], robot_names=robot["names"],
               captions=robot["captions"][:4], codes=robot["actions"][:4],
               keys=between["real_joints"][[0, 59]], curve=np.load(f"{unified}/packed/bridge_curve.npy"))
    for body in ("100style", "lafan1", "motorica"):
        d = np.load(f"results/demo/transfer_{body}.npz")
        out.update({f"{body}": d["joints"][HALF[::2]], f"{body}_parents": d["parents"], f"{body}_names": d["names"]})
        out["clip_codes"] = d["actions"][:4]
    real = np.load(f"{unified}/aistpp/gBR_sBM_cAll_d04_mBR0_ch02.npz")
    out.update(real=real["joints"][HALF[::2]], real_parents=real["parents"], real_names=real["names"])
    np.savez_compressed(ASSETS, **{k: (v.astype(np.float16) if v.dtype.kind == "f" else v) for k, v in out.items()})
    print("wrote", ASSETS, f"{os.path.getsize(ASSETS) / 1e3:.0f} kB")


if "--collect" in sys.argv:
    collect()
A = np.load(ASSETS)
SMPL = (A["robot_parents"], [str(n) for n in A["robot_names"]])
rng = np.random.default_rng(3)

if "--fonts" in sys.argv:
    folder = sys.argv[sys.argv.index("--fonts") + 1]
    for f in os.listdir(folder):
        if f.startswith("Inter-"):
            font_manager.fontManager.addfont(os.path.join(folder, f))
    plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
DPI = 220
fig = plt.figure(figsize=(13, 9.3), dpi=DPI)


def axes(y0, y1, bottom):
    """A strip of the page, 10 units to the inch both ways."""
    a = fig.add_axes([0, bottom / 93, 1, (y1 - y0) / 93])
    a.set_xlim(0, 130); a.set_ylim(y0, y1); a.axis("off")
    return a


ax = axes(40, 105, 28)


# ---- drawing helpers
def panel(x, y, w, h, fill, edge=None, lw=1.3, z=1, r=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fill,
                                ec=edge or "none", lw=lw, zorder=z))


def arrow(a, b, colour=MUTED, rad=0.0, lw=1.7):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, lw=lw, color=colour,
                                 connectionstyle=f"arc3,rad={rad}", zorder=5))


def text(x, y, s, size=8.5, colour=MUTED, **kw):
    kw.setdefault("va", "center")
    ax.text(x, y, s, fontsize=size, color=colour, zorder=6, **kw)


def head(x, y, s, more=""):
    """A small heading above a part, with an optional muted remark."""
    t = ax.text(x, y, s, fontsize=10, weight="bold", color=INK, va="bottom", zorder=6)
    if more:
        ax.annotate("  " + more, xy=(1, 0), xycoords=t, fontsize=8.5, color=MUTED, va="bottom", zorder=6)


def body(pose, skeleton, ox, oy, scale, colour=None, alpha=1.0, yaw=0.6, fat=1.35, skull=True):
    """One shaded skeleton from src/render.py: the root stands over (ox, oy), `scale` units to the metre."""
    parents, names = skeleton
    p = np.asarray(pose, np.float64) - np.asarray(pose[0], np.float64) * [1, 0, 1]
    items = [(a, b, ra * fat, rb * fat, colour or c) for a, b, ra, rb, c in render.shapes(p, parents, names)]
    if "head" in names:                             # the last item is the head, already full size
        a, b, ra, rb, c = items.pop()
        if skull:
            items.append((a, b, ra / fat, rb / fat, c))
    view, k = render.camera(-yaw), 2                # k: supersampling
    pts = np.concatenate([[a, b] for a, b, *_ in items]) @ view.T
    x0, y0 = pts[:, :2].min(0) - 0.15
    x1, y1 = pts[:, :2].max(0) + 0.15
    px = scale * DPI / 10 * k                       # pixels per metre
    size = (int((y1 - y0) * px), int((x1 - x0) * px), 3)
    on = [render.solid(np.full(size, v, np.float32), items, view, px, (-x0 * px, y1 * px)) for v in (255.0, 0.0)]
    cover = 1 - (on[0] - on[1])[..., :1] / 255      # drawn on white and on black, which gives the coverage
    rgba = np.concatenate([on[1] / 255, cover], -1)
    h, w = size[0] // k * k, size[1] // k * k
    rgba = rgba[:h, :w].reshape(h // k, k, w // k, k, 4).mean((1, 3))
    rgba[..., :3] /= np.maximum(rgba[..., 3:], 1e-6)
    rgba[..., 3] *= alpha
    ax.imshow(np.clip(rgba, 0, 1), extent=(ox + x0 * scale, ox + (x0 + w / px) * scale, oy + (y1 - h / px) * scale, oy + y1 * scale),
              zorder=4, aspect="auto", interpolation="antialiased")


def code_colour(c):
    """A code is three digits in base 4 (the FSQ levels); use them as its colour."""
    return 0.46 + 0.17 * np.array([c % 4, c // 4 % 4, c // 16 % 4])


def codes(ids, x, y, w, h, gap=0.5, size=8.0):
    for k, c in enumerate(np.asarray(ids).reshape(-1)):
        rgb = code_colour(int(c))
        ax.add_patch(FancyBboxPatch((x + k * (w + gap), y), w, h, boxstyle="round,pad=0,rounding_size=0.35",
                                    fc=rgb, ec="none", zorder=4))
        if size:
            light = rgb @ [0.3, 0.59, 0.11] > 0.62
            text(x + k * (w + gap) + w / 2, y + h / 2 - 0.05, str(int(c)), size, INK if light else "white", ha="center")


def funnel(x, y, w, h):
    ax.add_patch(Polygon([(x, y), (x, y + h), (x + w, y + h * 0.68), (x + w, y + h * 0.32)], closed=True,
                         fc=AMBER_FILL, ec=AMBER, lw=1.3, joinstyle="round", zorder=3))


def noise_scale(curve, n):
    """The bridge's noise scale at each frame between two keyframes n frames apart."""
    d = np.arange(n + 1)
    with np.errstate(divide="ignore"):
        q = lambda k: (curve[-1] / curve[np.minimum(k, len(curve) - 1)]) ** 2 - 1
        return 1 / np.sqrt(1 + q(d) + q(n - d))


# ---- generating
ax.text(2, 102.4, "Generating", fontsize=14, weight="bold", color=INK, va="bottom")

# the latent actions, where the two ways in meet
panel(94.3, 67.4, 34.9, 33.6, AMBER_FILL, AMBER)
head(96.5, 98.2, "Latent actions", "4 per 2 s, 64 codes")
for i in range(4):
    codes(A["codes"][i], 96.5, 94.9 - i * 3.05, 7.3, 2.6)
    codes(A["clip_codes"][i], 96.5, 77.9 - i * 3.05, 7.3, 2.6)
text(111.75, 82.6, "or", 9, AMBER, ha="center", weight="bold", style="italic")

# way in 1: prompt -> planner -> prior
head(2, 98.2, "Prompt")
panel(2, 87.3, 22, 10.2, "white", BLUE)
ax.add_patch(Polygon([(6, 87.4), (5, 84.9), (9.5, 87.4)], closed=True, fc="white", ec=BLUE, lw=1.3, zorder=2))
ax.plot([6.2, 9.3], [87.3, 87.3], color="white", lw=2.5, zorder=3)
text(13, 92.4, '"a tired robot\nwarming up, then\ndancing hard"', 9.5, INK, ha="center", style="italic", linespacing=1.35)

head(29, 98.2, "Planner", "one caption per 2 seconds")
for i, c in enumerate(A["captions"]):
    y = 94.9 - i * 3.05
    panel(29, y, 42, 2.6, BLUE_FILL, BLUE, lw=1.0, r=0.5)
    text(30.2, y + 1.25, f"{2 * i} s", 8, BLUE, weight="bold")
    text(34.4, y + 1.25, ", ".join(str(c).split(", ")[:3]), 8.3, INK)

head(76, 98.2, "Prior")
for i in range(5):
    y = 95.8 - i * 2.45
    ax.add_patch(Rectangle((76, y), 13.4, 1.7, fc="#d5d9df", ec="none", zorder=3))
    ax.add_patch(Rectangle((89.7, y), 1.3, 1.7, fc=AMBER, ec="none", zorder=3))
text(82.7, 91.75, "language model", 7.6, INK, ha="center")
text(82.7, 96.6, "frozen", 7.2, MUTED, ha="center")
text(91, 84.7, "trained adapters", 7.6, AMBER, ha="right")
for a, b in ((24.6, 28.4), (71.6, 75.4), (91.6, 95.9)):
    arrow((a, 91.6), (b, 91.6))

# way in 2: a real clip -> action encoder
head(2, 81.3, "Real clip", "any body")
for k, pose in enumerate(A["real"]):
    body(pose, (A["real_parents"], [str(n) for n in A["real_names"]]), 6 + k * 8.9, 68.6, 6.0, colour=GREY)
ax.plot([2.5, 71.5], [68.3, 68.3], color=LINE, lw=0.8, zorder=2)
head(76, 81.3, "Action encoder")
funnel(76, 68.6, 15, 11.9)
for k in range(4):                                  # half-second chunks going in
    ax.plot([77.3, 77.3], [70.2 + k * 2.4, 71.9 + k * 2.4], color=MUTED, lw=3, solid_capstyle="round", zorder=4)
arrow((72.2, 74.5), (75.4, 74.5), AMBER)
arrow((91.6, 74.5), (95.9, 74.5), AMBER)

# what else the generator is given
CY, CH = 41.5, 21.5
head(2, 64.0, "Also given")
panel(2, CY, 19.5, CH, CARD)
text(3.3, 61.1, "Skeleton", 10, INK, weight="bold")
for k, b in enumerate(("100style", "lafan1", "motorica")):
    body(A[b][0], (A[f"{b}_parents"], [str(n) for n in A[f"{b}_names"]]), 5.6 + k * 6.2, 45.6, 6.6, yaw=0.25)
    text(5.6 + k * 6.2, 43.5, f"{len(A[f'{b}_parents'])} joints", 7.4, MUTED, ha="center")

panel(23.5, CY, 19.5, CH, CARD)
text(24.8, 61.1, "Keyframes", 10, INK, weight="bold")
w = noise_scale(A["curve"].astype(np.float64), 59)
xs = np.linspace(27.2, 39.3, 60)
ax.fill_between(xs, 50.3 - 4.6 * w, 50.3 + 4.6 * w, color=AMBER, alpha=0.18, lw=0, zorder=2)
pick = rng.integers(0, 60, 420)
ax.scatter(xs[pick] + rng.normal(0, 0.1, 420), 50.3 + np.clip(rng.normal(0, 0.5, 420), -1, 1) * 4.6 * w[pick],
           s=2.2, color=AMBER, alpha=0.8, linewidths=0, zorder=3)
for k in (0, 1):
    body(A["keys"][k], SMPL, xs[-k], 45.6, 6.6, yaw=0.25)
text(33.25, 43.5, "noise is zero on them", 7.4, MUTED, ha="center")

panel(45, CY, 19.5, CH, CARD)
text(46.3, 61.1, "Sound", 10, INK, weight="bold")
t = np.linspace(0, 4, 900)
env = np.exp(-((t % 1.0) / 0.16))
tx = 46.6 + t * 4.1
ax.plot(tx, 54.6 + 2.3 * env * np.sin(2 * np.pi * 23 * t) * rng.uniform(0.6, 1, len(t)), color=INK, lw=0.7, zorder=3)
ax.plot(tx, 47.0 + 2.3 * (0.3 + 0.7 * env) * np.clip(rng.normal(0, 0.45, len(t)), -1, 1), color=AMBER, lw=0.7, zorder=3)
for b in range(4):
    ax.plot([46.6 + b * 4.1] * 2, [44.4, 57.2], color=LINE, lw=0.8, ls=(0, (2, 2)), zorder=2)
text(63.4, 58.2, "any track", 7.4, MUTED, ha="right")
text(63.4, 50.6, "starting noise", 7.4, AMBER, ha="right")
text(54.75, 43.0, "beats", 7.4, MUTED, ha="center")
arrow((65.1, 52.2), (68.1, 52.2))

# the generator: noise flows into motion
panel(68.5, CY, 60.7, CH, BLUE_FILL, BLUE)
text(70.3, 61.0, "Generator", 11.5, INK, weight="bold")
text(83.6, 60.9, "flow matching, one token per joint per frame", 8.5)
pose = A["robot"][11].astype(np.float64)
for k, s in enumerate(np.linspace(0, 1, 6)):
    mixed = s * pose + (1 - s) * (np.array([pose[0, 0], 0.9, pose[0, 2]]) + rng.normal(0, 0.42, pose.shape))
    mixed[0, [0, 2]] = pose[0, [0, 2]]
    body(mixed, SMPL, 76 + k * 9.3, 45.4 if k else 47.6, 6.6 if k else 5.4, alpha=0.5 + 0.5 * s, colour=GREY if s < 0.15 else None, skull=s > 0.7)
arrow((75, 43.4), (124, 43.4), LINE, lw=1.2)
text(71.2, 43.4, "noise", 7.8)
text(124.6, 43.4, "motion", 7.8)
arrow((111.75, 67.2), (111.75, 63.4), AMBER, lw=1.9)

# ---- training
ax = axes(-17, 11, 0)
panel(0.8, -16.2, 128.4, 26.6, BAND, z=0)
ax.text(2.6, 6.4, "Training", fontsize=14, weight="bold", color=INK, va="bottom")
text(17.5, 7.5, "three stages, no retargeting", 9.5)

head(2.6, 2.4, "1  Generator and action encoder, together")
for k, b in enumerate(("real", "100style", "lafan1", "motorica")):
    body(A[b][0 if b != "real" else 1], (A[f"{b}_parents"], [str(n) for n in A[f"{b}_names"]]), 4.6 + k * 3.7, -12.6, 4.2, colour=GREY, yaw=0.3)
arrow((17.6, -9.4), (19.6, -9.4))
funnel(20, -12.2, 5, 5.6)
arrow((25.4, -9.4), (27.4, -9.4), AMBER)
codes(A["codes"][2], 27.8, -10.3, 1.7, 1.8, gap=0.2, size=0)
arrow((35.7, -9.4), (37.7, -9.4), AMBER)
panel(38.1, -12.0, 4.6, 5.2, BLUE_FILL, BLUE, r=0.7, z=3)
arrow((43.1, -9.4), (45.1, -9.4))
body(A["robot"][9], SMPL, 47.2, -12.6, 4.2, yaw=0.3)
text(4.0, -1.2, "45 hours, five datasets, each on its own skeleton", 8)

head(52.5, 2.4, "2  Keyframe bridge")
c = A["curve"].astype(np.float64)
px, py, pw, ph = 55.5, -12.6, 27, 8.6
fx = px + np.arange(len(c)) / (len(c) - 1) * pw
ax.fill_between(fx, py, py + c / c.max() * ph, color=AMBER, alpha=0.2, lw=0, zorder=2)
ax.plot(fx, py + c / c.max() * ph, color=AMBER, lw=1.8, zorder=3)
ax.plot([px, px + pw], [py, py], color=LINE, lw=0.9, zorder=2)
ax.plot([px, px], [py, py + ph], color=LINE, lw=0.9, zorder=2)
for f, s in ((0, "keyframe"), (30, "+1 s"), (59, "+2 s")):
    text(px + f / 59 * pw, py - 1.3, s, 7.6, MUTED, ha="center")
text(px - 0.7, py + ph - 0.4, "noise", 7.6, AMBER, ha="right")
text(53.9, -1.2, "noise scale measured on real motion", 8)

head(88.5, 2.4, "3  Prior")
for i, (name, v) in enumerate((("speed", 0.92), ("travel", 0.2), ("height", 0.55), ("reach", 0.8), ("arms / legs", 0.45))):
    y = -5.4 - i * 1.75
    text(89.9, y, name, 7.6, MUTED)
    ax.add_patch(Rectangle((98.2, y - 0.45), 6.6, 0.9, fc="#dfe3e8", ec="none", zorder=2))
    ax.add_patch(Rectangle((98.2, y - 0.45), 6.6 * v, 0.9, fc=BLUE, ec="none", zorder=3))
arrow((105.3, -9.4), (107.3, -9.4))
panel(107.7, -11.5, 11.2, 4.2, BLUE_FILL, BLUE, lw=1.0, r=0.5, z=3)
text(113.3, -9.4, '"hip-hop dance,\nvery fast"', 7.6, INK, ha="center", linespacing=1.25)
arrow((119.3, -9.4), (121.3, -9.4), AMBER)
codes(A["codes"][2], 121.6, -10.3, 1.6, 1.8, gap=0.15, size=0)
text(89.9, -1.2, "measured kinematics name each window", 8)

out = os.path.join(HERE, "method.png")
fig.savefig(out, facecolor="white")
print("wrote", out)
