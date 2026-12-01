"""Render motion as a skeleton animation, one panel per clip, to GIF or MP4.

    python src/render.py results/a.npz results/b.npz --labels "prompt A" "prompt B" --out docs/demo.gif
    python src/render.py results/x.npz --real aistpp:1:0 --labels "real clip" "generated" --out docs/x.gif

Inputs are the .npz files written by src/generate.py (world-space `joints`
[N,J,3] in metres with y up, `parents`, `names`). `--real dataset:index:start`
adds a panel with a real clip from the training store, placed first.

All panels share one scale, and each keeps a fixed camera over its own floor
area, so travelling shows as travelling. Left limbs are drawn in one colour and
right limbs in another. GIF uses Pillow, and MP4 requires FFmpeg.
"""
import argparse, json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

INK, LEFT, RIGHT, FLOOR = "#30343b", "#d1495b", "#2e86ab", "#c9ced6"


def load_clip(path):
    """An .npz from generate.py. `file.npz:real` shows the real clip stored beside an in-between."""
    key = "joints"
    if path.endswith(":real"):
        path, key = path[:-5], "real_joints"
    d = np.load(path)
    return d[key], d["parents"], [str(n) for n in d["names"]]


def real_clip(spec, seconds, root="data/processed/unified"):
    dataset, index, start = spec.split(":")
    seqs = [e for e in json.load(open(f"{root}/packed/index.json"))["sequences"] if e["dataset"] == dataset]
    d = np.load(f"{root}/{dataset}/{seqs[int(index)]['name']}.npz")
    s = int(start)
    names = [str(n) for n in d["names"]]
    J = d["joints"][s:s + int(seconds * 30)].astype(np.float64)
    J[..., [0, 2]] -= J[0, 0, [0, 2]]                 # start at the origin facing +z, like generated clips
    across = J[0, names.index("l_hip")] - J[0, names.index("r_hip")]
    fwd = np.cross(across, [0.0, 1.0, 0.0])
    c, sn = np.cos(-np.arctan2(fwd[0], fwd[2])), np.sin(-np.arctan2(fwd[0], fwd[2]))
    return J @ np.array([[c, 0.0, sn], [0.0, 1.0, 0.0], [-sn, 0.0, c]]).T, d["parents"], names


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--real", default=None, help="dataset:index:start_frame")
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--fps", type=int, default=15, help="Output frame rate; motion is sampled at 30 fps")
    ap.add_argument("--ffmpeg", default="ffmpeg", help="Encoder executable for MP4 output")
    ap.add_argument("--size", type=float, default=3.2, help="inches per panel")
    ap.add_argument("--marks", type=int, nargs="*", default=[],
                    help="frames to hold in view as faint 'keyframe' ghosts (e.g. 0 59)")
    args = ap.parse_args()

    panels = ([real_clip(args.real, args.seconds)] if args.real else []) + [load_clip(c) for c in args.clips]
    n_frames = min(int(args.seconds * 30), min(len(p[0]) for p in panels))
    panels = [(J[:n_frames], par, names) for J, par, names in panels]
    labels = args.labels or [os.path.basename(c)[:-4] for c in ([args.real] if args.real else []) + args.clips]
    if args.fps <= 0:
        ap.error("Output frame rate must be positive")
    step = max(1, round(30 / args.fps))

    # one scale for every panel: the largest floor extent, and at least a body height
    half = max(max(np.ptp(J[:, 0, 0]), np.ptp(J[:, 0, 2])) for J, _, _ in panels) / 2 + 0.7
    half = max(half, 1.3)                          # never closer than a body length either side
    top = max(J[..., 1].max() for J, _, _ in panels) + 0.1
    fig = plt.figure(figsize=(args.size * len(panels), args.size * 1.15), facecolor="white")
    artists = []
    for k, ((J, parents, names), label) in enumerate(zip(panels, labels)):
        ax = fig.add_subplot(1, len(panels), k + 1, projection="3d")
        cx, cz = (J[:, 0, 0].max() + J[:, 0, 0].min()) / 2, (J[:, 0, 2].max() + J[:, 0, 2].min()) / 2
        ax.set_xlim(cx - half, cx + half); ax.set_ylim(cz - half, cz + half); ax.set_zlim(0, max(top, 2 * half * 0.6))
        ax.set_box_aspect((1, 1, max(top, 2 * half * 0.6) / (2 * half)), zoom=1.5)
        ax.view_init(elev=14, azim=-62)
        ax.set_axis_off()
        g = np.linspace(-half, half, 9)
        for v in g:                                    # floor grid
            ax.plot([cx + v, cx + v], [cz - half, cz + half], [0, 0], color=FLOOR, lw=0.5)
            ax.plot([cx - half, cx + half], [cz + v, cz + v], [0, 0], color=FLOOR, lw=0.5)
        ax.set_title(label, fontsize=9, color=INK, y=0.94, wrap=True)
        bones = [(j, int(parents[j])) for j in range(1, len(parents))]
        colour = [LEFT if names[j].startswith("l_") else RIGHT if names[j].startswith("r_") else INK
                  for j, _ in bones]
        for f in args.marks:                           # faint ghosts of the given poses
            if f < len(J):
                for (j, p) in bones:
                    ax.plot(*[[J[f, j, a], J[f, p, a]] for a in (0, 2, 1)], color="#9aa1ab", lw=1.2, alpha=0.6)
        lines = [ax.plot([], [], [], color=c, lw=2.0, solid_capstyle="round")[0] for c in colour]
        trail, = ax.plot([], [], [], color=FLOOR, lw=1.5)
        artists.append((J, bones, lines, trail))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0)

    def draw(t):
        out = []
        for J, bones, lines, trail in artists:
            for (j, p), ln in zip(bones, lines):
                ln.set_data_3d([J[t, j, 0], J[t, p, 0]], [J[t, j, 2], J[t, p, 2]], [J[t, j, 1], J[t, p, 1]])
            trail.set_data_3d(J[:t + 1, 0, 0], J[:t + 1, 0, 2], np.zeros(t + 1))
            out += lines + [trail]
        return out

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if args.out.endswith(".mp4"):
        if 30 % args.fps:
            ap.error("MP4 frame rate must divide the 30 fps motion rate")
        matplotlib.rcParams["animation.ffmpeg_path"] = args.ffmpeg
        writer = FFMpegWriter(fps=args.fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-threads", "2"])
    else:
        writer = PillowWriter(fps=args.fps)
    FuncAnimation(fig, draw, frames=range(0, n_frames, step), blit=False).save(args.out, writer=writer, dpi=80)
    print(f"wrote {args.out}: {len(panels)} panels, {n_frames / 30:.1f} s, {os.path.getsize(args.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
