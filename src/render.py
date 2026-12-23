"""Render motion as a shaded skeleton animation, one panel per clip, to GIF or MP4.

    python src/render.py results/a.npz results/b.npz --labels "prompt A" "prompt B" --out results/demo.gif
    python src/render.py results/x.npz --real aistpp:1:0 --labels "real clip" "generated | seed 1" --out results/x.gif

Inputs are .npz files written by src/generate.py. `--real dataset:index:start` adds a
panel with a real clip, placed first. A label may carry a smaller note after "|".
All panels share one scale. The camera pans along with a figure that would leave its
panel; the floor, the path and the faint earlier poses show how far it has gone.
GIF needs only Pillow; MP4 requires FFmpeg.
"""
import argparse, json, os, subprocess
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

INK, LEFT, RIGHT, AMBER = (52, 58, 70), (226, 78, 98), (38, 132, 190), (224, 152, 38)
MUTED, GRID, PAPER = (112, 121, 135), (190, 199, 212), (255, 255, 255)
SS = 2                                             # supersampling
LIGHT = np.array([-0.45, 0.72, 0.53]) / np.linalg.norm([-0.45, 0.72, 0.53])
ELEV = np.radians(13)
RADII = dict(hip=.034, knee=.036, ankle=.028, toe=.022, spine=.036, neck=.026, collar=.026,
             shoulder=.030, elbow=.027, wrist=.021, hand=.018, pelvis=.042, head=.026)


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


def camera(yaw):
    """Rows: screen right, screen up, towards the viewer. Yaw 0 faces a figure that faces +z."""
    s, c, se, ce = np.sin(yaw), np.cos(yaw), np.sin(ELEV), np.cos(ELEV)
    return np.array([[c, 0, -s], [-s * se, ce, -c * se], [s * ce, se, c * ce]])


def side_colour(name):
    return LEFT if name.startswith("l_") else RIGHT if name.startswith("r_") else INK


def radius(name):
    return RADII[name.split("_")[-1].rstrip("0123456789")]


def shapes(pose, parents, names):
    """The solid parts of one skeleton: tapered rods, joint balls and a head."""
    out = []
    for j, p in enumerate(parents):
        r, colour = radius(names[j]), side_colour(names[j])
        if p >= 0:
            out.append((pose[p], pose[j], 0.62 * radius(names[p]), 0.62 * r, colour))
        out.append((pose[j], pose[j], r, r, colour))
    if "head" in names:
        h, n = pose[names.index("head")], pose[names.index("neck")]
        up = (h - n) / (np.linalg.norm(h - n) + 1e-9)
        out.append((h + 0.045 * up, h + 0.085 * up, 0.078, 0.078, INK))
    return out


def solid(canvas, items, view, scale, origin, tint=0.0, alpha=1.0):
    """Draw lit, depth-sorted rounded cones over a float RGB canvas."""
    H, W = canvas.shape[:2]
    depth = np.full((H, W), -np.inf, np.float32)
    layer = canvas.copy() if alpha < 1 else canvas
    for a, b, ra, rb, colour in items:
        a, b = view @ a * scale, view @ b * scale
        ax, ay, bx, by = origin[0] + a[0], origin[1] - a[1], origin[0] + b[0], origin[1] - b[1]
        ra, rb = ra * scale, rb * scale
        r = max(ra, rb) + 1
        x0, x1 = int(max(0, min(ax, bx) - r)), int(min(W, max(ax, bx) + r + 2))
        y0, y1 = int(max(0, min(ay, by) - r)), int(min(H, max(ay, by) + r + 2))
        if x0 >= x1 or y0 >= y1:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
        dx, dy = bx - ax, by - ay
        t = np.clip(((X - ax) * dx + (Y - ay) * dy) / (dx * dx + dy * dy + 1e-6), 0, 1)
        rad = ra + (rb - ra) * t
        nx, ny = (X - ax - t * dx) / rad, (Y - ay - t * dy) / rad
        nz2 = 1 - nx * nx - ny * ny
        nz = np.sqrt(np.maximum(nz2, 0))
        z = a[2] + (b[2] - a[2]) * t + rad * nz
        near = (nz2 > 0) & (z > depth[y0:y1, x0:x1])
        lit = np.clip(nx * LIGHT[0] - ny * LIGHT[1] + nz * LIGHT[2], -1, 1)
        shade = (0.62 + 0.46 * np.maximum(lit, 0) - 0.16 * np.maximum(-lit, 0))[..., None]
        gloss = (110 * np.maximum(lit, 0) ** 26)[..., None]
        rgb = np.array(colour, np.float32) * shade + gloss
        rgb = rgb + (np.array([224, 229, 237], np.float32) - rgb) * tint
        layer[y0:y1, x0:x1][near] = np.clip(rgb, 0, 255)[near]
        depth[y0:y1, x0:x1][near] = z[near]
    if alpha < 1:
        hit = depth > -np.inf
        canvas[hit] = canvas[hit] * (1 - alpha) + layer[hit] * alpha
    return canvas


class Panel:
    def __init__(self, clip, label, size, scale, fps, marks, yaw, font):
        J, self.parents, self.names = clip
        self.J = J - [0, np.percentile(J[..., 1].min(1), 10) - 0.03, 0]     # feet on the floor
        self.title, _, self.note = (s.strip() for s in label.partition("|"))
        self.w, self.h = size[0] * SS, size[1] * SS
        self.scale, self.fps, self.marks, self.font = float(scale * SS), fps, marks, font
        root = self.J[:, 0].copy(); root[:, 1] = 0
        go = root[-1] - root[0]
        if yaw is None:                             # look across the path of a figure that travels
            yaw = np.radians(28) if np.linalg.norm(go) < 1.2 else np.arctan2(-go[2], go[0]) + np.radians(32)
            if np.cos(yaw) < 0 and np.linalg.norm(go) >= 1.2:
                yaw += np.pi - np.radians(64)
        self.view = camera(yaw)
        # pan smoothly, and only if the whole path does not fit
        across = root @ self.view[0]
        if np.ptp(across) * self.scale > 0.34 * self.w or np.ptp(root @ self.view[1]) * self.scale > 0.2 * self.h:
            k = np.hanning(2 * 24 + 3)[1:-1]
            pad = np.pad(root, ((24, 24), (0, 0)), mode="edge")
            self.look = np.stack([np.convolve(pad[:, a], k / k.sum(), "valid") for a in range(3)], 1)
        else:
            self.look = np.repeat(((root.max(0) + root.min(0)) / 2)[None], len(root), 0)
        self.root = root
        # earlier poses left behind, one per 0.9 m travelled
        self.stops, last = [], root[0]
        for f in range(len(root)):
            if f == 0 or np.linalg.norm(root[f] - last) > 0.9:
                self.stops.append(f); last = root[f]

    def at(self, t):
        """Linear interpolation, so the output rate need not divide 30."""
        i = min(int(t), len(self.J) - 1); j = min(i + 1, len(self.J) - 1)
        return self.J[i] + (t - i) * (self.J[j] - self.J[i]), self.look[i] + (t - i) * (self.look[j] - self.look[i])

    def draw(self, t):
        W, H = self.w, self.h
        pose, look = self.at(t)
        shift = self.view @ look * self.scale
        origin = (W / 2 - shift[0], H * 0.80 + shift[1])
        def to(p):
            q = np.asarray(p) @ self.view.T * self.scale
            return np.stack([origin[0] + q[..., 0], origin[1] - q[..., 1]], -1)

        # floor: a grid that fades out around the point looked at
        img = Image.new("RGB", (W, H), PAPER)
        d = ImageDraw.Draw(img)
        reach, cell = 0.52 * W / self.scale, 0.5
        for a, b in ((0, 2), (2, 0)):
            for v in np.arange(np.floor((look[a] - reach) / cell), np.ceil((look[a] + reach) / cell) + 1) * cell:
                u = np.linspace(-1, 1, 29)
                line = np.zeros((29, 3)); line[:, a] = v; line[:, b] = look[b] + u * reach
                s = to(line)
                for k in range(28):
                    mid = (line[k] + line[k + 1]) / 2 - look
                    f = np.clip(1.15 - np.hypot(mid[0], mid[2]) / reach * 1.15, 0, 1) ** 0.8
                    f = round(f * 8) / 8
                    if f > 0:
                        d.line([*s[k], *s[k + 1]], width=SS, fill=tuple(int(255 + (c - 255) * f) for c in GRID))
        i = int(t)
        if np.ptp(self.root, axis=0).max() > 0.6 and i > 1:          # the path on the floor
            path = to(self.root[:i + 1])
            d.line([tuple(p) for p in path], fill=(176, 186, 200), width=2 * SS, joint="curve")

        # contact shadow, softer for parts further from the floor
        mask = Image.new("L", (W, H), 0)
        m = ImageDraw.Draw(mask)
        for j, p in enumerate(self.parents):
            if p < 0:
                continue
            a, b = pose[p].copy(), pose[j].copy()
            strength = int(190 * np.exp(-1.5 * max(0, (a[1] + b[1]) / 2)) + 34)
            for q in (a, b):
                q[:] = (q + 0.12 * q[1] * (self.view[0] - 0.5 * self.view[2])) * [1, 0, 1]
            m.line([*to(a), *to(b)], fill=strength, width=int(0.085 * self.scale), joint="curve")
        small = mask.resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(0.022 * self.scale / 4 + 1))
        shadow = np.asarray(small.resize((W, H), Image.BILINEAR), np.float32)[..., None] / 255
        c = np.asarray(img, np.float32)
        c = c * (1 - 0.40 * shadow) + np.array([70, 84, 112], np.float32) * 0.40 * shadow

        for f in self.marks:                                          # keyframes stay in view
            if f < len(self.J):
                c = solid(c, shapes(self.J[f], self.parents, self.names), self.view, self.scale, origin, 0.58, 0.62)
        if not self.marks and len(self.stops) > 1:
            for f in self.stops:
                age = (t - f) / 30
                if 0.25 < age < 4:
                    c = solid(c, shapes(self.J[f], self.parents, self.names), self.view, self.scale, origin,
                              0.62, 0.55 * np.clip((age - 0.25) * 3, 0, 1) * np.clip((4 - age) / 2, 0, 1))

        # tapering trails behind the hands and feet
        img = Image.fromarray(np.clip(c, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(img)
        back = [t - k * 0.75 for k in range(15) if t - k * 0.75 >= 0]
        past = [to(self.at(b)[0]) for b in back]
        for name in ("l_wrist", "r_wrist", "l_ankle", "r_ankle"):
            j, colour = self.names.index(name), side_colour(name)
            for k in range(len(past) - 1, 0, -1):
                f = round(0.55 * (1 - k / 15), 2)
                fill = tuple(int(255 + (v - 255) * f) for v in colour)
                w = max(1, int(0.034 * self.scale * (1 - k / 15)))
                d.line([*past[k][j], *past[k - 1][j]], fill=fill, width=w)
                d.ellipse([past[k][j][0] - w / 2, past[k][j][1] - w / 2, past[k][j][0] + w / 2, past[k][j][1] + w / 2], fill=fill)
        c = solid(np.asarray(img, np.float32).copy(), shapes(pose, self.parents, self.names), self.view, self.scale, origin)
        img = Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)).resize((W // SS, H // SS), Image.LANCZOS)
        self.overlay(ImageDraw.Draw(img), t)
        return img

    def overlay(self, d, t):
        """Label above, timeline below."""
        w, h, s = self.w // SS, self.h // SS, self.w / SS / 400
        d.text((w / 2, 0.052 * h), self.title, font=self.font(20 * s, True), fill=INK, anchor="mm")
        if self.note:
            d.text((w / 2, 0.052 * h + 25 * s), self.note, font=self.font(16 * s), fill=MUTED, anchor="mm")
        x0, x1, y, n = 0.2 * w, 0.8 * w, h - 20 * s, len(self.J) - 1
        d.line([x0, y, x1, y], fill=(222, 227, 235), width=max(2, round(3 * s)))
        x = x0 + (x1 - x0) * t / n
        d.line([x0, y, x, y], fill=(150, 161, 178), width=max(2, round(3 * s)))
        for f in self.marks:
            m, r = x0 + (x1 - x0) * f / n, 6.5 * s
            d.polygon([(m, y - r), (m + r, y), (m, y + r), (m - r, y)], fill=AMBER)
        r = 4.5 * s
        d.ellipse([x - r, y - r, x + r, y + r], fill=INK)


def fonts(path):
    """A size -> font lookup. Without --font, Matplotlib's bundled DejaVu Sans is used."""
    def get(size, bold=False):
        if path is None:
            from matplotlib import font_manager
            name = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))
            return ImageFont.truetype(name, round(size * 0.92))
        font = ImageFont.truetype(path, round(size))
        try:
            font.set_variation_by_name("SemiBold" if bold else "Regular")
        except OSError:                             # not a variable font
            pass
        return font
    return get


PANELS = []


def frame(t):
    parts = [p.draw(t) for p in PANELS]
    out = Image.new("RGB", (sum(p.width for p in parts), parts[0].height), PAPER)
    x = 0
    for p in parts:
        out.paste(p, (x, 0)); x += p.width
    return out


def save_gif(frames, out, fps, hold):
    """One palette for the whole clip, so colours do not flicker."""
    pick = frames[::max(1, len(frames) // 10)]
    sheet = Image.new("RGB", (pick[0].width, pick[0].height * len(pick)))
    for k, f in enumerate(pick):
        sheet.paste(f, (0, k * f.height))
    palette = sheet.quantize(255, method=Image.MEDIANCUT, dither=Image.NONE)
    entries = (palette.getpalette() + [0] * 768)[:765] + [255] * 3
    flat = []
    for f in frames:
        q = np.array(f.quantize(palette=palette, dither=Image.NONE))
        q[np.asarray(f).min(-1) == 255] = 255       # the last entry keeps the background pure white
        flat.append(Image.fromarray(q))
        flat[-1].putpalette(entries)
    ms = [round(100 / fps) * 10] * len(flat)
    ms[-1] += int(hold * 1000)
    flat[0].save(out, save_all=True, append_images=flat[1:], duration=ms, loop=0, optimize=False, disposal=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--real", default=None, help="dataset:index:start_frame")
    ap.add_argument("--labels", nargs="*", default=None, help='one per panel, "title" or "title | note"')
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--fps", type=int, default=25, help="output frame rate; GIF timing is exact at 10, 20, 25 or 50")
    ap.add_argument("--hold", type=float, default=0.0, help="extra seconds on the last GIF frame")
    ap.add_argument("--ffmpeg", default="ffmpeg", help="encoder executable for MP4 output")
    ap.add_argument("--size", type=int, nargs=2, default=(400, 440), metavar=("W", "H"), help="pixels per panel")
    ap.add_argument("--zoom", type=float, default=1.0)
    ap.add_argument("--yaw", type=float, default=None, help="camera angle in degrees (default: automatic)")
    ap.add_argument("--marks", type=int, nargs="*", default=[],
                    help="frames to hold in view as faint 'keyframe' ghosts (e.g. 0 59)")
    ap.add_argument("--font", default=None, help="a .ttf for the labels")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    if args.fps <= 0:
        ap.error("Output frame rate must be positive")

    clips = ([real_clip(args.real, args.seconds)] if args.real else []) + [load_clip(c) for c in args.clips]
    if not clips:
        ap.error("Give at least one clip or --real")
    n = min(int(args.seconds * 30), min(len(c[0]) for c in clips))
    clips = [(J[:n].astype(np.float64), par, names) for J, par, names in clips]
    labels = args.labels or [os.path.basename(c)[:-4] for c in ([args.real] if args.real else []) + args.clips]
    if len(labels) != len(clips):
        ap.error(f"{len(clips)} panels need {len(clips)} labels")
    top = max(J[..., 1].max() for J, _, _ in clips) + 0.15
    scale = args.zoom * min(0.66 * args.size[1] / top, args.size[0] / 1.75)
    yaw = None if args.yaw is None else np.radians(args.yaw)
    PANELS[:] = [Panel(c, l, args.size, scale, args.fps, args.marks, yaw, fonts(args.font)) for c, l in zip(clips, labels)]

    times = np.arange(0, n - 1 + 1e-6, 30 / args.fps)
    with Pool(args.jobs) as pool:                   # forked, so the workers share PANELS
        frames = pool.map(frame, times, chunksize=4)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if args.out.endswith(".mp4"):
        w, h = frames[0].size
        cmd = [args.ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(args.fps),
               "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "2", args.out]
        subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)
    else:
        save_gif(frames, args.out, args.fps, args.hold)
    print(f"wrote {args.out}: {len(clips)} panels, {n / 30:.1f} s, {os.path.getsize(args.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
