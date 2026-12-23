"""Paired beat-shaped noise with track specificity and motion-quality controls."""
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_common import (CLIP, Evaluation, noise_for, parser, position_metrics, resample,
                         sample, sequence_ids)
from dataset import decode
from kinematics import lowpass
from language import beat_features
from train import feature_mask
from eval_common import write_rows

BEAT = 34
LAGS = np.arange(-10, 11)
SIN, COS = 37, 38          # beat-phase channels of the audio features


def bounce(joints):
    """Pelvis vertical velocity per frame, z-scored over the clip. joints [T,J,3]."""
    y = lowpass(joints[:, 0, 1])
    v = np.gradient(y)
    return (v - v.mean()) / (v.std() + 1e-9)


def lock_depth(signals, beats):
    """Beat-triggered average depth, pooled over one sequence's windows.

    signals, beats: lists of [T] arrays (one per window). Returns max-min of the
    mean signal across lags around each beat; larger means more tightly locked.
    """
    acc = []
    for s, b in zip(signals, beats):
        for t in np.flatnonzero(b):
            if 10 <= t < len(s) - 10:
                acc.append(s[t + LAGS])
    return float(np.ptp(np.mean(acc, 0))) if len(acc) >= 6 else np.nan


def speed_signal(j, idx=None):
    """z-scored, low-passed mean joint speed for a clip. j [T,J,3] numpy."""
    p = lowpass(j if idx is None else j[:, idx])
    v = np.linalg.norm(np.gradient(p, axis=0), axis=-1).mean(1)
    return (v - v.mean()) / (v.std() + 1e-9)


def bounce_signal(joints):
    """z-scored, low-passed pelvis vertical velocity per window. [W,T,J,3] -> [W,T-2]."""
    y = joints[:, :, 0, 1]
    y = F.avg_pool1d(y[:, None], 5, 1, 2, count_include_pad=False)[:, 0]
    v = y[:, 2:] - y[:, :-2]
    return (v - v.mean(1, keepdim=True)) / (v.std(1, keepdim=True) + 1e-6)


def shift_frames(x, delta):
    """Delay each window by its own whole number of frames, holding the edge frame."""
    T = x.shape[1]
    idx = (torch.arange(T, device=x.device)[None] + delta[:, None]).clamp(0, T - 1)
    return torch.gather(x, 1, idx.view(*idx.shape, *([1] * (x.dim() - 2))).expand_as(x))


@torch.no_grad()
def phase_align(x, batch, stats, audio, max_shift=8):
    """Delay each window by up to max_shift frames so all share one beat phase.

    Generated windows already bounce but lack a common phase. This measures each
    window's phase against the beat and shifts it to the sequence's common phase.
    Only timing changes; there are no network passes or gradients.
    """
    v = bounce_signal(decode(x, stats, batch["offsets"], batch["parents"]))
    s, c = audio[:, 1:-1, SIN], audio[:, 1:-1, COS]
    ph = torch.complex(c - c.mean(), -(s - s.mean()))               # exp(-i*theta), centred
    deltas = torch.arange(-max_shift, max_shift + 1, device=x.device)
    # a[w, d]: projection of window w, delayed by d, onto the beat phasor
    a = torch.stack([(shift_frames(v, torch.full((len(v),), int(d), device=x.device)) * ph).mean(1)
                     for d in deltas], 1)
    choice = torch.full((len(v),), max_shift, device=x.device)      # start from zero delay
    for _ in range(3):
        cur = a[torch.arange(len(v)), choice]
        u = cur.sum() / cur.sum().abs().clamp(min=1e-8)             # the common phase
        score = (a * u.conj()).real - 0.002 * deltas.abs()[None]
        choice = score.argmax(1)
    return shift_frames(x, deltas[choice]), deltas[choice]


def tempo_band(signals, beats, lo=0.85, hi=1.15, nfft=256):
    """Share of the bounce's power near a track's beat frequency.

    signals: list of [T] windows; beats: list of [T] beat one-hots for the track.
    """
    gaps = np.concatenate([np.diff(np.flatnonzero(b)) for b in beats if b.sum() >= 2] or [[]])
    if len(gaps) < 2:
        return np.nan, np.nan
    f = 1.0 / np.median(gaps)                                       # cycles per frame
    P = np.mean([np.abs(np.fft.rfft(s * np.hanning(len(s)), nfft)) ** 2 for s in signals], 0)
    fr = np.fft.rfftfreq(nfft)
    band = (fr >= lo * f) & (fr <= hi * f)
    total = (fr >= 0.5 / 30) & (fr <= 6.0 / 30)
    return float(P[band].sum() / P[total].sum()), f * 30 * 60


def sound_noise(audio, proj, fm):
    """Audio [W,T,C] -> a noise-shaped tensor [W,T,J,9] with unit variance per channel.

    Standardised over the WHOLE sequence, not per window, so the same sound gives
    the same value wherever it occurs.
    """
    g = (audio @ proj).view(*audio.shape[:2], *fm.shape[2:])
    g = (g - g.mean((0, 1), keepdim=True)) / (g.std((0, 1), keepdim=True) + 1e-6)
    return g * fm


def self_similarity(x):
    """Cosine self-similarity of a [N,D] sequence, features standardised over time."""
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
    return x @ x.T


def symmetry(motion, audio, gap=15):
    """Correlation between the motion's and the music's self-similarity, ignoring
    frames closer than `gap` (neighbouring frames are similar in both trivially)."""
    A, M = self_similarity(audio), self_similarity(motion)
    i, j = np.triu_indices(len(A), gap)
    return float(np.corrcoef(A[i, j], M[i, j])[0, 1])


def read_tracks(root):
    paths = {"aistpp": root / "audio_30fps", "finedance": root / "unified/audio/finedance",
             "motorica": root / "unified/audio/motorica"}
    tracks = {}
    for dataset, path in paths.items():
        if not path.is_dir():
            raise FileNotFoundError(path)
        tracks[dataset] = {file.stem: beat_features(np.load(file)) for file in sorted(path.glob("*.npy"))}
    return tracks


def track_signature(clip):
    beats = clip.reshape(-1, clip.shape[-1])[:, BEAT].nonzero()[0]
    interior = int(clip[:, 10:-10, BEAT].sum())
    bpm = 1800 / np.median(np.diff(beats)) if len(beats) >= 2 else np.nan
    return float(bpm), interior


def candidates(ev, dataset, ids, tracks):
    entries = ev.store.seqs
    pool = sorted({entries[seq]["music"] for seq in ids} & tracks.keys())
    for seq in ids:
        music = entries[seq]["music"]
        if music not in tracks:
            continue
        lead = min(entries[seq]["length"], len(tracks[music]))
        donors = [key for key in pool if key != music and len(tracks[key]) >= 2 * CLIP]
        if not donors or lead < 2 * CLIP:
            continue
        seed = ev.args.track_seed
        rng = np.random.default_rng([seed, seq])
        options = []
        for donor in donors:
            rate = min(lead, len(tracks[donor]))
            n = min(ev.args.windows, rate // CLIP)
            start = int(rng.integers(0, rate - n * CLIP + 1))
            sl = slice(start, start + n * CLIP)
            own = tracks[music][sl].reshape(n, CLIP, -1)
            wrong = tracks[donor][sl].reshape(n, CLIP, -1)
            if not own[:, :, 37:39].std() or not wrong[:, :, 37:39].std():
                continue
            own_bpm, own_beats = track_signature(own)
            donor_bpm, donor_beats = track_signature(wrong)
            bpm_gap = abs(own_bpm - donor_bpm) if np.isfinite(own_bpm + donor_bpm) else np.inf
            count_gap = abs(own_beats - donor_beats)
            valid = min(own_beats, donor_beats) >= 6
            matched = valid and bpm_gap <= 10 and count_gap <= 2
            fallback = "matched" if matched else "nearest_valid" if valid else "insufficient_interior_beats"
            rank = (matched, valid, -bpm_gap / 10 - count_gap / 2, n, rng.random())
            fields = dict(track_seed=seed, donor_fallback=fallback, own_plan_bpm=own_bpm,
                          donor_plan_bpm=donor_bpm, own_plan_beats=own_beats, donor_plan_beats=donor_beats,
                          donor_same_track=0, donor_split=entries[seq]["split"],
                          donor_same_label=int(any(entries[i]["music"] == donor and
                                                   entries[i]["label"] == entries[seq]["label"] for i in ids)))
            options.append((rank, n, start, donor, own, wrong, fields))
        if options:
            _, n, start, donor, own, wrong, fields = max(options, key=lambda x: x[0])
            yield seq, [(seq, start + k * CLIP) for k in range(n)], donor, own, wrong, fields


def beat_plan(ev, audio):
    from collections import Counter
    full = dict(sequence_ids(ev.store, ev.args.split))
    for dataset, ids in sequence_ids(ev.store, ev.args.split, ev.args.max_seqs):
        if dataset not in audio:
            continue
        plans = [r for r in candidates(ev, dataset, full[dataset], audio[dataset]) if r[0] in ids]
        uses = Counter(plan[2] for plan in plans)
        for seq, items, donor, own, wrong, fields in plans:
            yield dataset, seq, items, donor, own, wrong, fields | {"donor_uses": uses[donor]}


def score(j, batch, references):
    jn = j.cpu().numpy()
    feet = batch["feet"].cpu().numpy()
    n = int(batch["jmask"][0].sum())
    pose = (jn[:, :, :n] - jn[:, :, :1]).reshape(-1, n * 3)
    signals = {"bounce": [bounce(p) for p in jn],
               "foot": [speed_signal(p, f) for p, f in zip(jn, feet)],
               "body": [speed_signal(p[:, :n]) for p in jn]}
    body = signals["body"]
    minima = [np.flatnonzero((v[1:-1] < v[:-2]) & (v[1:-1] < v[2:])) + 1 for v in body]
    result = dict(motion_beats_per_second=sum(map(len, minima)) / (len(jn) * CLIP / 30))
    for label, audio in references.items():
        ref = audio[:, :, BEAT]
        for name, series in signals.items():
            result[f"{name}_lock_{label}"] = lock_depth(series, ref)
        result[f"tempo_power_{label}"], result[f"bpm_{label}"] = tempo_band(signals["bounce"], ref)
        result[f"symmetry_{label}"] = symmetry(pose, audio[:, :, :35].reshape(-1, 35))
        beat_matches = [np.exp(-np.min(np.abs(b[:, None] - m), axis=1) ** 2 / 18)
                        for m, row in zip(minima, ref) if len(m) and len(b := np.flatnonzero(row))]
        result[f"bas_{label}"] = float(np.concatenate(beat_matches).mean()) if beat_matches else np.nan
        result[f"interior_beats_{label}"] = int(ref[:, 10:-10].sum())
        result[f"audio_beats_per_second_{label}"] = float(ref.sum() / (len(jn) * CLIP / 30))
    for signal in signals:
        result[f"{signal}_own_minus_wrong"] = result[f"{signal}_lock_own"] - result[f"{signal}_lock_wrong"]
    return result


def retime(ev, batch, x, beats):
    joints = ev.decode(x, batch).cpu().numpy()
    grid = np.arange(CLIP)
    queries = []
    for motion, beat in zip(joints, beats):
        v = speed_signal(motion[:, :int(batch["jmask"][0].sum())])
        minima = np.flatnonzero((v[1:-1] < v[:-2]) & (v[1:-1] < v[2:])) + 1
        knots, old = [0], [0]
        for b in np.flatnonzero(beat[4:-4]) + 4:
            near = minima[(minima > old[-1] + 2) & (np.abs(minima - b) <= 5)]
            if len(near):
                knots.append(b)
                old.append(near[np.abs(near - b).argmin()])
        if old[-1] >= CLIP - 1:
            knots.pop()
            old.pop()
        knots.append(CLIP - 1)
        old.append(CLIP - 1)
        queries.append(PchipInterpolator(knots, old)(grid).clip(0, CLIP - 1))
    return resample(ev, batch | {"x": x}, [grid] * len(x), queries)


def save_examples(ev, batch, seq, start, donor, variants):
    n = int(batch["jmask"][0].sum())
    names = [ev.store.vocab[k] for k in batch["name_ids"][0, :n].tolist()]
    parents = batch["parents"][0, :n].cpu().numpy().copy()
    parents[0] = -1
    for name, x in variants.items():
        j = ev.decode(x, batch)[0, :, :n].cpu().numpy()
        np.savez(ev.args.out / f"preview_{ev.store.seqs[seq]['dataset']}_{name}.npz",
                 joints=j, names=names, parents=parents, fps=30, start=start,
                 track=ev.store.seqs[seq]["music"], donor_track=donor, sequence_id=seq)


def main():
    p = parser(__doc__)
    p.set_defaults(windows=5)
    p.add_argument("--audio-root", type=Path)
    p.add_argument("--mix", type=float, nargs="+", default=[.1, .2, .3])
    p.add_argument("--track-seed", type=int, default=404)
    p.add_argument("--plan-only", action="store_true")
    args = p.parse_args()
    if args.windows < 2 or any(not 0 < a < 1 for a in args.mix):
        p.error("provide at least two windows and mix coefficients between zero and one")
    audio = read_tracks(args.audio_root or Path(args.data).parent)
    if args.plan_only:
        from types import SimpleNamespace
        from dataset import Store
        ev = SimpleNamespace(store=Store(args.data), args=args)
        args.out.mkdir(parents=True, exist_ok=False)
        write_rows(args.out / "beat_plan.csv", [
            dict(dataset=ds, sequence_id=seq, start=items[0][1], n_windows=len(items),
                 track=ev.store.seqs[seq]["music"], donor_track=donor) | fields
            for ds, seq, items, donor, _, _, fields in beat_plan(ev, audio)])
        return
    ev = Evaluation(args)
    gen = torch.Generator().manual_seed(0)
    projector = torch.randn((2, ev.store.maxj * 9), generator=gen).to(ev.device)
    rows = []
    seen = set()
    ev.metadata["wrong_track_pool"] = "distinct same-dataset and same-split tracks; BPM and beat-count matching"
    for dataset, seq, items, donor, own, wrong, fields in beat_plan(ev, audio):
        entry = ev.store.seqs[seq]
        group = entry["label"].split("/")[0] if dataset == "finedance" else "all"
        if group == "jiewu":
            group = "Street"
        batch = ev.batch(items)
        ground = ev.decode(batch["x"], batch)
        codes, ids_in = ev.encode(batch)
        fm = feature_mask(batch["jmask"])
        refs = {"own": own, "wrong": wrong}
        tensors = {k: torch.as_tensor(v, device=ev.device) for k, v in refs.items()}
        shaped = {k: sound_noise(v[:, :, 37:39], projector, fm) for k, v in tensors.items()}
        def emit(name, seed, x, mix=0., track=""):
            j = ev.decode(x, batch)
            results = position_metrics(j, ground, batch)
            quality = {key: float(np.mean(val[np.isfinite(val)])) if np.isfinite(val).any() else np.nan
                       for key, val in results.items()}
            quality["bounce_size_ratio"] = float(j[:, :, 0, 1].diff(dim=1).std() /
                                                ground[:, :, 0, 1].diff(dim=1).std().clamp_min(1e-8))
            quality["code_recovery"] = float((ev.encode(batch, x)[1] == ids_in).float().mean())
            rows.append(ev.row(items[0], name, seed) | dict(
                mix=mix, track_given=track, donor_track=donor, family=group, n_windows=len(items))
                | score(j, batch, refs) | quality | fields)
        emit("real", -1, batch["x"])
        delayed, _ = phase_align(batch["x"], batch, ev.stats, tensors["wrong"])
        emit("real_phase_shift_wrong", -1, delayed, track=donor)
        for seed in args.seeds:
            eps = noise_for(batch, items, seed)
            plain = sample(ev, batch, codes, eps)
            emit("ordinary", seed, plain)
            if seed == args.seeds[0]:
                emit("retime_own", seed, retime(ev, batch, plain, own[:, :, BEAT]), track=entry["music"])
                emit("retime_wrong", seed, retime(ev, batch, plain, wrong[:, :, BEAT]), track=donor)
            examples = {}
            for a in args.mix:
                for side, shape in shaped.items():
                    name = f"beat_{side}_{a:g}"
                    x = sample(ev, batch, codes, (1 - a*a) ** .5 * eps + a * shape)
                    emit(name, seed, x, a, entry["music"] if side == "own" else donor)
                    if a == .2:
                        examples[name] = x
            if dataset not in seen and seed == args.seeds[0]:
                save_examples(ev, batch, seq, items[0][1], donor,
                              {"real": batch["x"], "ordinary": plain} | examples)
        seen.add(dataset)
    ev.save("beats", rows)
    if not rows:
        raise RuntimeError("no eligible paired music sequences")


if __name__ == "__main__":
    main()
