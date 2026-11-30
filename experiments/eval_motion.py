"""Test motion fidelity, native-skeleton transfer, and keyframe baselines."""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_common import (CLIP, Evaluation, batches, dial_fields, interpolate, noise_for,
                         parser, position_metrics, rotations, sample, sequence_ids, windows)
from dataset import _rot_of_6d
from keyframes import run as enforce_keyframes
from transfer import CELLS, dials
from train import feature_mask


def record(rows, ev, items, name, seed, scores):
    for i, item in enumerate(items):
        rows.append(ev.row(item, name, seed) | {key: float(value[i]) for key, value in scores.items()})


def zero_velocity(batch, kf):
    keys = torch.arange(CLIP, device=kf.device).expand_as(kf)
    previous = torch.where(kf.bool(), keys, 0).cummax(1).values
    return batch["x"].gather(1, previous[:, :, None, None].expand_as(batch["x"]))


def donor_items(items):
    first = {}
    for item in items:
        first.setdefault(item[0], item)
    ids = list(first)
    donor = {s: first[ids[(i + 1) % len(ids)]] for i, s in enumerate(ids)}
    return [donor[s] for s, _ in items]


def motion(ev, selections):
    rows, keys, diagnostics = [], [], []
    for dataset, items in selections.items():
        if not items:
            continue
        wrong_items = donor_items(items)
        for begin in range(0, len(items), ev.args.batch_size):
            chosen = items[begin:begin + ev.args.batch_size]
            donors = wrong_items[begin:begin + ev.args.batch_size]
            batch = ev.batch(chosen)
            real = ev.decode(batch["x"], batch)
            reference_dials = dials(real, batch, ev.store.vocab)
            codes, ids = ev.encode(batch)
            wrong, _ = ev.encode(ev.batch(donors))
            kf = batch["x"].new_zeros((len(chosen), CLIP))
            kf[:, :2] = kf[:, -2:] = 1.
            inter = ev.decode(interpolate(ev, batch, kf), batch)
            record(keys, ev, chosen, "slerp", -1, position_metrics(inter, real, batch, kf))
            for seed in ev.args.seeds:
                noise = noise_for(batch, chosen, seed)
                generated = {}
                for name, act in (("correct", codes), ("wrong", wrong), ("none", None)):
                    if name == "wrong" and all(a[0] == b[0] for a, b in zip(chosen, donors)):
                        continue
                    x = sample(ev, batch, act, noise)
                    j = ev.decode(x, batch)
                    generated[name] = j
                    recovery = (ev.encode(batch, x)[1] == ids).float().mean(1).cpu().numpy()
                    metrics = position_metrics(j, real, batch) | {"code_recovery": recovery}
                    record(rows, ev, chosen, name, seed, metrics)
                    for row, code, donor in zip(rows[-len(chosen):], ids.tolist(), donors):
                        row["reference_codes"] = " ".join(map(str, code))
                        if name == "wrong":
                            row["donor_sequence_id"] = donor[0]
                    for row, ref, got in zip(rows[-len(chosen):], reference_dials,
                                             dials(j, batch, ev.store.vocab)):
                        row.update(dial_fields("source", ref))
                        row.update(dial_fields("generated", got))
                if seed == ev.args.seeds[0]:
                    first = generated
                else:
                    mask = batch["jmask"][:, None]
                    for name, j in generated.items():
                        diversity = ((j - first[name]).norm(dim=-1) * mask).sum((1, 2))
                        diversity = (100 * diversity / (CLIP * mask.sum((1, 2)))).cpu().numpy()
                        record(rows, ev, chosen, name + "_diversity", seed, {"diversity_cm": diversity})
                for mode in ("bridge", "condition", "pin"):
                    x = sample(ev, batch, None, noise, kf, mode)
                    record(keys, ev, chosen, mode, seed, position_metrics(ev.decode(x, batch), real, batch, kf))
            if begin == 0:
                diagnostics.extend(sampling_diagnostics(ev, chosen, batch, codes, real))
                for method in ("guide", "dno") if ev.args.dno else ():
                    measure_optimization(ev, keys, chosen, method)
        print(f"motion: {dataset} {len(items)} windows", flush=True)
    ev.save("motion", rows)
    ev.save("keyframes", keys)
    ev.save("sampling_diagnostics", diagnostics)


def measure_optimization(ev, rows, items, method):
    item = items[:1]
    batch = ev.batch(item)
    seed = ev.args.seeds[0]
    kf = batch["x"].new_zeros((1, CLIP))
    kf[:, :2] = kf[:, -2:] = 1.
    x = enforce_keyframes(ev.model, batch, ev.stats, kf, method, ev.args.steps,
                          noise=noise_for(batch, item, seed), dno_iters=ev.args.dno)
    real = ev.decode(batch["x"], batch)
    record(rows, ev, item, method, seed, position_metrics(ev.decode(x, batch), real, batch, kf))


def sampling_diagnostics(ev, items, batch, codes, real):
    rows = []
    seed = ev.args.seeds[0]
    noise = noise_for(batch, items, seed)
    for steps in (2, 5, 10):
        j = ev.decode(sample(ev, batch, codes, noise, steps=steps), batch)
        record(rows, ev, items, f"steps_{steps}", seed, position_metrics(j, real, batch))
    mask = feature_mask(batch["jmask"])[..., :6]
    base = sample(ev, batch, codes, noise)[..., :6]
    other = sample(ev, batch, codes, noise_for(batch, items, seed + 10000))[..., :6]
    norm = lambda x: (x.square() * mask).sum((1, 2, 3)).sqrt()
    scale = norm(base - other)
    for shift in (15, 30):
        rolled = sample(ev, batch, codes.roll(shift // 15, 1), noise.roll(shift, 1))[..., :6]
        err = (norm(rolled - base.roll(shift, 1)) / scale.clamp_min(1e-8)).cpu().numpy()
        record(rows, ev, items, f"shift_{shift}", seed, {"equivariance_error": err})
    return rows


def retarget(ev, source, target):
    """Copy local rotation rows by name and scale root displacement by leg length."""
    x = torch.zeros_like(target["x"])
    identity = x.new_tensor([1., 0., 0., 0., 1., 0.])
    x[..., :6] = (identity - ev.stats["rot_mean"]) / ev.stats["rot_std"]
    from kinematics import body_height
    for i in range(len(x)):
        def body(batch):
            n = int(batch["jmask"][i].sum())
            names = [ev.store.vocab[k] for k in batch["name_ids"][i, :n].tolist()]
            p = batch["parents"][i, :n].cpu().numpy().copy()
            p[0] = -1
            _, leg = body_height(names, p, batch["offsets"][i, :n].cpu().numpy())
            return names, leg
        source_names, source_leg = body(source)
        target_names, target_leg = body(target)
        by_name = dict(zip(source_names, range(len(source_names))))
        for j, name in enumerate(target_names):
            if name in by_name:
                x[i, :, j, :6] = source["x"][i, :, by_name[name], :6]
        root = source["x"][i, :, 0, 6:] * ev.stats["trans_std"] + ev.stats["trans_mean"]
        root = root * (target_leg / source_leg)
        x[i, :, 0, 6:] = (root - ev.stats["trans_mean"]) / ev.stats["trans_std"]
    return x * feature_mask(target["jmask"])


def transfer(ev, selections):
    rows = []
    for src, tgt in CELLS:
        items, pool = selections[src], selections[tgt]
        if not items or not pool:
            continue
        rng = np.random.default_rng(111)
        order = rng.permutation(len(pool))
        targets = [pool[order[i % len(pool)]] for i in range(len(items))]
        donors = donor_items(items)
        for begin in range(0, len(items), ev.args.batch_size):
            size = ev.args.batch_size
            chosen, destinations = items[begin:begin + size], targets[begin:begin + size]
            source, target = ev.batch(chosen), ev.batch(destinations)
            codes, _ = ev.encode(source)
            wrong, _ = ev.encode(ev.batch(donors[begin:begin + size]))
            measured = dials(ev.decode(source["x"], source), source, ev.store.vocab)
            def emit(condition, seed, x, body):
                output = dials(ev.decode(x, body), body, ev.store.vocab)
                for item, target_item, ref, got in zip(chosen, destinations, measured, output):
                    rows.append(ev.row(item, condition, seed) | dict(
                        target_dataset=src if condition == "same_body" else tgt,
                        transfer_target=tgt,
                        target_sequence_id=item[0] if condition == "same_body" else target_item[0],
                        **dial_fields("source", ref), **dial_fields("generated", got)))
            emit("naive_retarget", -1, retarget(ev, source, target), target)
            seed = ev.args.seeds[0]
            noise = noise_for(source, chosen, seed)
            emit("correct", seed, sample(ev, target, codes, noise), target)
            if len({seq for seq, _ in items}) > 1:
                emit("wrong", seed, sample(ev, target, wrong, noise), target)
            emit("none", seed, sample(ev, target, None, noise), target)
            emit("same_body", seed, sample(ev, source, codes, noise), source)
        print(f"transfer: {src} -> {tgt} {len(items)} windows", flush=True)
    ev.save("transfer", rows)


def global_quaternions(ev, x, batch, yaw):
    local = rotations(ev, x).cpu().numpy()
    local[:, :, 0] = yaw[:, None] @ local[:, :, 0]
    result = []
    for matrix, parents in zip(local, batch["parents"].cpu().numpy()):
        matrix = matrix[:, :22].copy()
        for k in range(1, matrix.shape[1]):
            matrix[:, k] = matrix[:, parents[k]] @ matrix[:, k]
        q = Rotation.from_matrix(matrix.reshape(-1, 3, 3)).as_quat().reshape(CLIP, 22, 4)
        signs = np.sign((q[1:] * q[:-1]).sum(-1))
        q[1:] *= np.cumprod(np.where(signs < 0, -1., 1.), axis=0)[..., None]
        result.append(q)
    return np.stack(result)


def npss_parts(ref, pred):
    # Match Ubisoft's real-FFT-component convention.
    powers = [np.fft.fft(q, axis=1).real ** 2 for q in (ref, pred)]
    weights = [p.sum(1) for p in powers]
    cdfs = [(p / np.maximum(w[:, None], 1e-12)).cumsum(1) for p, w in zip(powers, weights)]
    return (np.abs(cdfs[0] - cdfs[1]).sum(1) * weights[0]).sum((1, 2)), weights[0].sum((1, 2))


def lafan_yaw(root_rotation):
    # Ubisoft faces the horizontal projection of the root's local +Y toward +X.
    angle = np.arctan2(root_rotation[:, 2, 1], root_rotation[:, 0, 1])
    vectors = np.zeros((len(angle), 3))
    vectors[:, 1] = angle
    return Rotation.from_rotvec(vectors).as_matrix()


def raw_root_height(path):
    with path.open() as handle:
        columns = next(line.split()[2:] for line in handle if line.lstrip().startswith("CHANNELS"))
        next(line for line in handle if line.lstrip().startswith("Frame Time:"))
        values = next(line.split() for line in handle if line.strip())
    return .01 * float(values[columns.index("Yposition")])


def lafan_training_std(ev, raw, train_ids):
    """50-frame/20-stride normalization from all of LaFAN1 subjects 1–4."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "make_dataset"))
    from make_dataset import fk

    sums = np.zeros((22, 3))
    squares = sums.copy()
    count = 0
    store = ev.store
    for seq in train_ids:
        entry = store.seqs[seq]
        at, size = entry["start"], entry["length"]
        rot = _rot_of_6d(np.asarray(store.rot[at:at + size, :22], dtype=np.float64))
        root = np.array(store.root[at:at + size], dtype=np.float64)
        root[:, 1] += raw_root_height(raw / (entry["name"] + ".bvh")) - root[0, 1]
        offsets, parents = store.sk["offsets"][seq, :22], store.sk["parents"][seq, :22]
        joints = fk(rot, root, offsets, parents)
        starts = np.arange(0, size - 50, 20)
        indices = starts[:, None] + np.arange(50)
        clip = joints[indices]
        clip[..., [0, 2]] -= root[indices][..., [0, 2]].mean(1)[:, None, None, :]
        yaw = lafan_yaw(rot[starts + 9, 0])
        clip = np.einsum("bij,btqj->btqi", yaw, clip)
        sums += clip.sum((0, 1))
        squares += (clip ** 2).sum((0, 1))
        count += len(starts) * 50
    return np.sqrt(np.maximum(squares / count - (sums / count) ** 2, 1e-12))


def lafan(ev, ids):
    """Packed-store protocol: subject 5, 10 past frames and one future goal."""
    raw = Path(ev.args.data).resolve().parents[1] / "raw/lafan1"
    train_ids = [i for i, e in enumerate(ev.store.seqs)
                 if e["dataset"] == "lafan1" and e["split"] in ("train", "val")]
    official_stats = all((raw / (ev.store.seqs[i]["name"] + ".bvh")).is_file() for i in train_ids)
    if official_stats:
        std = lafan_training_std(ev, raw, train_ids)
    else:
        calibration = windows(ev.store, train_ids, 8, stride=40)
        training_positions = [ev.decode(b["x"], b)[:, :, :22].cpu().numpy()
                              for b in (ev.batch(x) for x in batches(calibration, ev.args.batch_size))]
        std = np.concatenate(training_positions).std((0, 1)).clip(1e-6)
    items = [(seq, start) for seq in ids
             for start in range(0, ev.store.seqs[seq]["length"] - 65, 40)]
    if ev.args.lafan_max_windows:
        indices = np.linspace(0, len(items) - 1, min(len(items), ev.args.lafan_max_windows), dtype=int)
        items = [items[i] for i in indices]
    rows = []
    seed = ev.args.seeds[0]
    for chosen in batches(items, ev.args.batch_size):
        batch = ev.batch(chosen)
        yaw = (lafan_yaw(rotations(ev, batch["x"])[:, 9, 0].cpu().numpy()) if official_stats
               else np.broadcast_to(np.eye(3), (len(chosen), 3, 3)))
        real_pos = ev.decode(batch["x"], batch)[:, :, :22].cpu().numpy()
        real_q = global_quaternions(ev, batch["x"], batch, yaw)
        eps = noise_for(batch, chosen, seed)
        for gap in (5, 15, 30, 45):
            last = 10 + gap
            missing = slice(10, last)
            key = batch["x"].new_zeros((len(chosen), CLIP))
            key[:, :10] = key[:, last] = 1.
            variants = dict(zero_velocity=zero_velocity(batch, key), slerp=interpolate(ev, batch, key),
                            bridge=sample(ev, batch, None, eps, key, "bridge"))
            for name, x in variants.items():
                j = ev.decode(x, batch)[:, missing, :22].cpu().numpy()
                q = global_quaternions(ev, x, batch, yaw)[:, missing]
                ref_q = real_q[:, missing]
                q *= np.where((q[:, :1] * ref_q[:, :1]).sum(-1, keepdims=True) < 0, -1., 1.)
                delta = np.einsum("bij,btqj->btqi", yaw, j - real_pos[:, missing])
                l2p = np.linalg.norm((delta / std).reshape(len(j), gap, -1), axis=-1).mean(1)
                l2q = np.linalg.norm((q - ref_q).reshape(len(q), gap, -1), axis=-1).mean(1)
                num, den = npss_parts(ref_q, q)
                record(rows, ev, chosen, name, seed,
                       dict(l2p=l2p, l2q=l2q, npss_numerator=num, npss_weight=den,
                            gap=np.repeat(gap, len(chosen))))
    scale = "Ubisoft train windows and last-past-frame +X" if official_stats else "packed canonical train std"
    ev.metadata["lafan_protocol"] = f"Subject 5 official starts, 10 past / one goal, {scale}"
    ev.save("lafan", rows)


def main():
    p = parser(__doc__)
    p.add_argument("--parts", nargs="+", choices=("motion", "transfer", "lafan"),
                   default=["motion", "transfer", "lafan"])
    p.add_argument("--lafan-max-windows", type=int)
    p.add_argument("--dno", type=int, default=0,
                   help="DNO iterations on one window per dataset, with guided pinning as an additional control")
    args = p.parse_args()
    ev = Evaluation(args)
    ids = dict(sequence_ids(ev.store, args.split, args.max_seqs))
    selections = {k: windows(ev.store, v, args.windows) for k, v in ids.items()}
    if "motion" in args.parts:
        motion(ev, selections)
    if "transfer" in args.parts:
        transfer(ev, selections)
    if "lafan" in args.parts and ids["lafan1"]:
        lafan(ev, ids["lafan1"])


if __name__ == "__main__":
    main()
