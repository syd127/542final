"""Test motion fidelity, native-skeleton transfer, and keyframe baselines."""
from collections import Counter
from pathlib import Path
import random
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_common import (CLIP, Evaluation, batches, check_sampler, dial_fields, dials,
                         interpolate, noise_for,
                         parser, position_metrics, rotations, sample, sequence_ids, windows, write_rows)
from dataset import Store, _rot_of_6d
from eval_keyframes import run as enforce_keyframes
from train import feature_mask

CELLS = [("aistpp", "finedance"), ("finedance", "aistpp"), ("100style", "lafan1"),
         ("aistpp", "motorica"), ("finedance", "motorica"),
         ("motorica", "aistpp"), ("motorica", "finedance"), ("motorica", "motorica")]


def motion_donors(items, entries, seed):
    by_sequence = {}
    for item in items:
        by_sequence.setdefault(item[0], []).append(item)
    cycle = sorted(by_sequence)
    if len(cycle) < 2:
        raise ValueError("Wrong actions require at least two source sequences")
    rng = random.Random(seed)
    rng.shuffle(cycle)
    next_sequence = dict(zip(cycle, cycle[1:] + cycle[:1]))
    donors = [rng.choice(by_sequence[next_sequence[seq]]) for seq, _ in items]
    counts = Counter(seq for seq, _ in donors)
    details = []
    for (source, _), (donor, start) in zip(items, donors):
        a, b = entries[source], entries[donor]
        details.append(dict(donor_seed=seed, donor_sequence_id=donor, donor_start=start,
                            donor_split=b["split"], donor_same_track=int(bool(a["music"]) and a["music"] == b["music"]),
                            donor_same_label=int(a["label"] == b["label"]),
                            donor_uses=counts[donor], donor_fallback="none"))
    return donors, details


def transfer_targets(items, pool, assignments, seed=111):
    order = list(pool)
    random.Random(seed).shuffle(order)
    targets = []
    for i, source in enumerate(items):
        excluded = {source[0]} | {donors[i][0] for donors in assignments}
        options = [item for item in order if item[0] not in excluded]
        if not options:
            raise ValueError("No target sequence remains after source and donor exclusions")
        targets.append(options[i % len(options)])
    return targets


def record(rows, ev, items, name, seed, scores):
    for i, item in enumerate(items):
        rows.append(ev.row(item, name, seed) | {key: float(value[i]) for key, value in scores.items()})


def zero_velocity(batch, kf):
    keys = torch.arange(CLIP, device=kf.device).expand_as(kf)
    previous = torch.where(kf.bool(), keys, 0).cummax(1).values
    return batch["x"].gather(1, previous[:, :, None, None].expand_as(batch["x"]))


def spectral_scores(joints, reference, batch):
    from eval_cpu_audit import spectrum
    from scipy.stats import wasserstein_distance

    results = []
    for j, real, mask in zip(joints.cpu().numpy(), reference.cpu().numpy(), batch["jmask"].cpu().numpy()):
        mask = mask.astype(bool)
        try:
            pred, gt = spectrum(j[:, mask]), spectrum(real[:, mask])
        except ValueError:
            results.append(np.nan)
            continue
        freq = np.fft.rfftfreq(len(j), 1/30)[1:]
        results.append(wasserstein_distance(freq, freq, pred, gt))
    return np.asarray(results)


def motion(ev, selections):
    rows, diagnostics = [], []
    for dataset, items in selections.items():
        if not items:
            continue
        for begin in range(0, len(items), ev.args.batch_size):
            chosen = items[begin:begin + ev.args.batch_size]
            batch = ev.batch(chosen)
            real = ev.decode(batch["x"], batch)
            reference_dials = dials(real, batch, ev.store.vocab)
            codes, ids = ev.encode(batch)
            for seed in ev.args.seeds:
                noise = noise_for(batch, chosen, seed)
                generated = {}
                for name, act in (("correct", codes), ("none", None)):
                    x = sample(ev, batch, act, noise)
                    j = ev.decode(x, batch)
                    generated[name] = j
                    recovery = (ev.encode(batch, x)[1] == ids).float().mean(1).cpu().numpy()
                    metrics = position_metrics(j, real, batch) | {"code_recovery": recovery}
                    if ev.args.spectral:
                        metrics["articulation_power_wasserstein_hz"] = spectral_scores(j, real, batch)
                    record(rows, ev, chosen, name, seed, metrics)
                    for row, code in zip(rows[-len(chosen):], ids.tolist()):
                        row["reference_codes"] = " ".join(map(str, code))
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
            if begin == 0 and not ev.args.skip_sampling_diagnostics:
                diagnostics.extend(sampling_diagnostics(ev, chosen, batch, codes, real))
        print(f"motion: {dataset} {len(items)} windows", flush=True)
    ev.save("motion", rows)
    ev.save("sampling_diagnostics", diagnostics)


def keyframes(ev, items):
    rows = []
    modes = ev.args.samplers or (["bridge", "slerp"] if ev.bridged else ["condition", "pin"])
    for mode in modes:
        check_sampler(ev.bridged, mode, ev.args.gaussian_diagnostic)
    for chosen in batches(items, ev.args.batch_size):
        batch = ev.batch(chosen)
        real = ev.decode(batch["x"], batch)
        mask = batch["x"].new_zeros((len(chosen), CLIP))
        mask[:, :2] = mask[:, -2:] = 1
        for mode in modes:
            for seed in ([-1] if mode == "slerp" else ev.args.seeds):
                if mode == "slerp":
                    x = interpolate(ev, batch, mask)
                else:
                    noise = noise_for(batch, chosen, seed)
                    if mode in ("guide", "dno"):
                        x = enforce_keyframes(ev.model, batch, ev.stats, mask, mode, ev.args.steps,
                                              noise=noise, dno_iters=ev.args.dno)
                    else:
                        x = sample(ev, batch, None, noise, mask, mode)
                record(rows, ev, chosen, mode, seed,
                       position_metrics(ev.decode(x, batch), real, batch, mask))
    ev.save("keyframes", rows)


def wrong_motion(ev, selections):
    rows = []
    for items in selections.values():
        if not items:
            continue
        for donor_seed in ev.args.donor_seeds:
            donors, details = motion_donors(items, ev.store.seqs, donor_seed)
            for portion in batches(list(zip(items, donors, details)), ev.args.batch_size):
                chosen, donor_items, metadata = zip(*portion)
                batch = ev.batch(chosen)
                wrong, _ = ev.encode(ev.batch(donor_items))
                real = ev.decode(batch["x"], batch)
                ids = ev.encode(batch)[1]
                for seed in ev.args.seeds:
                    x = sample(ev, batch, wrong, noise_for(batch, chosen, seed))
                    j = ev.decode(x, batch)
                    scores = position_metrics(j, real, batch)
                    scores["code_recovery"] = (ev.encode(batch, x)[1] == ids).float().mean(1).cpu().numpy()
                    if ev.args.spectral:
                        scores["articulation_power_wasserstein_hz"] = spectral_scores(j, real, batch)
                    record(rows, ev, chosen, "wrong", seed, scores)
                    for row, fields, ref, got in zip(rows[-len(chosen):], metadata,
                                                     dials(real, batch, ev.store.vocab),
                                                     dials(j, batch, ev.store.vocab)):
                        row.update(fields | dial_fields("source", ref) | dial_fields("generated", got))
    ev.save("motion_wrong_donors", rows)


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
        assignments = [motion_donors(items, ev.store.seqs, seed) for seed in ev.args.donor_seeds]
        targets = transfer_targets(items, pool, [donors for donors, _ in assignments])
        for begin in range(0, len(items), ev.args.batch_size):
            size = ev.args.batch_size
            chosen, destinations = items[begin:begin + size], targets[begin:begin + size]
            source, target = ev.batch(chosen), ev.batch(destinations)
            codes, _ = ev.encode(source)
            measured = dials(ev.decode(source["x"], source), source, ev.store.vocab)
            def emit(condition, seed, x, body, donor_fields=None):
                output = dials(ev.decode(x, body), body, ev.store.vocab)
                for i, (item, target_item, ref, got) in enumerate(zip(chosen, destinations, measured, output)):
                    rows.append(ev.row(item, condition, seed) | dict(
                        target_dataset=src if condition == "same_body" else tgt,
                        transfer_target=tgt,
                        target_sequence_id=item[0] if condition == "same_body" else target_item[0],
                        target_start=item[1] if condition == "same_body" else target_item[1],
                        **dial_fields("source", ref), **dial_fields("generated", got))
                        | (donor_fields[i] if donor_fields is not None else {}))
            emit("naive_retarget", -1, retarget(ev, source, target), target)
            seed = ev.args.seeds[0]
            noise = noise_for(source, chosen, seed)
            emit("correct", seed, sample(ev, target, codes, noise), target)
            for donors, details in assignments:
                wrong, _ = ev.encode(ev.batch(donors[begin:begin + size]))
                emit("wrong", seed, sample(ev, target, wrong, noise), target, details[begin:begin + size])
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
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "make_dataset"))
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


def donor_plan(store, selections, seeds):
    for src, tgt in (*CELLS, *((name, None) for name in selections)):
        items = selections[src]
        if not items or (tgt is not None and not selections[tgt]):
            continue
        assignments = [motion_donors(items, store.seqs, seed) for seed in seeds]
        targets = (transfer_targets(items, selections[tgt], [a for a, _ in assignments])
                   if tgt is not None else items)
        for donors, details in assignments:
            for item, target, detail in zip(items, targets, details):
                yield dict(dataset=src, sequence_id=item[0], start=item[1],
                           transfer_target=tgt or "", target_sequence_id=target[0],
                           target_start=target[1]) | detail


def main():
    p = parser(__doc__)
    p.add_argument("--parts", nargs="+", choices=("motion", "wrong_motion", "keyframes", "transfer", "lafan"),
                   default=["motion", "wrong_motion", "keyframes", "transfer", "lafan"])
    p.add_argument("--lafan-max-windows", type=int)
    p.add_argument("--dno", type=int, default=10)
    p.add_argument("--gaussian-diagnostic", action="store_true")
    p.add_argument("--samplers", nargs="+", choices=("bridge", "slerp", "condition", "pin", "guide", "dno"))
    p.add_argument("--donor-seeds", nargs="+", type=int, default=[101, 202, 303])
    p.add_argument("--spectral", action="store_true", help="Score articulation power on generated joint windows")
    p.add_argument("--skip-sampling-diagnostics", action="store_true",
                   help="Skip the extra NFE and time-shift passes in the motion part")
    p.add_argument("--plan-only", action="store_true", help="Export source, donor, and target assignments")
    args = p.parse_args()
    store = Store(args.data) if args.plan_only else None
    if store is None:
        ev = Evaluation(args)
        store = ev.store
    ids = dict(sequence_ids(store, args.split, args.max_seqs))
    selections = {k: windows(store, v, args.windows) for k, v in ids.items()}
    if args.plan_only:
        args.out.mkdir(parents=True, exist_ok=False)
        write_rows(args.out / "motion_donor_plan.csv", list(donor_plan(store, selections, args.donor_seeds)))
        return
    if "motion" in args.parts:
        motion(ev, selections)
    if "wrong_motion" in args.parts:
        wrong_motion(ev, selections)
    if "keyframes" in args.parts:
        keyframes(ev, [item for items in selections.values() for item in items])
    if "transfer" in args.parts:
        transfer(ev, selections)
    if "lafan" in args.parts and ids["lafan1"]:
        lafan(ev, ids["lafan1"])


if __name__ == "__main__":
    main()
