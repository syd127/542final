"""Build the training store from the raw datasets (fetched by make_dataset/download.sh).

Run from the repository root, on a compute node (it is CPU-heavy):

    python make_dataset/make_dataset.py                  # every step, in order
    python make_dataset/make_dataset.py --steps unify pack dials

Steps, each reading what the previous ones wrote:

    aistpp   AIST++: stitch the windowed mirror into full sequences (verified
             bit for bit against the official release where that exists), then
             rotations, forward kinematics, floor alignment and foot contacts
    audio    35-d audio features at 30 fps for AIST++, FineDance and Motorica
    unify    all five datasets into one per-joint format, WITHOUT retargeting:
             each keeps its own skeleton, with joints renamed to a shared
             vocabulary, units in metres, y up, floor at 0, 30 fps, no fingers
    pack     flat memory-mappable arrays plus index.json with labels and splits
    dials    the five kinematic dials for every 2-second window
    check    report: is the audio aligned, and is there beat timing in the motion

`pack` refuses to overwrite an existing store unless --force is given. Training
jobs memory-map those arrays, so NEVER use --force while a job is training.

SPLITS (assigned in `pack`). A split never cuts inside a sequence, and for the
music datasets never inside a music track.

    motorica   held out COMPLETELY: no training split. Unseen skeleton, dancers
               and music. A few sequences are tagged val for monitoring.
    aistpp     official cross-modal train / val / test (no shared music)
    finedance  official cross-genre test list; ~4% of the rest is val
    lafan1     subject 5 is test, the standard benchmark split; ~4% val
    100style   10% of styles are test, ~4% val (single actor, no standard split)

`--holdout` with no names gives Motorica a training split instead.

Rotations stay relative to each dataset's own rest pose (LaFAN1's is not a
T-pose); the model is given the rest offsets to resolve that.
"""
import argparse, glob, hashlib, itertools, json, os, pickle, re, sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kinematics import NAMES, STRIDE, WINDOW, body_height, descriptors, lowpass, percentile

FPS, HOP = 30, 512
RAW, PROC = "data/raw", "data/processed"
SMPL = f"{RAW}/smpl_model/SMPL_python_v.1.1.0/smpl/models/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl"
AIST_SPLITS = f"{RAW}/aistpp_annotations/splits/splits"
WAVS = {"aistpp": f"{RAW}/aist_music/wav/wav",
        "finedance": f"{RAW}/finedance/finedance/music_wav",
        "motorica": f"{RAW}/motorica/motorica_dance_dataset/wav"}
MAXJ, CLIP = 24, 60
FEET = ("l_ankle", "l_toe", "r_ankle", "r_toe")
VOCAB = ["pelvis", "spine1", "spine2", "spine3", "spine4", "neck", "head"] + [
    f"{s}_{n}" for s in "lr" for n in ("collar", "shoulder", "elbow", "wrist", "hand",
                                       "hip", "knee", "ankle", "toe")]


def audio_dir(root, dataset):
    """Where a dataset's audio features live. AIST++ keeps the first model's path."""
    return f"{PROC}/audio_30fps" if dataset == "aistpp" else f"{root}/audio/{dataset}"


# ============================================================== 1. AIST++
def aistpp_stitch(parquet_dir, official_dir, out):
    """Rebuild full-length 30 fps SMPL sequences from the windowed HuggingFace mirror.

    The official motions.zip holds 411 of 1408 sequences. The mirror stores the
    same annotations in 150-frame windows at stride 75, which tile each sequence
    exactly, so stitching recovers everything up to a tail of at most 149 frames.
    """
    import pyarrow.parquet as pq
    win, stride = 150, 75
    seqs = {}
    for f in sorted(glob.glob(f"{parquet_dir}/*.parquet")):
        d = pq.read_table(f, columns=["name", "smpl_poses", "smpl_trans", "smpl_scaling"]).to_pydict()
        for name, poses, trans, scaling in zip(d["name"], d["smpl_poses"], d["smpl_trans"], d["smpl_scaling"]):
            seq, w = re.match(r"(.+)_w(\d+)$", name).groups()
            seqs.setdefault(seq, {})[int(w)] = (np.asarray(poses, np.float32).reshape(win, 72),
                                                np.asarray(trans, np.float32).reshape(win, 3),
                                                np.asarray(scaling, np.float32).ravel()[0])
    os.makedirs(out, exist_ok=True)
    checked = bad = frames = 0
    for seq, windows in sorted(seqs.items()):
        n = max(windows) + 1
        assert set(windows) == set(range(n)), f"non-contiguous windows in {seq}"
        poses = np.zeros((win + stride * (n - 1), 72), np.float32)
        trans = np.zeros((len(poses), 3), np.float32)
        for w in range(n):
            poses[w * stride:w * stride + win], trans[w * stride:w * stride + win] = windows[w][:2]
        ref = f"{official_dir}/{seq}.pkl"
        if os.path.exists(ref):
            with open(ref, "rb") as fh:
                r = pickle.load(fh)
            checked += 1
            same = (np.array_equal(np.asarray(r["smpl_poses"], np.float32)[::2][:len(poses)], poses)
                    and np.array_equal(np.asarray(r["smpl_trans"], np.float32)[::2][:len(poses)], trans))
            bad += not same
        np.savez(f"{out}/{seq}.npz", smpl_poses=poses, smpl_trans=trans,
                 smpl_scaling=windows[0][2], fps=np.int32(FPS))
        frames += len(poses)
    print(f"  stitched {len(seqs)} sequences, {frames / FPS / 3600:.2f} h; verified {checked} against "
          f"the official release, {bad} mismatches")


class _SMPLUnpickler(pickle.Unpickler):
    """Reads the SMPL model pickle without installing chumpy (unmaintained, breaks on
    numpy >= 2) and without running anything but numpy/scipy reconstruction."""

    class _Stub:
        def __setstate__(self, state):
            self.__dict__.update(state if isinstance(state, dict) else {})

    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return self._Stub
        if module.split(".")[0] in {"numpy", "scipy", "copy_reg", "copyreg", "__builtin__", "builtins"}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def smpl_skeleton(model_path):
    """Rest joints [24,3] and parents [24] (-1 at the root) of the neutral SMPL model.

    AIST++ is fit at zero betas, so the rest joints stored as `J` are all that
    joint-level forward kinematics needs.
    """
    with open(model_path, "rb") as fh:
        model = _SMPLUnpickler(fh, encoding="latin1").load()
    parents = np.asarray(model["kintree_table"][0], np.int64).copy()
    parents[0] = -1                                    # stored as a uint32 sentinel
    return np.asarray(model["J"], np.float64), parents


def rodrigues(aa):
    """Axis-angle [...,3] -> rotation matrices [...,3,3]."""
    theta = np.linalg.norm(aa, axis=-1, keepdims=True)
    k = np.divide(aa, theta, out=np.zeros_like(aa), where=theta > 1e-8)
    K = np.zeros(aa.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - np.swapaxes(K, -1, -2)
    s, c = np.sin(theta)[..., None], np.cos(theta)[..., None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def aistpp_sequences(motion_dir, smpl_model, ignore_list, out):
    """SMPL axis-angle -> 6D rotations, root in metres, joints by FK, floor at y=0, contacts."""
    rest, parents = smpl_skeleton(smpl_model)
    offsets = rest.copy()
    offsets[1:] -= rest[parents[1:]]
    feet = [7, 10, 8, 11]                              # l_ankle, l_toe, r_ankle, r_toe
    ignore = {l.strip() for l in open(ignore_list) if l.strip()}
    os.makedirs(out, exist_ok=True)
    kept, floors = 0, []
    for fn in sorted(f for f in os.listdir(motion_dir) if f.endswith(".npz")):
        seq = fn[:-4]
        if seq in ignore:
            continue
        d = np.load(f"{motion_dir}/{fn}")
        rot = rodrigues(d["smpl_poses"].astype(np.float64).reshape(-1, 24, 3))
        root = d["smpl_trans"].astype(np.float64) / float(d["smpl_scaling"].ravel()[0])   # -> metres
        joints = fk(rot, root + rest[0], offsets, parents)
        floor = float(np.percentile(joints[:, feet, 1], 1.0))
        joints[..., 1] -= floor
        root[:, 1] -= floor
        floors.append(floor)
        speed = np.zeros((len(joints), 4))
        speed[1:] = np.linalg.norm(np.diff(joints[:, feet], axis=0), axis=-1) * FPS
        speed[0] = speed[1]
        np.savez(f"{out}/{seq}.npz",
                 rot6d=rot[..., :2, :].reshape(len(rot), -1).astype(np.float32),
                 root=root.astype(np.float32), joints=joints.astype(np.float32),
                 contacts=((joints[:, feet, 1] < 0.05) & (speed < 0.20)).astype(np.float32),
                 music=re.match(r".*_(m\w+?)_ch\d+$", seq).group(1))
        kept += 1
    print(f"  wrote {kept} sequences; floor height {np.mean(floors):.3f} m "
          f"(range {np.min(floors):.3f}-{np.max(floors):.3f})")


# ================================================================ 2. audio
def audio_features(path):
    """35 channels per frame: envelope 1 | mfcc 20 | chroma 12 | onset 1 | beat 1.

    The sample rate is FPS * HOP, so one STFT hop is exactly one motion frame
    and audio stays index-aligned with motion without any resampling.
    """
    import librosa
    y, sr = librosa.load(path, sr=FPS * HOP, mono=True)
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, hop_length=HOP, n_mfcc=20).T
    chroma = librosa.feature.chroma_cens(y=y, sr=sr, hop_length=HOP, n_chroma=12).T
    T = min(len(env), len(mfcc), len(chroma))
    env, mfcc, chroma = env[:T], mfcc[:T], chroma[:T]
    onset, beat = np.zeros(T, np.float32), np.zeros(T, np.float32)
    peaks = librosa.util.peak_pick(env, pre_max=3, post_max=3, pre_avg=3, post_avg=5, delta=0.1, wait=5)
    onset[peaks[peaks < T]] = 1.0
    _, frames = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=HOP, tightness=100)
    beat[frames[frames < T]] = 1.0
    return np.concatenate([env[:, None], mfcc, chroma, onset[:, None], beat[:, None]], 1).astype(np.float32)


def _audio_job(job):
    wav, out = job
    np.save(out, audio_features(wav))


def extract_audio(root, workers):
    for dataset, wav_dir in WAVS.items():
        out = audio_dir(root, dataset)
        os.makedirs(out, exist_ok=True)
        jobs = [(w, f"{out}/{os.path.basename(w)[:-4]}.npy") for w in sorted(glob.glob(f"{wav_dir}/*.wav"))]
        with Pool(workers) as pool:
            pool.map(_audio_job, jobs, chunksize=1)
        print(f"  {dataset}: {len(jobs)} tracks -> {out}", flush=True)


# ============================================================ 3. BVH reading
def _axis_rot(axis, deg):
    """Elementary rotation matrices [T,3,3] about x, y or z from degrees [T]."""
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(a.shape + (3, 3))
    i = "XYZ".index(axis)
    j, k = (i + 1) % 3, (i + 2) % 3
    R[..., i, i] = 1.0
    R[..., j, j], R[..., j, k] = c, -s
    R[..., k, j], R[..., k, k] = s, c
    return R


def load_bvh(path, step=1):
    """Read a BVH file, keeping every `step`-th frame. End sites are dropped.

    Returns names, parents (-1 at the root, parents precede children), offsets
    [J,3] and root [T,3] in file units, rot [T,J,3,3] local rotations, fps, and
    pos_dev: the largest deviation of any non-root position channel from its
    rest offset (large means the file animates bone lengths).
    """
    names, parents, offsets, channels, stack, pending = [], [], [], [], [], None
    with open(path) as fh:
        for line in fh:
            tok = line.split()
            if not tok:
                continue
            key = tok[0]
            if key in ("ROOT", "JOINT"):
                names.append(tok[1])
                parents.append(stack[-1] if stack else -1)
                pending = len(names) - 1
            elif key == "End":
                pending = None
            elif key == "{":
                stack.append(pending)
            elif key == "}":
                stack.pop()
            elif key == "OFFSET" and stack[-1] is not None:
                offsets.append([float(v) for v in tok[1:4]])
            elif key == "CHANNELS":
                channels.append(tok[2:])
            elif key == "MOTION":
                break
        fh.readline()
        dt = float(fh.readline().split()[-1])
        data = np.loadtxt(itertools.islice(fh, 0, None, step), dtype=np.float64, ndmin=2)

    J, T = len(names), len(data)
    offsets = np.asarray(offsets)
    rot = np.tile(np.eye(3), (T, J, 1, 1))
    root, pos_dev, col = np.zeros((T, 3)), 0.0, 0
    for j, chans in enumerate(channels):
        pos, R = np.zeros((T, 3)), np.tile(np.eye(3), (T, 1, 1))
        for c in chans:
            if c.endswith("position"):
                pos[:, "XYZ".index(c[0])] = data[:, col]
            else:
                R = R @ _axis_rot(c[0], data[:, col])
            col += 1
        rot[:, j] = R
        has_pos = any(c.endswith("position") for c in chans)
        if j == 0:
            root = pos + (0.0 if has_pos else offsets[0])
        elif has_pos:
            pos_dev = max(pos_dev, float(np.abs(pos - offsets[j]).max()))
    assert col == data.shape[1], (col, data.shape)
    return dict(names=names, parents=np.asarray(parents), offsets=offsets, rot=rot, root=root,
                fps=1.0 / (dt * step), pos_dev=pos_dev)


def fk(rot, root, offsets, parents):
    """Global joint positions [T,J,3] from local rotations [T,J,3,3] (column-vector convention)."""
    T, J = rot.shape[:2]
    gR, gp = np.empty_like(rot), np.empty((T, J, 3))
    gR[:, 0], gp[:, 0] = rot[:, 0], root
    for j in range(1, J):
        p = parents[j]
        gR[:, j] = gR[:, p] @ rot[:, j]
        gp[:, j] = gp[:, p] + gR[:, p] @ offsets[j]
    return gp


# ================================================================ 4. unify
SMPL24 = ["pelvis", "l_hip", "r_hip", "spine1", "l_knee", "r_knee", "spine2",
          "l_ankle", "r_ankle", "spine3", "l_toe", "r_toe", "neck", "l_collar",
          "r_collar", "head", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
          "l_wrist", "r_wrist", "l_hand", "r_hand"]
# SMPL-H as stored by FineDance: 22 body joints, then 15 joints per hand.
_HAND = [f"{f}{i}" for f in ("index", "middle", "pinky", "ring", "thumb") for i in (1, 2, 3)]
SMPLH52 = SMPL24[:22] + [f"l_{h}" for h in _HAND] + [f"r_{h}" for h in _HAND]
SMPLH_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18,
                 19, 20, 22, 23, 20, 25, 26, 20, 28, 29, 20, 31, 32, 20, 34, 35, 21, 37,
                 38, 21, 40, 41, 21, 43, 44, 21, 46, 47, 21, 49, 50]
_LIMB = {"UpLeg": "hip", "Leg": "knee", "Foot": "ankle", "Toe": "toe", "ToeBase": "toe",
         "Shoulder": "collar", "Arm": "shoulder", "ForeArm": "elbow", "Hand": "wrist"}
_STYLE = {"Collar": "collar", "Shoulder": "shoulder", "Elbow": "elbow", "Wrist": "wrist",
          "Hip": "hip", "Knee": "knee", "Ankle": "ankle", "Toe": "toe"}
_TRUNK = {"Hips": "pelvis", "Spine": "spine1", "Spine1": "spine2", "Spine2": "spine3",
          "Neck": "neck", "Head": "head",
          "Chest": "spine1", "Chest2": "spine2", "Chest3": "spine3", "Chest4": "spine4"}


def canonical(name, table):
    """Native BVH joint name -> shared vocabulary, e.g. LeftForeArm -> l_elbow."""
    if name in _TRUNK:
        return _TRUNK[name]
    m = re.match(r"(Left|Right)(.+)$", name)
    side, rest = m.group(1)[0].lower(), m.group(2)
    if rest in table:
        return f"{side}_{table[rest]}"
    f = re.match(r"Hand(Thumb|Index|Middle|Ring|Pinky)(\d)$", rest)
    return f"{side}_{f.group(1).lower()}{f.group(2)}"


def rot_of_6d(d6):
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    a2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = a2 / np.linalg.norm(a2, axis=-1, keepdims=True)
    return np.stack([b1, b2, np.cross(b1, b2)], axis=-2)


def write_sequence(out_path, names, parents, offsets, rot, root, **meta):
    """Drop fingers, run FK, align the floor, label contacts and write one file.

    Fingers exist in only two of the five datasets and more than double the
    token count, so they are always dropped.
    """
    names, parents = list(names), np.asarray(parents)
    keep = [i for i, n in enumerate(names) if not re.search(r"_(thumb|index|middle|ring|pinky)\d$", n)]
    remap = {old: new for new, old in enumerate(keep)}
    assert all(parents[i] == -1 or parents[i] in remap for i in keep)
    parents = np.array([remap.get(parents[i], -1) for i in keep])
    names = [names[i] for i in keep]
    offsets, rot = offsets[keep].copy(), rot[:, keep]
    offsets[0] = 0.0                       # the root's position is `root` itself
    joints = fk(rot, root, offsets, parents)
    feet = [names.index(n) for n in FEET]
    floor = np.percentile(joints[:, feet, 1].min(axis=1), 1.0)
    joints[..., 1] -= floor
    root = root.copy()
    root[:, 1] -= floor
    # Contact: a foot joint near its own resting height and nearly still. The
    # reference is per joint because an ankle rests several cm above a toe.
    fj = joints[:, feet]
    speed = np.zeros(fj.shape[:2])
    speed[1:] = np.linalg.norm(np.diff(fj, axis=0), axis=-1) * FPS
    speed[0] = speed[min(1, len(speed) - 1)]
    low = fj[..., 1] - np.percentile(fj[..., 1], 2.0, axis=0)
    contacts = ((low < 0.05) & (speed < 0.25)).astype(np.float32)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, names=np.array(names), parents=parents.astype(np.int64),
             offsets=offsets.astype(np.float32),
             rot6d=rot[..., :2, :].reshape(rot.shape[:2] + (6,)).astype(np.float32),
             root=root.astype(np.float32), joints=joints.astype(np.float32),
             contacts=contacts, fps=FPS, **meta)
    return dict(frames=len(root), joints=len(names), contact=float(contacts.mean()),
                height=float(np.percentile(joints[..., 1].max(axis=1), 95)))


def _do_bvh(job):
    path, out_path, dataset, table, label, music = job
    with open(path) as fh:                       # frame time sits after the hierarchy
        for line in fh:
            if line.startswith("Frame Time"):
                native = 1.0 / float(line.split()[-1])
                break
    d = load_bvh(path, step=max(1, round(native / FPS)))
    assert abs(d["fps"] - FPS) < 0.5, (path, d["fps"])
    # Some Motorica takes animate joint positions by a few mm (solver slop); the
    # rest offsets are used regardless. Anything near a centimetre is a real problem.
    assert d["pos_dev"] < 1.0, (path, d["pos_dev"])
    return write_sequence(out_path, [canonical(n, table) for n in d["names"]], d["parents"],
                          d["offsets"] * 0.01, d["rot"], d["root"] * 0.01,
                          dataset=dataset, label=label, music=music)


def _do_finedance(job):
    path, out_path, rest, label, music = job
    a = np.load(path).astype(np.float64)
    offsets = rest.copy()
    offsets[1:] -= rest[np.array(SMPLH_PARENTS[1:])]
    return write_sequence(out_path, SMPLH52, SMPLH_PARENTS, offsets,
                          rot_of_6d(a[:, 3:].reshape(len(a), 52, 6)), a[:, :3] + rest[0],
                          dataset="finedance", label=label, music=music)


def _do_aist(job):
    path, out_path, rest, parents = job
    d = np.load(path, allow_pickle=True)
    offsets = rest.copy()
    offsets[1:] -= rest[parents[1:]]
    stem = os.path.basename(path)[:-4]
    return write_sequence(out_path, SMPL24, parents, offsets,
                          rot_of_6d(d["rot6d"].astype(np.float64).reshape(len(d["root"]), 24, 6)),
                          d["joints"][:, 0].astype(np.float64),
                          dataset="aistpp", label=stem[:3], music=str(d["music"]))


def unify_jobs(root):
    """(worker, jobs) per dataset."""
    def lafan1():
        for p in sorted(glob.glob(f"{RAW}/lafan1/*.bvh")):
            stem = os.path.basename(p)[:-4]
            yield (p, f"{root}/lafan1/{stem}.npz", "lafan1", _LIMB,
                   re.match(r"([a-zA-Z]+)", stem).group(1), "")

    def style100():
        for p in sorted(glob.glob(f"{RAW}/100style/100STYLE/*/*.bvh")):
            yield (p, f"{root}/100style/{os.path.basename(p)[:-4]}.npz", "100style", _STYLE,
                   os.path.basename(os.path.dirname(p)), "")

    def motorica():
        base = f"{RAW}/motorica/motorica_dance_dataset"
        for p in sorted(glob.glob(f"{base}/bvh/*.bvh")):
            stem = os.path.basename(p)[:-4]
            yield (p, f"{root}/motorica/{stem}.npz", "motorica", _LIMB,
                   re.search(r"_(g[A-Z]{2})_", stem).group(1),
                   stem if os.path.exists(f"{base}/wav/{stem}.wav") else "")

    def finedance():
        base = f"{RAW}/finedance/finedance"
        rest = np.delete(np.load(f"{RAW}/finedance/smplx_neu_J_1.npy").astype(np.float64),
                         [22, 23, 24], axis=0)                       # SMPL-X jaw and eyes
        for p in sorted(glob.glob(f"{base}/motion/*.npy")):
            stem = os.path.basename(p)[:-4]
            lj = f"{base}/label_json/{stem}.json"
            lab = json.load(open(lj)) if os.path.exists(lj) else {}
            yield (p, f"{root}/finedance/{stem}.npz", rest,
                   f"{lab.get('style1', '')}/{lab.get('style2', '')}",
                   stem if os.path.exists(f"{base}/music_wav/{stem}.wav") else "")

    def aistpp():
        rest, parents = smpl_skeleton(SMPL)
        for p in sorted(glob.glob(f"{PROC}/seq/*.npz")):
            yield (p, f"{root}/aistpp/{os.path.basename(p)}", rest, parents)

    return {"lafan1": (_do_bvh, lafan1), "100style": (_do_bvh, style100),
            "motorica": (_do_bvh, motorica), "finedance": (_do_finedance, finedance),
            "aistpp": (_do_aist, aistpp)}


def unify(root, workers, limit=0):
    print(f"  {'dataset':10s} {'seqs':>5s} {'hours':>6s} {'joints':>6s} {'height m':>10s} {'contact':>8s}")
    with Pool(workers) as pool:
        for name, (fn, jobs) in unify_jobs(root).items():
            todo = list(jobs())[:limit or None]
            res = pool.map(fn, todo, chunksize=1)
            h = np.array([r["height"] for r in res])
            print(f"  {name:10s} {len(res):5d} {sum(r['frames'] for r in res) / FPS / 3600:6.2f} "
                  f"{'/'.join(str(j) for j in sorted({r['joints'] for r in res})):>6s} "
                  f"{np.median(h):10.2f} {np.mean([r['contact'] for r in res]):8.2f}", flush=True)


# ================================================================= 5. pack
# FineDance's published cross-genre split (dataset/FineDance_dataset.py in their repo).
FD_TEST = ["063", "132", "143", "036", "098", "198", "130", "012", "211", "193", "179",
           "065", "137", "161", "092", "120", "037", "109", "204", "144"]
FD_IGNORE = ["116", "117", "118", "119", "120", "121", "122", "123", "202", "130"]


def frac(key):
    """Stable pseudo-random number in [0,1) from a string."""
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 2 ** 32


def hashed(group, test=0.10, val=0.04):
    f = frac(group)
    return "test" if f < test else "val" if f < test + val else "train"


def motorica_group(name, label):
    """Clips that share a song stay together."""
    parts = name.split("_")
    tag = next((p for p in parts if re.fullmatch(r"m[A-Z]{2}\d*", p)), "")
    if len(parts) >= 9:
        return parts[-2]                            # the song title
    if re.search(r"\d", tag):
        return f"{label}_{tag}"                     # a numbered track, e.g. gKR_mKR1
    return name


def split_of(dataset, name, label, aist, holdout):
    if dataset == "aistpp":
        s = aist.get(name, "unused")
    elif dataset == "finedance":
        s = ("test" if name in FD_TEST else "unused" if name in FD_IGNORE
             else "val" if frac("fd" + name) < 0.04 else "train")
    elif dataset == "lafan1":
        s = ("test" if name.endswith("subject5")
             else "val" if frac("lafan" + name) < 0.04 else "train")
    elif dataset == "motorica":
        s = hashed("motorica" + motorica_group(name, label))
    elif dataset == "100style":
        s = hashed("100style" + label)              # label is the style name
    else:
        raise ValueError(dataset)
    return "test" if dataset in holdout and s == "train" else s


def graph(parents, n):
    """Hop distance and relation type between every pair of joints.

    relation: 0 other, 1 self, 2 key is my parent, 3 key is my child, 4 sibling,
    5 padding. Distances are clipped to 7; padding gets 8.
    """
    p, j = np.asarray(parents[:n]), np.arange(n)
    child = j[1:]
    d = np.where(j[:, None] == j[None], 0, 99)
    d[child, p[child]] = d[p[child], child] = 1
    for k in range(n):                              # Floyd-Warshall, n <= 24
        d = np.minimum(d, d[:, k:k + 1] + d[k:k + 1, :])
    nonroot = (j > 0)[:, None] & (j > 0)[None]
    r = np.where((p[:, None] == p[None]) & nonroot, 4, 0).astype(np.int8)
    r[child, p[child]], r[p[child], child] = 2, 3
    r[j, j] = 1
    dist, rel = np.full((MAXJ, MAXJ), 8, np.int8), np.full((MAXJ, MAXJ), 5, np.int8)
    dist[:n, :n], rel[:n, :n] = np.minimum(d, 7), r
    return dist, rel


def statistics(index, rot, root, n=20000, seed=0):
    """Normalisation statistics from training frames only.

    Root x/z is clip-relative at sampling time, so its scale is taken from
    displacements within 2-second windows, not from absolute positions.
    """
    rng = np.random.default_rng(seed)
    train = [e for e in index if e["split"] == "train" and e["length"] >= CLIP]
    rots, heights, moves = [], [], []
    for _ in range(n):
        e = train[int(rng.integers(len(train)))]
        s = e["start"] + int(rng.integers(0, e["length"] - CLIP + 1))
        heights.append(root[s:s + CLIP:10, 1])
        moves.append((root[s + 1:s + CLIP:6, [0, 2]] - root[s, [0, 2]]).ravel())
        rots.append(rot[s:s + CLIP:20].reshape(-1, 6))
    r = np.concatenate(rots)
    r = r[np.abs(r - np.array([1, 0, 0, 0, 1, 0], np.float32)).sum(1) > 1e-6]   # skip padding
    y, d = np.concatenate(heights), np.concatenate(moves)
    return dict(rot_mean=r.mean(0).tolist(), rot_std=r.std(0).clip(0.05).tolist(),
                trans_mean=[0.0, float(y.mean()), 0.0],
                trans_std=[float(d.std()), float(y.std()), float(d.std())])


def bridge_curve(index, rot, root, stats, n=1500, seed=0):
    """How far a pose has drifted d frames after a known one, in normalised units.

    Sets the noise window of the keyframe bridge (src/bridge.py).
    Measured on rotations of real joints and on the root's displacement.
    """
    from dataset import WEIGHTS              # clips are drawn the way training draws them
    rng = np.random.default_rng(seed)
    train = [e for e in index if e["split"] == "train" and e["length"] >= CLIP]
    p = np.array([e["length"] - CLIP + 1 for e in train], np.float64)
    for ds in {e["dataset"] for e in train}:
        m = np.array([e["dataset"] == ds for e in train])
        p[m] *= WEIGHTS[ds] / p[m].sum()
    p /= p.sum()
    ident = np.array([1, 0, 0, 0, 1, 0], np.float32)
    sq, cnt = np.zeros(CLIP), np.zeros(CLIP)
    for _ in range(n):
        e = train[int(rng.choice(len(train), p=p))]
        s = e["start"] + int(rng.integers(0, e["length"] - CLIP + 1))
        r = np.asarray(rot[s:s + CLIP])
        real = np.abs(r[0] - ident).sum(-1) > 1e-6                       # not padding
        d = ((r - r[:1]) / np.asarray(stats["rot_std"]))[:, real]
        t = (np.asarray(root[s:s + CLIP]) - root[s]) / np.asarray(stats["trans_std"])
        sq += (d ** 2).sum((1, 2)) + (t ** 2).sum(1)
        cnt += d[0].size + 3
    return np.sqrt(sq / cnt).astype(np.float32)


def pack(root, holdout, force):
    out = f"{root}/packed"
    if os.path.exists(f"{out}/index.json") and not force:
        raise SystemExit(f"{out} already exists. Rerun with --force to rebuild it, and only when "
                         "no training job is running: jobs memory-map these arrays.")
    aist = {}
    for s in ("train", "val", "test"):
        for line in open(f"{AIST_SPLITS}/crossmodal_{s}.txt"):
            if line.strip():
                aist[line.strip()] = s
    files = sorted(f for f in glob.glob(f"{root}/*/*.npz") if "/packed/" not in f)
    lengths = []
    for f in files:
        with np.load(f) as d:
            lengths.append(len(d["root"]))
    total, S = int(np.sum(lengths)), len(files)

    os.makedirs(out, exist_ok=True)
    rot = np.lib.format.open_memmap(f"{out}/rot6d.npy", "w+", np.float32, (total, MAXJ, 6))
    pos = np.lib.format.open_memmap(f"{out}/root.npy", "w+", np.float32, (total, 3))
    con = np.lib.format.open_memmap(f"{out}/contacts.npy", "w+", np.float32, (total, 4))
    sk = dict(offsets=np.zeros((S, MAXJ, 3), np.float32), parents=np.zeros((S, MAXJ), np.int64),
              name_ids=np.zeros((S, MAXJ), np.int64), njoints=np.zeros(S, np.int64),
              feet=np.zeros((S, 4), np.int64), hips=np.zeros((S, 2), np.int64),
              dist=np.zeros((S, MAXJ, MAXJ), np.int8), rel=np.zeros((S, MAXJ, MAXJ), np.int8))
    index, at = [], 0
    for i, (f, T) in enumerate(zip(files, lengths)):
        d = np.load(f)
        names = [str(n) for n in d["names"]]
        J = len(names)
        rot[at:at + T] = 0
        rot[at:at + T, :, 0] = rot[at:at + T, :, 4] = 1.0         # padding joints = identity
        rot[at:at + T, :J] = d["rot6d"]
        pos[at:at + T], con[at:at + T] = d["root"], d["contacts"]
        parents = d["parents"].copy()
        parents[0] = 0
        sk["offsets"][i, :J], sk["parents"][i, :J] = d["offsets"], parents
        sk["name_ids"][i, :J] = [VOCAB.index(n) for n in names]
        sk["njoints"][i] = J
        sk["feet"][i] = [names.index(n) for n in FEET]
        sk["hips"][i] = [names.index("l_hip"), names.index("r_hip")]
        sk["dist"][i], sk["rel"][i] = graph(d["parents"], J)
        name, dataset, label = os.path.basename(f)[:-4], str(d["dataset"]), str(d["label"])
        index.append(dict(name=name, dataset=dataset, label=label, music=str(d["music"]),
                          start=at, length=T, split=split_of(dataset, name, label, aist, holdout)))
        at += T
    rot.flush(); pos.flush(); con.flush()
    np.savez(f"{out}/skeletons.npz", **sk)
    stats = statistics(index, rot, pos)
    np.save(f"{out}/bridge_curve.npy", bridge_curve(index, rot, pos, stats))
    json.dump(dict(vocab=VOCAB, maxj=MAXJ, fps=FPS, holdout=list(holdout), stats=stats,
                   sequences=index), open(f"{out}/index.json", "w"))

    print(f"  packed {S} sequences, {total / FPS / 3600:.2f} h; held out completely: "
          f"{', '.join(holdout) or 'nothing'}")
    splits = ("train", "val", "test", "unused")
    print(f"  {'dataset':10s} " + " ".join(f"{s:>14s}" for s in splits))
    for ds in sorted({e["dataset"] for e in index}):
        cells = []
        for s in splits:
            sel = [e for e in index if e["dataset"] == ds and e["split"] == s]
            cells.append(f"{len(sel):5d} {sum(e['length'] for e in sel) / 108000:6.2f} h")
        print(f"  {ds:10s} " + " ".join(cells))


# ================================================================ 6. dials
def _measure(path):
    d = np.load(path)
    names = [str(n) for n in d["names"]]
    height, leg = body_height(names, d["parents"], d["offsets"])
    J = d["joints"]
    starts = list(range(0, len(J) - WINDOW + 1, STRIDE))
    if not starts:
        return height, starts, np.zeros((0, len(NAMES)))
    # every window of the sequence at once: [W, WINDOW, J, 3]
    windows = np.moveaxis(np.lib.stride_tricks.sliding_window_view(J, WINDOW, axis=0)[::STRIDE], -1, 1)
    return height, starts, descriptors(windows, names, height, leg)


def dials(root, workers):
    """The five kinematic dials on every 2-second window (stride 15 frames).

    Percentile tables come from TRAINING windows with every dataset weighted
    equally, so that 19 hours of walking do not define what "fast" means for dance.
    """
    seqs = json.load(open(f"{root}/packed/index.json"))["sequences"]
    with Pool(workers) as pool:
        res = pool.map(_measure, [f"{root}/{e['dataset']}/{e['name']}.npz" for e in seqs], chunksize=8)
    raw = np.concatenate([r[2] for r in res])
    seq = np.concatenate([np.full(len(r[1]), i) for i, r in enumerate(res)])
    start = np.concatenate([np.array(r[1], np.int64) for r in res])
    heights = np.array([r[0] for r in res])
    ds = np.array([seqs[i]["dataset"] for i in seq])
    train = np.array([seqs[i]["split"] == "train" for i in seq])
    weight = np.zeros(len(raw))
    for name in np.unique(ds):
        m = train & (ds == name)
        if m.any():
            weight[m] = 1.0 / m.sum()
    quantiles = []
    for k in range(len(NAMES)):
        order = np.argsort(raw[train, k])
        cum = np.cumsum(weight[train][order])
        quantiles.append(np.interp(np.linspace(0, 1, 101), cum / cum[-1], raw[train, k][order]))
    quantiles = np.array(quantiles)
    np.savez(f"{root}/packed/dials.npz", raw=raw.astype(np.float32), seq=seq, start=start,
             quantiles=quantiles, heights=heights, names=np.array(NAMES))
    pct = percentile(raw, quantiles)
    print(f"  {len(raw)} windows of {WINDOW} frames, stride {STRIDE}")
    print(f"  {'dataset':10s} median percentile: " + "  ".join(NAMES))
    for name in sorted(set(ds)):
        print(f"  {name:10s} " + "  ".join(f"{v:6.2f}" for v in np.median(pct[ds == name], 0)))


# ================================================================ 7. check
def check(root, per_dataset=150):
    """Mean joint speed around each music beat, and beat alignment on own vs other tracks.

    Dancers slow to a local minimum on the beat, so an aligned dataset shows a
    dip at lag 0. A dip elsewhere means the audio is offset.
    """
    seqs = json.load(open(f"{root}/packed/index.json"))["sequences"]
    rng, lags, beat = np.random.default_rng(0), np.arange(-12, 13), 34

    def speed(J):
        v = np.linalg.norm(np.diff(lowpass(J.astype(np.float64)), axis=0), axis=-1).mean(1)
        return np.concatenate([v[:1], v])

    def bas(mb, beats, sigma=3.0):
        if len(mb) == 0 or len(beats) == 0:
            return np.nan
        return float(np.exp(-np.abs(beats[:, None] - mb[None]).min(1) ** 2 / (2 * sigma ** 2)).mean())

    print(f"  {'dataset':10s} {'seqs':>4s} {'bpm':>5s} {'BAS own':>8s} {'other':>6s} {'speed@beat':>10s} {'dip lag':>8s}")
    for ds in WAVS:
        adir = audio_dir(root, ds)
        items = [e for e in seqs if e["dataset"] == ds and e["music"]
                 and os.path.exists(f"{adir}/{e['music']}.npy")]
        tracks = sorted({e["music"] for e in items})
        prof, own, other, ratio, bpm, n = np.zeros(len(lags)), [], [], [], [], 0
        for k in rng.choice(len(items), min(len(items), per_dataset), replace=False):
            e = items[k]
            J = np.load(f"{root}/{ds}/{e['name']}.npz")["joints"]
            a = np.load(f"{adir}/{e['music']}.npy")
            T = min(len(J), len(a))
            if T < 150:
                continue
            s = speed(J[:T])
            b = np.flatnonzero(a[:T, beat])
            b = b[(b > 15) & (b < T - 15)]
            if len(b) < 4:
                continue
            sn = s / s.mean()
            prof += np.array([sn[b + l].mean() for l in lags])
            mb = np.where((s[1:-1] < s[:-2]) & (s[1:-1] < s[2:]))[0] + 1
            o = np.flatnonzero(np.load(f"{adir}/{tracks[int(rng.integers(len(tracks)))]}.npy")[:T, beat])
            own.append(bas(mb, b)); other.append(bas(mb, o[(o > 15) & (o < T - 15)]))
            ratio.append(sn[b].mean()); bpm.append(60 * FPS / np.median(np.diff(b)))
            n += 1
        prof /= max(n, 1)
        print(f"  {ds:10s} {n:4d} {np.median(bpm):5.0f} {np.nanmean(own):8.3f} {np.nanmean(other):6.3f} "
              f"{np.mean(ratio):10.3f} {lags[int(np.argmin(prof))]:+8d}")


STEPS = ("aistpp", "audio", "unify", "pack", "dials", "check")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", nargs="+", default=list(STEPS), choices=STEPS)
    ap.add_argument("--root", default=f"{PROC}/unified", help="where the unified store is written")
    ap.add_argument("--holdout", nargs="*", default=["motorica"], help="datasets with no training split")
    ap.add_argument("--force", action="store_true", help="let `pack` overwrite an existing store")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="files per dataset in `unify`, for testing")
    args = ap.parse_args()

    for step in args.steps:
        print(f"== {step}", flush=True)
        if step == "aistpp":
            aistpp_stitch(f"{RAW}/aistpp_hf_v3", f"{RAW}/aistpp_annotations/motions/motions",
                          f"{PROC}/motion_30fps")
            aistpp_sequences(f"{PROC}/motion_30fps", SMPL, f"{RAW}/aistpp_annotations/ignore_list.txt",
                             f"{PROC}/seq")
        elif step == "audio":
            extract_audio(args.root, args.workers)
        elif step == "unify":
            unify(args.root, args.workers, args.limit)
        elif step == "pack":
            pack(args.root, args.holdout, args.force)
        elif step == "dials":
            dials(args.root, args.workers)
        elif step == "check":
            check(args.root)


if __name__ == "__main__":
    main()
