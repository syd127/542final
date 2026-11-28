"""Fixed-length clips from the packed multi-skeleton store (src/pack_unified.py).

A clip is CLIP frames of one sequence, canonicalised to its first frame (root at
the xz origin, facing +z), with the skeleton it was performed on:

    x         [T,J,9]  per-joint token: 6D local rotation, plus root translation
                       in the last three channels of joint 0 (zero elsewhere)
    jmask     [J]      1 for real joints, 0 for padding
    offsets   [J,3]    rest offsets, metres
    parents   [J]      parent index (0 for the root and for padding)
    name_ids  [J]      index into the shared joint-name vocabulary
    dist, rel [J,J]    graph hop distance and relation type, for attention bias
    feet      [4]      l_ankle, l_toe, r_ankle, r_toe joint indices
    contacts  [T,4]    foot contact labels
    dataset   scalar   index into DATASETS

Features are normalised with pooled statistics; `denorm` undoes it.
"""
import json, os

import numpy as np
import torch
from torch.utils.data import Dataset

CLIP = 60
DATASETS = ["aistpp", "finedance", "motorica", "lafan1", "100style"]
# Sampling weights. 100STYLE is 40% of the hours but one actor walking, so
# datasets are drawn with fixed weights that favour dance, not by size.
WEIGHTS = {"aistpp": 0.22, "finedance": 0.26, "motorica": 0.20, "lafan1": 0.14, "100style": 0.18}


def _rot_of_6d(d6):
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    a2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = a2 / np.linalg.norm(a2, axis=-1, keepdims=True)
    return np.stack([b1, b2, np.cross(b1, b2)], axis=-2)


class Store:
    """The packed arrays, memory-mapped, plus the index and statistics."""

    def __init__(self, root):
        p = os.path.join(root, "packed")
        meta = json.load(open(os.path.join(p, "index.json")))
        self.seqs, self.vocab, self.maxj = meta["sequences"], meta["vocab"], meta["maxj"]
        self.stats = {k: np.asarray(v, np.float32) for k, v in meta["stats"].items()}
        self.rot = np.load(os.path.join(p, "rot6d.npy"), mmap_mode="r")
        self.root = np.load(os.path.join(p, "root.npy"), mmap_mode="r")
        self.con = np.load(os.path.join(p, "contacts.npy"), mmap_mode="r")
        self.sk = dict(np.load(os.path.join(p, "skeletons.npz")))


class Clips(Dataset):
    def __init__(self, store, split, exclude=(), train=True, samples_per_epoch=20000,
                 per_dataset=48, seed=0):
        self.s, self.train, self.n = store, train, samples_per_epoch
        ids = [i for i, e in enumerate(store.seqs)
               if e["split"] == split and e["length"] >= CLIP
               and (not train or e["dataset"] not in exclude)]
        self.by_ds = {}
        for i in ids:
            self.by_ds.setdefault(store.seqs[i]["dataset"], []).append(i)
        self.ds_names = sorted(self.by_ds, key=DATASETS.index)
        w = np.array([WEIGHTS[d] for d in self.ds_names])
        self.ds_p = w / w.sum()
        self.seq_p = {}
        for d, lst in self.by_ds.items():
            L = np.array([store.seqs[i]["length"] - CLIP + 1 for i in lst], np.float64)
            self.seq_p[d] = L / L.sum()
        if not train:                       # a fixed, evenly spread set of windows
            rng = np.random.default_rng(seed)
            self.fixed = []
            for d in self.ds_names:
                for _ in range(per_dataset):
                    i = self.by_ds[d][int(rng.choice(len(self.by_ds[d]), p=self.seq_p[d]))]
                    self.fixed.append((i, int(rng.integers(0, store.seqs[i]["length"] - CLIP + 1))))

    def __len__(self):
        return self.n if self.train else len(self.fixed)

    def __getitem__(self, idx):
        s = self.s
        if self.train:
            d = self.ds_names[np.random.choice(len(self.ds_names), p=self.ds_p)]
            i = self.by_ds[d][np.random.choice(len(self.by_ds[d]), p=self.seq_p[d])]
            start = np.random.randint(0, s.seqs[i]["length"] - CLIP + 1)
        else:
            i, start = self.fixed[idx]
        e = s.seqs[i]
        a = e["start"] + start
        rot = np.array(s.rot[a:a + CLIP])                    # [T,J,6]
        root = np.array(s.root[a:a + CLIP])                  # [T,3]
        off = s.sk["offsets"][i]

        # Canonicalise: face +z at frame 0. Both hips are children of the root in
        # every skeleton, so the facing direction needs only the root rotation.
        R0 = _rot_of_6d(rot[:, 0].astype(np.float64))        # [T,3,3]
        lh, rh = s.sk["hips"][i]
        across = R0[0] @ (off[lh] - off[rh]).astype(np.float64)
        fwd = np.cross(across, [0.0, 1.0, 0.0])
        yaw = np.arctan2(fwd[0], fwd[2])
        c, sn = np.cos(-yaw), np.sin(-yaw)
        Ry = np.array([[c, 0.0, sn], [0.0, 1.0, 0.0], [-sn, 0.0, c]])
        root = (root - [root[0, 0], 0.0, root[0, 2]]) @ Ry.T
        rot[:, 0] = (Ry @ R0)[:, :2, :].reshape(CLIP, 6)

        st = s.stats
        x = np.zeros((CLIP, s.maxj, 9), np.float32)
        x[..., :6] = (rot - st["rot_mean"]) / st["rot_std"]
        x[:, 0, 6:] = (root - st["trans_mean"]) / st["trans_std"]
        J = int(s.sk["njoints"][i])
        jmask = np.zeros(s.maxj, np.float32)
        jmask[:J] = 1.0
        x *= jmask[None, :, None]
        return dict(
            x=torch.from_numpy(x), jmask=torch.from_numpy(jmask),
            offsets=torch.from_numpy(off), parents=torch.from_numpy(s.sk["parents"][i]),
            name_ids=torch.from_numpy(s.sk["name_ids"][i]),
            dist=torch.from_numpy(s.sk["dist"][i].astype(np.int64)),
            rel=torch.from_numpy(s.sk["rel"][i].astype(np.int64)),
            feet=torch.from_numpy(s.sk["feet"][i]),
            contacts=torch.from_numpy(np.array(s.con[a:a + CLIP])),
            dataset=torch.tensor(DATASETS.index(e["dataset"])))


def rotation_6d_to_matrix(d6):
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = torch.nn.functional.normalize(a1, dim=-1)
    b2 = torch.nn.functional.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack((b1, b2, torch.cross(b1, b2, dim=-1)), dim=-2)


def decode(x, stats, offsets, parents):
    """Normalised tokens [B,T,J,9] -> joint positions [B,T,J,3] in metres.

    Forward kinematics with a different skeleton per batch element. Parents
    precede children in every dataset, so one pass over the joint index works;
    each joint looks up its own parent's transform.
    """
    rot = x[..., :6] * stats["rot_std"] + stats["rot_mean"]
    root = x[:, :, 0, 6:] * stats["trans_std"] + stats["trans_mean"]
    R = rotation_6d_to_matrix(rot)                            # [B,T,J,3,3]
    B, T, J = R.shape[:3]
    ar = torch.arange(B, device=x.device)
    gR, gp = [R[:, :, 0]], [root]
    for j in range(1, J):
        p = parents[:, j]
        Rp = torch.stack(gR, 1)[ar, p]                        # [B,T,3,3]
        pp = torch.stack(gp, 1)[ar, p]                        # [B,T,3]
        gR.append(Rp @ R[:, :, j])
        gp.append(pp + (Rp @ offsets[:, None, j, :, None]).squeeze(-1))
    return torch.stack(gp, 2)
