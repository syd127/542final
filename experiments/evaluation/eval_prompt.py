"""Paired caption adherence, latent-action priors and inference-only prompt ablations."""
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_common import (CLIP, Evaluation, batches, dial_fields, dials, digest, noise_for,
                         parser, sample, sequence_ids, windows, write_rows)
from generate import ids_to_codes
import kinematics as kin
import language as lang


def words(text):
    return tuple(re.findall(r"[a-z0-9]+", text.casefold()))


@dataclass(frozen=True)
class TrainingCaption:
    caption: str
    sequence_id: int
    start: int
    row: int


class TextRetrieval:
    def __init__(self, training, manner):
        self.attributes = {words(word): (dial, level)
                           for dial, values in manner.items() for level, word in enumerate(values)}
        unique = {}
        for entry in sorted(training, key=lambda e: (e.sequence_id, e.start, e.row)):
            unique.setdefault(self.parse(entry.caption), entry)
        if not unique:
            raise ValueError("The retrieval bank has no training captions")
        self.entries = list(unique.items())

    def parse(self, caption):
        action, attributes = [], {}
        for part in caption.split(","):
            tokens = words(part)
            if tokens in self.attributes:
                dial, level = self.attributes[tokens]
                attributes.setdefault(dial, level)
            else:
                action.extend(tokens)
        return tuple(action), tuple(sorted(attributes.items()))

    def query(self, caption: str):
        """Rank action words first, then explicitly requested attributes."""
        action, attrs = self.parse(caption)
        action_words = set(action)
        def rank(item):
            (candidate, values), entry = item
            other = set(candidate)
            overlap = len(action_words & other)
            jaccard = overlap / max(1, len(action_words | other))
            values = dict(values)
            exact = sum(values.get(k) == level for k, level in attrs)
            missing = sum(k not in values for k, _ in attrs)
            distance = sum(abs(values[k] - level) for k, level in attrs if k in values)
            return (bool(action) and action == candidate, jaccard, exact, -missing, -distance,
                    -entry.sequence_id, -entry.start, -entry.row)
        picked = max(self.entries, key=rank)
        action_exact, overlap, exact, *_ = rank(picked)
        tier = "exact_action" if action_exact else "action_overlap" if overlap else "no_action_match"
        if action_exact and attrs and exact == len(attrs):
            tier = "exact_requested_text"
        return picked[1], tier


def audio_locations(root):
    lang.MUSIC.update(
        aistpp=str(root / "audio_30fps"), finedance=str(root / "unified/audio/finedance"),
        motorica=str(root / "unified/audio/motorica"))


def phrase(store, seq):
    entry = store.seqs[seq]
    return kin.label_phrase(entry["dataset"], entry["label"], entry["name"])


class Captions:
    def __init__(self, ev, prior):
        self.ev = ev
        self.data = lang.Windows(ev.args.data, ev.args.codes, ev.args.split, train=False)
        self.data.audio_stats = prior["audio_stats"]
        measured = np.load(Path(ev.args.data) / "packed/dials.npz")
        self.raw = measured["raw"]
        self.quantiles = measured["quantiles"]
        self.index = {(int(s), int(t)): i for i, (s, t) in enumerate(zip(self.data.seq, self.data.start))}
        cfg = set(prior["args"].get("exclude", ()))
        phrases = np.array([phrase(ev.store, s) for s in range(len(ev.store.seqs))])
        train_seqs = np.array([e["split"] == "train" and e["dataset"] not in cfg for e in ev.store.seqs])
        eligible = train_seqs[self.data.seq]
        self.level = {}
        level = kin.NAMES.index("level")
        self.data.pct[:, level] = kin.percentile(self.raw, self.quantiles)[:, level]
        for ds in np.unique(self.data.ds):
            mask = self.data.ds == ds
            ref = np.sort(self.raw[mask & eligible, level])
            if len(ref):
                self.level[ds] = ref
                self.data.pct[mask, level] = np.searchsorted(ref, self.raw[mask, level]) / len(ref)
        self.train = np.flatnonzero(eligible)
        self.by_phrase = {}
        for word in np.unique(phrases[train_seqs]):
            self.by_phrase[word] = self.train[phrases[self.data.seq[self.train]] == word]
        # A train-only centroid lookup reports coverage for exact 'what' labels.
        self.centroid_names = sorted(self.by_phrase)
        self.centroids = np.array([self.data.pct[self.by_phrase[key]].mean(0) for key in self.centroid_names])

    def percentile(self, raw, dataset):
        pct = kin.percentile(np.array(raw), self.quantiles).clip(0, 1)
        if dataset in self.level:
            k = kin.NAMES.index("level")
            ref = self.level[dataset]
            pct[k] = np.searchsorted(ref, raw[k]) / len(ref)
        return pct

    def retrieval_bank(self):
        data = self.data
        return TextRetrieval((TrainingCaption(data.text(r), int(data.seq[r]), int(data.start[r]), int(r))
                              for r in self.train), kin.MANNER)

    def inputs(self, rows):
        items = []
        for r in rows:
            seq = int(self.data.seq[r])
            a = self.data.audio(self.ev.store.seqs[seq], int(self.data.start[r]))
            m, s = self.data.audio_stats
            prev = int(self.data.prev[r])
            items.append(dict(
                text=self.data.text(r), has_audio=torch.tensor(a is not None),
                audio=torch.from_numpy(((a - m) / s).astype(np.float32) if a is not None
                                       else np.zeros((CLIP, lang.AUDIO_DIM), np.float32)),
                has_prev=torch.tensor(prev >= 0),
                prev=torch.from_numpy(self.data.codes[prev] if prev >= 0 else np.zeros(4, np.int64)),
                codes=torch.from_numpy(self.data.codes[r])))
        return lang.to_dev(lang.collate(items), self.ev.device)


def mask_for(texts, device, flags):
    return torch.tensor(flags, dtype=torch.bool, device=device).expand(len(texts), 3)


@torch.no_grad()
def tokens(lm, text, context, flags, seed, items, guidance=1.):
    device = context["prev"].device
    use = mask_for(text, device, flags)
    no_text = use.clone()
    no_text[:, 0] = False
    inputs = torch.full((len(text), 4), lang.N_CODES, dtype=torch.long, device=device)
    out = torch.empty_like(inputs)
    draws = np.stack([np.random.default_rng([seed, int(s), int(t)]).random(4) for s, t in items])
    draws = torch.as_tensor(draws, device=device)
    for i in range(4):
        logits = lm(text, context, use, inputs)[:, i]
        if guidance != 1.:
            blind = lm(text, context, no_text, inputs)[:, i]
            logits = blind + guidance * (logits - blind)
        cdf = logits.float().softmax(-1).cumsum(-1)
        out[:, i] = (draws[:, i, None] > cdf).sum(1).clamp(max=lang.N_CODES - 1)
        if i < 3:
            inputs[:, i + 1] = out[:, i]
    return out


def emit(ev, captions, rows, requests, name, seed, x, batch, ids=None, extras=None):
    raw = dials(ev.decode(x, batch), batch, ev.store.vocab)
    for i, (request, dial) in enumerate(zip(requests, raw)):
        item = request["item"]
        row = ev.row(item, name, seed)
        percentile = captions.percentile(dial, row["dataset"])
        actual = dict(kin.manner_phrases(percentile))
        expected = {k: word for k, levels in kin.MANNER.items() for word in levels
                    if word in request["expected"].split(", ")}
        what = request["expected"].split(", ")[0] if request["suite"] == "planner" else phrase(ev.store, item[0])
        row.update(suite=request["suite"], caption=request["caption"], expected=request["expected"],
                   source_what=what, **dial_fields("raw", dial), **dial_fields("pct", percentile))
        for k, word in expected.items():
            row[f"hit_{k}"] = int(actual.get(k) == word)
            row[f"asked_{k}"] = kin.MANNER[k].index(word)
        supported = what in captions.by_phrase
        row["what_supported"] = int(supported)
        if supported:
            predicted = captions.centroid_names[np.argmin(((captions.centroids - percentile) ** 2).sum(1))]
            row.update(what_predicted=predicted, what_centroid_hit=int(predicted == what))
        if ids is not None:
            row["codes"] = " ".join(map(str, ids[i].tolist()))
        if extras:
            row.update(extras[i])
        rows.append(row)


def run_captions(ev, captions, lm, selected):
    rows, bits = [], []
    data = captions.data
    settings = {
        "text_only": (1, 0, 0), "no_text": (0, 0, 0), "music_only": (0, 1, 0),
        "previous_only": (0, 0, 1), "text_previous": (1, 0, 1), "all": (1, 1, 1),
    }
    for dataset, entries in selected.items():
        for items in batches(entries, ev.args.batch_size):
            meas_rows = [captions.index[k] for k in items]
            requests = [dict(item=item, caption=data.text(r), expected=data.text(r), suite="caption")
                        for item, r in zip(items, meas_rows)]
            context = captions.inputs(meas_rows)
            text = context["text"]
            act = context["codes"]
            target = ev.batch(items)
            emit(ev, captions, rows, requests, "real", -1, target["x"], target, act)
            start = torch.full_like(act[:, :1], lang.N_CODES)
            teacher = torch.cat((start, act[:, :-1]), 1)
            with ev.amp():
                for label, flags in settings.items():
                    logits = lm(text, context, mask_for(text, ev.device, flags), teacher)
                    loss = F.cross_entropy(logits.flatten(0, 1), act.flatten(), reduction="none")
                    values = (loss.reshape(-1, 4).mean(1) / math.log(2)).tolist()
                    for i, item in enumerate(items):
                        bits.append(ev.row(item, label, -1) | dict(
                            bits_per_action=values[i], has_music=int(context["has_audio"][i]),
                            has_previous=int(context["has_prev"][i])))
                for seed in ev.args.seeds:
                    no = tokens(lm, text, context, (0, 0, 0), seed, items)
                    yes = tokens(lm, text, context, (1, 0, 0), seed, items)
                    variants = [("phi_no_text", no, 1, None), ("phi_text", yes, 1, None),
                                ("oracle", act, 1, None)]
                    if seed == ev.args.seeds[0]:
                        guided = tokens(lm, text, context, (1, 0, 0), seed, items, guidance=3.)
                        variants += [("text_guidance_3", guided, 1, None),
                                     ("action_guidance_2.5", yes, 2.5, None),
                                     ("both_guidance", guided, 2.5, None)]
                    eps = noise_for(target, items, seed)
                    for label, codes, strength, extra in variants:
                        x = sample(ev, target, ids_to_codes(ev.model.encoder.fsq, codes), eps, guidance=strength)
                        emit(ev, captions, rows, requests, label, seed, x, target, codes, extra)
        print(f"prompt: {dataset} {len(entries)} paired captions", flush=True)
        ev.save("prompt", rows)
        ev.save("prior_bits", bits)


def sweep_requests(ev, selected):
    plans = []
    selected_phrases = set()
    for dataset, items in selected.items():
        picked = 0
        for item in items:
            what = phrase(ev.store, item[0])
            if what in selected_phrases:
                continue
            selected_phrases.add(what)
            for phrases in kin.MANNER.values():
                for word in phrases:
                    text = f"{what}, {word}"
                    plans.append(dict(item=item, caption=text, expected=text, suite="sweep"))
            picked += 1
            if picked == 2:
                break
    return plans


PLANNER_CASES = [
    ("aistpp", "start a house dance without leaving your spot, then cover a lot of ground",
     ("house dance, staying in one spot", "house dance, covering a lot of ground")),
    ("lafan1", "start walking very low to the ground, then keep walking tall and upright",
     ("walking, very low to the ground", "walking, tall and upright")),
]


def planner_requests(ev, selected):
    if ev.args.no_planner:
        return []
    # Planner uses the repository's trained phrase vocabulary on the supplied index.
    planner = lang.Planner(model_dir=ev.args.phi, device=ev.device.type,
                           index_path=str(Path(ev.args.data) / "packed/index.json"))
    requests = []
    for dataset, raw, expected in PLANNER_CASES:
        items = selected[dataset]
        if not items:
            continue
        planned, _ = planner.plan(raw, len(expected))
        for i, caption in enumerate(expected):
            item = items[min(i, len(items) - 1)]
            requests.append(dict(item=item, caption=raw, expected=caption, suite="planner", condition="direct"))
            requests.append(dict(item=item, caption=planned[i] if i < len(planned) else raw,
                                 expected=caption, suite="planner", condition="planned",
                                 planner_fallback=int(i >= len(planned))))
    return requests


def run_sweeps(ev, captions, lm, requests, name):
    rows = []
    for portion in batches(requests, ev.args.batch_size):
        items = [r["item"] for r in portion]
        text = [r["caption"] for r in portion]
        meas = [captions.index[k] for k in items]
        context = captions.inputs(meas)
        target = ev.batch(items)
        for seed in ev.args.seeds:
            with ev.amp():
                ids = tokens(lm, text, context, (1, 0, 0), seed, items)
            out = sample(ev, target, ids_to_codes(ev.model.encoder.fsq, ids),
                         noise_for(target, items, seed))
            offset = len(rows)
            emit(ev, captions, rows, portion, name, seed, out, target, ids)
            for row, request in zip(rows[offset:], portion):
                if "condition" in request:
                    row["condition"] = request["condition"]
                    row["planner_fallback"] = request.get("planner_fallback", 0)
    ev.save(name, rows)


def retrieval_plan(captions, source, seeds):
    bank = captions.retrieval_bank()
    with source.open() as handle:
        real = [row for row in csv.DictReader(handle) if row["condition"] == "real"]
    if not real:
        raise ValueError("The source CSV has no reference captions")
    items = [(int(row["sequence_id"]), int(row["start"])) for row in real]
    if len(set(items)) != len(items):
        raise ValueError("The source CSV contains duplicate reference windows")
    plan = []
    for row, item in zip(real, items):
        entry, tier = bank.query(row["caption"])
        target = captions.ev.store.seqs[item[0]]
        donor = captions.ev.store.seqs[entry.sequence_id]
        if target["split"] != captions.ev.args.split or item not in captions.index or donor["split"] != "train":
            raise ValueError("Source window or retrieval donor has an unexpected split")
        plan.append(dict(sequence_id=item[0], start=item[1], dataset=target["dataset"],
                         caption=row["caption"], donor_sequence_id=entry.sequence_id,
                         donor_start=entry.start, donor_split=donor["split"], match_rule=tier,
                         donor_row=entry.row))
    return [row | {"seed": seed} for seed in seeds for row in plan]


def run_retrieval(ev, captions, plan):
    rows = []
    for seed in ev.args.seeds:
        for portion in batches([r for r in plan if r["seed"] == seed], ev.args.batch_size):
            items = [(r["sequence_id"], r["start"]) for r in portion]
            requests = [dict(item=item, caption=r["caption"], expected=r["caption"], suite="caption")
                        for item, r in zip(items, portion)]
            batch = ev.batch(items)
            ids = torch.as_tensor(captions.data.codes[[r["donor_row"] for r in portion]], device=ev.device)
            x = sample(ev, batch, ids_to_codes(ev.model.encoder.fsq, ids), noise_for(batch, items, seed))
            emit(ev, captions, rows, requests, "retrieval_text_only", seed, x, batch, ids, portion)
    ev.save("retrieval_text_only", rows)


@torch.no_grad()
def main():
    p = parser(__doc__)
    p.add_argument("--prior", default="weights/prior.pt")
    p.add_argument("--phi", default=lang.MODEL)
    p.add_argument("--codes", default="bridge_loo")
    p.add_argument("--no-planner", action="store_true")
    p.add_argument("--no-sweep", action="store_true")
    p.add_argument("--retrieval-source", type=Path, help="Run only caption retrieval on reference rows from this CSV")
    p.add_argument("--plan-only", action="store_true", help="Write retrieval assignments without loading the generator")
    args = p.parse_args()
    audio_locations(Path(args.data).parent)
    if args.plan_only and not args.retrieval_source:
        p.error("--plan-only requires --retrieval-source")
    s = torch.load(args.prior, map_location="cpu", weights_only=False)
    if s["args"]["codes"] != args.codes:
        raise ValueError("prior and packed action codes must use the same tag")
    if args.plan_only:
        from types import SimpleNamespace
        from dataset import Store
        args.out.mkdir(parents=True, exist_ok=False)
        captions = Captions(SimpleNamespace(store=Store(args.data), args=args), s)
        write_rows(args.out / "retrieval_plan.csv", retrieval_plan(captions, args.retrieval_source, args.seeds))
        return
    ev = Evaluation(args)
    ev.metadata["prior_step"] = s["step"]
    ev.metadata["prior_sha256"] = digest(args.prior)
    ev.metadata["motorica_level"] = "pooled percentile table; per-dataset training windows for seen skeletons"
    captions = Captions(ev, s)
    if args.retrieval_source:
        ev.metadata["retrieval_source_sha256"] = digest(args.retrieval_source)
        run_retrieval(ev, captions, retrieval_plan(captions, args.retrieval_source, args.seeds))
        return
    selected = {k: windows(ev.store, v, args.windows) for k, v in sequence_ids(
        ev.store, args.split, args.max_seqs)}
    plans = planner_requests(ev, selected)
    torch.cuda.empty_cache()
    rank = s["args"]["rank"]
    lm = lang.ActionLM(args.phi, r=rank, alpha=2 * rank, half=ev.device.type == "cuda").to(ev.device).eval()
    state = lm.load_state_dict(s["model"], strict=False)
    missing_adapters = set(state.missing_keys) & set(lm.trainable())
    if state.unexpected_keys or missing_adapters:
        raise RuntimeError(f"Phi checkpoint mismatch: {state.unexpected_keys}, {sorted(missing_adapters)}")
    run_captions(ev, captions, lm, selected)
    if not args.no_sweep:
        run_sweeps(ev, captions, lm, sweep_requests(ev, selected), "dial_sweep")
    if plans:
        run_sweeps(ev, captions, lm, plans, "planner")


if __name__ == "__main__":
    main()
