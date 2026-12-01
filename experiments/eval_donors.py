"""Seeded cross-sequence assignments and explicit target exclusions."""
from collections import Counter
import random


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
