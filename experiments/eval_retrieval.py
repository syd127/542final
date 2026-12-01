"""Caption-only action retrieval over deterministic training captions."""
from dataclasses import dataclass
import re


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
