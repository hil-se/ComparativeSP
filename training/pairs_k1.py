import numpy as np


def sample_pairs(labels, seed):
    """One unequal-label pair anchored at each item; unordered duplicates excluded."""
    labels = np.asarray(labels)
    n = len(labels)
    _, counts = np.unique(labels, return_counts=True)
    if n < 3 or (n * n - int(counts @ counts)) // 2 < n:
        raise ValueError("Too few distinct unequal-label pairs for k=1")
    rng = np.random.default_rng(seed)
    # A bounded retry handles a greedy dead end instead of an unbounded loop.
    for attempt in range(64):
        seen, rows = set(), []
        for a in rng.permutation(n):
            candidates = rng.permutation(np.flatnonzero(labels != labels[a]))
            for b in candidates:
                key = tuple(sorted((int(a), int(b))))
                if key not in seen:
                    seen.add(key)
                    rows.append((int(a), int(b), 1 if labels[a] > labels[b] else -1))
                    break
            else:
                break
        if len(rows) == n:
            return np.asarray(rows, dtype=np.int64), attempt + 1
    raise ValueError("Could not allocate k=1 pairs without duplicates")
