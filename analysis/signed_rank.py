from statistics import mean


def signed_rank(a, b):
    pairs = [x - y for x, y in zip(a, b)]
    diff = [d for d in pairs if d]
    # Doubled midranks are integers, including in the presence of ties.
    ranks = [
        2 * sum(abs(x) < abs(d) for x in diff) + sum(abs(x) == abs(d) for x in diff) + 1
        for d in diff
    ]
    total = sum(ranks)
    positive = sum(r for r, d in zip(ranks, diff) if d > 0)
    counts = [1] + [0] * total
    for r in ranks:
        for i in range(total, r - 1, -1):
            counts[i] += counts[i - r]
    tail = min(positive, total - positive)
    return {
        "raw": min(1, 2 * sum(counts[: tail + 1]) / 2 ** len(diff)),
        "rbc": (2 * positive - total) / total if total else 0,
        "delta": float(mean(pairs)),
    }


def holm(items):
    running = 0
    for i, entry in enumerate(sorted(items, key=lambda row: row["raw"])):
        running = max(running, min(1, (len(items) - i) * entry["raw"]))
        entry["holm"] = running
