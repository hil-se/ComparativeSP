"""Cross-check every stored seed metric using row-aligned held-out predictions."""

import csv
import gzip
import hashlib
import json
from math import isclose, isfinite
from statistics import correlation, mean


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranked = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[i]] == values[order[j]]:
            j += 1
        for index in order[i:j]:
            ranked[index] = (i + j + 1) / 2
        i = j
    return ranked


def verify(root, expected):
    manifest = json.loads((root / "data/splits.json").read_text())
    labels_by_project = {}
    for name, metadata in manifest.items():
        if not name.endswith("_test.csv"):
            continue
        with (root / "data/splits" / name).open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        labels = [float(r["Storypoint"]) for r in rows]
        identities = []
        for i, (row, y) in enumerate(zip(rows, labels)):
            digest = metadata["withheld_row_hashes"].get(
                str(i), hashlib.sha256(row["Issue"].encode()).hexdigest()
            )
            identities.append(f"{digest} {y:.17g}")
        sha = hashlib.sha256("\n".join(identities).encode()).hexdigest()
        labels_by_project[name.removesuffix("_test.csv")] = (labels, ranks(labels), sha)
    seen = set()
    count = 0
    with gzip.open(
        root / "results/test_predictions.csv.gz", "rt", newline=""
    ) as stream:
        for row in csv.DictReader(stream):
            key = (
                row["project"],
                row["model"],
                row["method"],
                int(row["k"]),
                int(row["seed"]),
            )
            if key not in expected or key in seen:
                raise ValueError(f"Unexpected prediction record {key}")
            seen.add(key)
            labels, label_ranks, sha = labels_by_project[row["project"]]
            predictions = [float(x) for x in row["predictions_in_test_order"].split()]
            if (
                sha != row["row_label_sha256"]
                or len(predictions) != len(labels)
                or not all(map(isfinite, predictions))
            ):
                raise ValueError(f"Test row/label identity differs for {key}")
            metrics = expected[key]
            score = correlation(label_ranks, ranks(predictions))
            if not isclose(score, metrics["spearman"], abs_tol=1e-9):
                raise ValueError(f"Recomputed Spearman differs for {key}")
            if "mae" in metrics:
                mae = mean(abs(p - y) for p, y in zip(predictions, labels))
                if not isclose(mae, metrics["mae"], rel_tol=3e-7, abs_tol=2e-6):
                    raise ValueError(f"Recomputed MAE differs for {key}")
            count += len(predictions)
    if seen != set(expected):
        raise ValueError("The prediction archive is incomplete")
    return count
