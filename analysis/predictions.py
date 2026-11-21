"""Score the archived predictions against each project's held-out story points."""

import csv
import gzip
import hashlib
import json
from collections import defaultdict
from statistics import mean

import numpy as np


def midranks(values):
    """Assign each group of ties the average of its occupied ranks."""
    _, groups, counts = np.unique(values, return_inverse=True, return_counts=True)
    last_rank = np.cumsum(counts)
    return (last_rank - (counts - 1) / 2)[groups]


def project_means(root):
    manifest = json.loads((root / "data/splits.json").read_text())
    labels, row_digests = {}, {}
    for path in sorted((root / "data/splits").glob("*_test.csv")):
        project = path.name.removesuffix("_test.csv")
        withheld = manifest[path.name]["withheld_row_hashes"]
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        labels[project] = np.array(
            [row["Storypoint"] for row in rows], dtype=np.float32
        )
        identities = []
        for i, row in enumerate(rows):
            digest = (
                withheld.get(str(i))
                or hashlib.sha256(row["Issue"].encode()).hexdigest()
            )
            identities.append(f"{digest} {float(row['Storypoint']):.17g}")
        row_digests[project] = hashlib.sha256(
            "\n".join(identities).encode()
        ).hexdigest()

    label_ranks = {project: midranks(y) for project, y in labels.items()}
    seed_scores = defaultdict(list)
    with gzip.open(
        root / "results/test_predictions.csv.gz", "rt", newline=""
    ) as stream:
        for row in csv.DictReader(stream):
            project, model, method = row["project"], row["model"], row["method"]
            key = (project, model, method, int(row["k"]))
            if row_digests[project] != row["row_label_sha256"]:
                raise ValueError(f"Predictions and test rows differ for {project}")
            y = labels[project]
            scores = np.array(row["predictions_in_test_order"].split(), dtype=float)
            rho = np.corrcoef(midranks(scores), label_ranks[project])[1, 0]
            seed_scores[*key, "spearman"].append(float(rho))
            if method == "Regression":
                # The published scalar heads compute MAE in float32.
                mae = np.abs(scores.astype(np.float32) - y).mean()
                seed_scores[*key, "mae"].append(float(mae))
    return list(labels), {key: mean(scores) for key, scores in seed_scores.items()}
