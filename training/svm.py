import csv
import json
import shutil
import time
import warnings
from pathlib import Path

import numpy as np
import pairwise as rq3
import regression as baseline


def read(path):
    return json.loads(Path(path).read_text())


def pair_path(p, project, seed):
    return Path(p["pair_source_dir"]) / project / f"seed-{seed:02}" / "train-pairs.csv"


def check_pairs(path, y, hashes, k, digest):
    if baseline.sha256(path) != digest:
        raise ValueError("Training pair file differs from pinned neural reference")
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    if [int(r["pair"]) for r in rows] != list(range(len(rows))):
        raise ValueError("Wrong pair row order")
    pairs = np.array(
        [[int(r["a_row"]), int(r["b_row"]), int(r["label"])] for r in rows],
        dtype=np.int64,
    )
    if pairs.shape != (len(y) * k, 3):
        raise ValueError("Wrong training pair count")
    a, b = pairs[:, 0], pairs[:, 1]
    if np.any(a < 0) or np.any(b < 0) or np.any(a >= len(y)) or np.any(b >= len(y)):
        raise ValueError("Pair refers outside training rows")
    if not np.array_equal(np.bincount(a, minlength=len(y)), np.full(len(y), k)):
        raise ValueError("Wrong training anchor budget")
    if len({tuple(sorted((i, j))) for i, j in zip(a, b)}) != len(rows):
        raise ValueError("Duplicate training pair")
    for r, (i, j, label) in zip(rows, pairs):
        if (r["a_text_sha256"], r["b_text_sha256"]) != (hashes[i], hashes[j]):
            raise ValueError("Pair text misalignment")
        if float(r["a_storypoint"]) != float(y[i]) or float(r["b_storypoint"]) != float(
            y[j]
        ):
            raise ValueError("Pair storypoint misalignment")
        if y[i] == y[j] or label != np.sign(y[i] - y[j]):
            raise ValueError("Wrong pair label or tie")
    return pairs


def pair_match(p, project, seed):
    expected = p["neural_pair_sha256"][f"{project}/{seed}"]
    target = Path(p["results_dir"]) / project / f"seed-{seed:02}" / "train-pairs.csv"
    if (
        baseline.sha256(pair_path(p, project, seed)) != expected
        or baseline.sha256(target) != expected
    ):
        raise ValueError("SVM pairs differ from saved neural training pairs")
    return expected


def fit_one(p, project, seed):
    import sklearn
    import torch
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.svm import LinearSVC

    torch.set_num_threads(1)
    started = time.monotonic()
    target = Path(p["results_dir"]) / project / f"seed-{seed:02}"
    target.mkdir(parents=True, exist_ok=True)
    if (target / "metrics.json").exists():
        row = read(target / "metrics.json")
        rq3.check_tags(p, row)
        pair_match(p, project, seed)
        return row
    features, labels, hashes = baseline.load_features(p["encoder"], project, "train")
    x, y = features.numpy(), labels.numpy()
    digest = p["neural_pair_sha256"][f"{project}/{seed}"]
    source = pair_path(p, project, seed)
    pairs = check_pairs(source, y, hashes, p["k"], digest)
    shutil.copyfile(source, target / "train-pairs.csv")
    estimator = LinearSVC(**p["svm_settings"], random_state=seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(x[pairs[:, 0]] - x[pairs[:, 1]], pairs[:, 2])
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    weight = estimator.coef_.reshape(-1)
    np.save(target / "weight.npy", weight, allow_pickle=False)
    # Test data is accessed only after the final, fixed-parameter model is fitted.
    te = baseline.load_features(p["encoder"], project, "test")
    scores = {}
    for split, xx, yy, hh in [
        ("train", x, y, hashes),
        ("test", te[0].numpy(), te[1].numpy(), te[2]),
    ]:
        prediction = estimator.decision_function(xx).reshape(-1)
        scores[split] = dict(spearman=rq3.spearman(prediction, yy))
        rq3.save_csv(
            target / f"{split}-predictions.csv",
            ["row", "text_sha256", "Storypoint", "score"],
            zip(range(len(yy)), hh, yy.tolist(), prediction.tolist()),
        )
    row = dict(
        **rq3.tags(p),
        project=project,
        seed=seed,
        k=p["k"],
        training_split="train",
        fit_rows=len(y),
        train_pair_count=len(pairs),
        train_pairs_sha256=digest,
        converged=converged,
        n_iter=int(estimator.n_iter_),
        sklearn_version=sklearn.__version__,
        seconds=time.monotonic() - started,
        **scores,
    )
    baseline.write_json(target / "metrics.json", row)
    return row
