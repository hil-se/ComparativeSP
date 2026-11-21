"""Fit the training-only LinearSVM to differences between paired embeddings."""

from pathlib import Path

import numpy as np
import pairwise
import regression
from sklearn.svm import LinearSVC


def fit_one(config, settings, project, seed, k, train, pairs, work):
    target = Path(work) / "svm" / f"k-{k}" / project / f"seed-{seed:02}"
    target.mkdir(parents=True, exist_ok=True)
    x = train[0].numpy()
    a, b, signs = pairs.T
    estimator = LinearSVC(**settings, random_state=seed)
    estimator.fit(x[a] - x[b], signs)
    np.save(target / "weight.npy", estimator.coef_.ravel())
    result = {
        "project": project,
        "seed": seed,
        "k": k,
        "train_pair_count": len(pairs),
        "n_iter": int(estimator.n_iter_),
    }
    test = regression.load_features(config, project, "test")
    for split, (features, labels, hashes) in (("train", train), ("test", test)):
        scores = estimator.decision_function(features.numpy())
        result[split] = {"spearman": pairwise.spearman(scores, labels.numpy())}
        pairwise.save_csv(
            target / f"{split}-predictions.csv",
            ["row", "text_sha256", "Storypoint", "score"],
            zip(range(len(labels)), hashes, labels.tolist(), scores.tolist()),
        )
    regression.write_json(target / "metrics.json", result)
