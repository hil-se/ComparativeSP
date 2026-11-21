import csv
import hashlib
import time

import numpy as np
import regression as baseline


def stable_seed(*parts):
    return int.from_bytes(
        hashlib.sha256("/".join(map(str, parts)).encode()).digest()[:8], "little"
    )


def sample_pairs(labels, seed, k=1):
    """k unequal-label pairs anchored at each item; unordered duplicates excluded."""
    labels = np.asarray(labels)
    n = len(labels)
    rng = np.random.default_rng(seed)
    # A bounded retry handles a greedy dead end instead of an unbounded loop.
    for _ in range(64):
        seen, rows = set(), []
        for a in rng.permutation(n):
            candidates = rng.permutation(np.flatnonzero(labels != labels[a]))
            chosen = 0
            for b in candidates:
                key = tuple(sorted((int(a), int(b))))
                if key not in seen:
                    seen.add(key)
                    rows.append((int(a), int(b), 1 if labels[a] > labels[b] else -1))
                    chosen += 1
                    if chosen == k:
                        break
            if chosen != k:
                break
        if len(rows) == n * k:
            return np.asarray(rows, dtype=np.int64)
    raise ValueError(f"Could not allocate k={k} pairs without duplicates")


def pair_loss(scores_a, scores_b, labels, loss_name):
    from torch.nn import functional as F

    margin = labels * (scores_a - scores_b)
    if loss_name == "hinge":
        return (1.0 - margin).clamp_min(0).mean()
    if loss_name == "bradley_terry":
        return F.softplus(-margin).mean()
    raise ValueError(loss_name)


def save_csv(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def persist_pairs(target, split, pairs, labels, hashes):
    save_csv(
        target / f"{split}-pairs.csv",
        [
            "pair",
            "a_row",
            "b_row",
            "a_text_sha256",
            "b_text_sha256",
            "a_storypoint",
            "b_storypoint",
            "label",
        ],
        (
            (i, a, b, hashes[a], hashes[b], float(labels[a]), float(labels[b]), label)
            for i, (a, b, label) in enumerate(pairs)
        ),
    )


def evaluate_loss(head, x, pairs, loss_name):
    import torch

    with torch.no_grad():
        scores = head(x).flatten()
        return float(
            pair_loss(
                scores[pairs[:, 0]], scores[pairs[:, 1]], pairs[:, 2].float(), loss_name
            )
        )


def spearman(prediction, labels):
    from scipy.stats import spearmanr

    value = float(spearmanr(prediction, labels).statistic)
    return value if np.isfinite(value) else None


def fit_loss(
    config,
    project,
    seed,
    loss_name,
    common,
    train_x,
    val_x,
    train_pairs,
    val_pairs,
    initial_state,
):
    import torch

    target = common / loss_name
    target.mkdir(parents=True, exist_ok=True)
    completed = target / "metrics.json"
    head = torch.nn.Linear(train_x.shape[1], 1)
    head.load_state_dict(initial_state)
    optimizer = torch.optim.Adam(
        head.parameters(), lr=config["learning_rate"], eps=config["adam_epsilon"]
    )
    generator = torch.Generator().manual_seed(seed)
    best, lr_best, bad_epochs = float("inf"), float("inf"), 0
    best_state, history = None, []
    started = time.monotonic()
    for epoch in range(1, config["epochs"] + 1):
        permutation = torch.randperm(len(train_pairs), generator=generator)
        total = 0.0
        for start in range(0, len(permutation), config["batch_size"]):
            batch = train_pairs[permutation[start : start + config["batch_size"]]]
            loss = pair_loss(
                head(train_x[batch[:, 0]]).flatten(),
                head(train_x[batch[:, 1]]).flatten(),
                batch[:, 2].float(),
                loss_name,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        validation = evaluate_loss(head, val_x, val_pairs, loss_name)
        if validation < best:
            best, best_epoch = validation, epoch
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        history.append(
            [
                epoch,
                total / len(train_pairs),
                validation,
                optimizer.param_groups[0]["lr"],
            ]
        )
        if validation < lr_best - config["lr_min_delta"]:
            lr_best, bad_epochs = validation, 0
        else:
            bad_epochs += 1
            if bad_epochs >= config["lr_patience"]:
                optimizer.param_groups[0]["lr"] = max(
                    config["min_learning_rate"],
                    optimizer.param_groups[0]["lr"] * config["lr_factor"],
                )
                bad_epochs = 0
    head.load_state_dict(best_state)
    torch.save(best_state, target / "head.pt")
    result = {
        "project": project,
        "seed": seed,
        "loss": loss_name,
        "k": config["k"],
        "epochs": config["epochs"],
        "selected_epoch": best_epoch,
        "selected_validation_pair_loss": best,
        "train_pair_count": len(train_pairs),
        "val_pair_count": len(val_pairs),
        "seconds": time.monotonic() - started,
        "selected_training_pair_loss": evaluate_loss(
            head, train_x, train_pairs, loss_name
        ),
    }
    for split in baseline.SPLITS:
        x, y, hashes = baseline.load_features(config["encoder"], project, split)
        with torch.no_grad():
            predictions = head(x).flatten().numpy()
        result[split] = {"spearman": spearman(predictions, y.numpy())}
        save_csv(
            target / f"{split}-predictions.csv",
            ["row", "text_sha256", "Storypoint", "score"],
            zip(range(len(y)), hashes, y.tolist(), predictions.tolist()),
        )
    save_csv(
        target / "training.csv",
        ["epoch", "training_pair_loss", "validation_pair_loss", "learning_rate"],
        history,
    )
    baseline.write_json(completed, result)
    print(
        f"{project}, seed {seed}, k={config['k']}, {loss_name}: {result['test']}",
        flush=True,
    )
    return result
