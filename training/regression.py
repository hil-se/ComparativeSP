import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read_split(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    texts = [row["Issue"] for row in rows]
    labels = np.asarray([float(row["Storypoint"]) for row in rows], dtype=np.float32)
    hashes = [hashlib.sha256(text.encode()).hexdigest() for text in texts]
    return texts, labels, hashes


def feature_identity(config, source_hash):
    identity = {
        "model_name": config["model_name"],
        "model_revision": config["model_revision"],
        "max_length": config["max_length"],
        "pooling": config["pooling"],
        "source_sha256": source_hash,
    }
    if "input_prefix" in config:
        identity["input_prefix_sha256"] = hashlib.sha256(
            config["input_prefix"].encode()
        ).hexdigest()
    return identity


def feature_path(config, project, split):
    return Path(config["cache_dir"]) / f"{project}_{split}.npz"


def check_feature_recipe(path, expected):
    with np.load(path) as cached:
        identity = json.loads(str(cached["identity"]))
    if any(identity.get(key) != value for key, value in expected.items()):
        raise ValueError(
            f"{path} uses a different split or encoder recipe. Select a separate --work directory."
        )


def load_features(config, project, split):
    import torch

    path = feature_path(config, project, split)
    digest = config["split_metadata"][f"{project}_{split}.csv"]["original_sha256"]
    check_feature_recipe(path, feature_identity(config, digest))
    with np.load(path) as cached:
        return (
            torch.from_numpy(cached["embeddings"]),
            torch.from_numpy(cached["labels"]),
            cached["text_sha256"].tolist(),
        )


def metrics(prediction, labels):
    from scipy.stats import pearsonr, spearmanr

    def finite(value):
        return float(value) if np.isfinite(value) else None

    return {
        "spearman": finite(spearmanr(prediction, labels).statistic),
        "mae": float(np.abs(prediction - labels).mean()),
        "pearson": finite(pearsonr(prediction, labels).statistic),
    }


def fit_one(config, project, seed):
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    target = Path(config["results_dir"]) / project / f"seed-{seed:02}"
    target.mkdir(parents=True, exist_ok=True)
    train_x, train_y, _ = load_features(config, project, "train")
    val_x, val_y, _ = load_features(config, project, "val")
    head = torch.nn.Linear(train_x.shape[1], 1)
    torch.nn.init.xavier_uniform_(head.weight)
    torch.nn.init.zeros_(head.bias)
    optimizer = torch.optim.Adam(
        head.parameters(), lr=config["learning_rate"], eps=config["adam_epsilon"]
    )
    best_loss, lr_best, bad_epochs = float("inf"), float("inf"), 0
    best_state, history = None, []
    started = time.monotonic()
    for epoch in range(1, config["epochs"] + 1):
        permutation = torch.randperm(len(train_y))
        total = 0.0
        for start in range(0, len(permutation), config["batch_size"]):
            indices = permutation[start : start + config["batch_size"]]
            loss = (head(train_x[indices]).flatten() - train_y[indices]).abs().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(indices)
        train_loss = total / len(train_y)
        with torch.no_grad():
            validation_mae = float((head(val_x).flatten() - val_y).abs().mean())
        if train_loss < best_loss:
            best_loss, best_epoch, best_val = train_loss, epoch, validation_mae
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        history.append(
            [epoch, train_loss, validation_mae, optimizer.param_groups[0]["lr"]]
        )
        if train_loss < lr_best - config["lr_min_delta"]:
            lr_best, bad_epochs = train_loss, 0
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
        "epoch": best_epoch,
        "selected_training_mae": best_loss,
        "selected_validation_mae": best_val,
        "seconds": time.monotonic() - started,
    }
    for split in SPLITS:
        x, y, hashes = load_features(config, project, split)
        with torch.no_grad():
            predictions = head(x).flatten().numpy()
        result[split] = metrics(predictions, y.numpy())
        with (target / f"{split}-predictions.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["row", "text_sha256", "Storypoint", "prediction"])
            writer.writerows(
                zip(range(len(y)), hashes, y.tolist(), predictions.tolist())
            )
    with (target / "training.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "training_mae", "validation_mae", "learning_rate"])
        writer.writerows(history)
    write_json(target / "metrics.json", result)
    return result
