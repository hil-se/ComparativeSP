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


def read_split(config, project, split):
    path = Path(config["data_dir"]) / f"{project}_{split}.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    texts = [row["Issue"] for row in rows]
    labels = np.asarray([float(row["Storypoint"]) for row in rows], dtype=np.float32)
    if (
        not rows
        or any(not text.strip() for text in texts)
        or not np.isfinite(labels).all()
    ):
        raise ValueError(f"Empty text, empty split, or nonfinite target in {path}")
    hashes = [hashlib.sha256(text.encode()).hexdigest() for text in texts]
    return path, texts, labels, hashes


def feature_identity(config, path):
    identity = dict(
        model_name=config["model_name"],
        model_revision=config["model_revision"],
        max_length=config["max_length"],
        pooling=config["pooling"],
        source_sha256=sha256(path),
        script_sha256=config["script_sha256"],
    )
    if "input_prefix" in config:
        identity["input_prefix_sha256"] = hashlib.sha256(
            config["input_prefix"].encode()
        ).hexdigest()
    return identity


def feature_path(config, project, split):
    return Path(config["cache_dir"]) / f"{project}_{split}.npz"


def load_features(config, project, split):
    import torch

    path, _, labels, hashes = read_split(config, project, split)
    with np.load(feature_path(config, project, split), allow_pickle=False) as cached:
        if json.loads(str(cached["identity"])) != feature_identity(config, path):
            raise ValueError("Feature identity does not match this run")
        if cached["text_sha256"].tolist() != hashes or not np.array_equal(
            cached["labels"], labels
        ):
            raise ValueError("Cached embeddings are not aligned with CSV rows")
        x = torch.from_numpy(cached["embeddings"].copy())
    return x, torch.from_numpy(labels), hashes


def metrics(prediction, labels):
    from scipy.stats import pearsonr, spearmanr

    def finite(value):
        return float(value) if np.isfinite(value) else None

    return dict(
        spearman=finite(spearmanr(prediction, labels).statistic),
        mae=float(np.abs(prediction - labels).mean()),
        pearson=finite(pearsonr(prediction, labels).statistic),
    )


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
    result = dict(
        project=project,
        seed=seed,
        config_sha256=config["config_sha256"],
        script_sha256=config["script_sha256"],
        epoch=best_epoch,
        selected_training_mae=best_loss,
        selected_validation_mae=best_val,
        seconds=time.monotonic() - started,
    )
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
