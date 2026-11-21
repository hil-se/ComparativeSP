"""Fetch frozen encoders, build embeddings, and train the paper's scalar heads."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pairwise
import regression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ("SBERT", "Qwen3", "ModernBERT", "BGE", "E5")
KS = (1, 2, 3, 4, 5, 10)


def read(path):
    return json.loads(path.read_text())


def config(name, work):
    return dict(
        **read(HERE / "configs" / f"{name}.json"),
        run_id=name,
        split_metadata=read(ROOT / "data/splits.json"),
        data_dir=ROOT / "data/splits",
        results_dir=work / "regression" / name,
        cache_dir=work / "embeddings" / name,
    )


def make_pairs(labels, project, split, seed, k):
    # The original one-pair experiment preceded the sweep and used no k suffix.
    key = ("pairs-v1", project, seed, split)
    sampling_seed = (
        pairwise.stable_seed(*key) if k == 1 else pairwise.stable_seed(*key, k)
    )
    return pairwise.sample_pairs(labels, sampling_seed, k)


def fit_comparative(c, work, project, seed, k, settings, method):
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    run_dir = Path(f"k-{k}") / project / f"seed-{seed:02}"
    pair_dir = work / "pairs" / run_dir
    pair_dir.mkdir(parents=True, exist_ok=True)

    def split_pairs(split):
        features = regression.load_features(c, project, split)
        _, labels, hashes = features
        y = labels.numpy()
        pairs = make_pairs(y, project, split, seed, k)
        pairwise.persist_pairs(pair_dir, split, pairs, y, hashes)
        return features, pairs

    train, train_pairs = split_pairs("train")
    if method in ("all", "svm"):
        import svm

        svm.fit_one(c, settings["svm"], project, seed, k, train, train_pairs, work)
    if method in ("all", "neural"):
        val, val_pairs = split_pairs("val")
        with np.load(HERE / "initial" / f"seed-{seed:02}.npz") as saved:
            initial = {key: torch.from_numpy(saved[key]) for key in ("weight", "bias")}
        for loss in ("hinge", "bradley_terry"):
            pairwise.fit_loss(
                dict(**settings["neural"], k=k, encoder=c),
                project,
                seed,
                loss,
                work / "neural" / run_dir,
                train[0],
                val[0],
                torch.from_numpy(train_pairs),
                torch.from_numpy(val_pairs),
                initial,
            )


def check_pairs(c, projects, seeds, budgets):
    count = 0
    with TemporaryDirectory() as scratch:
        target = Path(scratch)
        for k in budgets:
            archive = read(ROOT / f"results/comparative/k-{k}.json")
            designs = {
                (r["project"], r["seed"]): r for r in archive if r["loss"] == "hinge"
            }
            for project in projects:
                for split in ("train", "val"):
                    path = c["data_dir"] / f"{project}_{split}.csv"
                    _, labels, hashes = regression.read_split(path)
                    for i, digest in c["split_metadata"][path.name][
                        "withheld_row_hashes"
                    ].items():
                        hashes[int(i)] = digest
                    for seed in seeds:
                        pairs = make_pairs(labels, project, split, seed, k)
                        pairwise.persist_pairs(target, split, pairs, labels, hashes)
                        expected = designs[project, seed][f"{split}_pairs_sha256"]
                        if regression.sha256(target / f"{split}-pairs.csv") != expected:
                            raise ValueError(
                                f"Pair mismatch: {project}, {split}, seed {seed}, k={k}"
                            )
                        count += 1
    print(f"Matched {count} archived pair files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("fetch", "embed", "regression", "comparative", "check-pairs")
    )
    parser.add_argument("--model", choices=MODELS, default="Qwen3")
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    parser.add_argument(
        "--data-dir", type=Path, help="Directory of original split CSVs for encoding"
    )
    parser.add_argument("--project")
    parser.add_argument("--seed", type=int, choices=range(10))
    parser.add_argument("--k", type=int, choices=KS)
    parser.add_argument("--method", choices=("all", "svm", "neural"), default="all")
    args = parser.parse_args()
    c = config(args.model, args.work)
    if args.data_dir:
        c["data_dir"] = args.data_dir
    projects = (
        [args.project]
        if args.project
        else sorted({p.rsplit("_", 1)[0] for p in c["split_metadata"]})
    )
    seeds = [args.seed] if args.seed is not None else range(10)
    budgets = [args.k] if args.k is not None else KS
    if args.stage in ("comparative", "check-pairs") and args.model != "Qwen3":
        parser.error("The comparative experiment uses Qwen3.")
    if args.stage == "fetch":
        from huggingface_hub import snapshot_download

        snapshot_download(c["model_name"], revision=c["model_revision"])
    elif args.stage == "embed":
        from embeddings import embed

        embed(c, projects)
    elif args.stage == "check-pairs":
        check_pairs(c, projects, seeds, budgets)
    elif args.stage == "regression":
        for project in projects:
            for seed in seeds:
                regression.fit_one(c, project, seed)
    else:
        settings = read(HERE / "configs/comparative.json")
        for k in budgets:
            for project in projects:
                for seed in seeds:
                    fit_comparative(
                        c, args.work, project, seed, k, settings, args.method
                    )


if __name__ == "__main__":
    main()
