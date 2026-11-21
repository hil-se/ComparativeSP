"""Replay model treatments with the archived encoder and scorer implementations."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import dedicated
import pairs_k1
import pairwise
import qwen
import regression
import sbert
import svm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ("SBERT", "Qwen3", "ModernBERT", "BGE", "E5")
KS = (1, 2, 3, 4, 5, 10)


def read(path):
    return json.loads(path.read_text())


def config(name, work):
    recipe = HERE / "configs" / (name + ".json")
    splits = read(ROOT / "data/splits.json")
    projects = sorted({n.rsplit("_", 1)[0] for n in splits})
    c = read(recipe)
    sources = {p.name: regression.sha256(p) for p in sorted(HERE.glob("*.py"))}
    c.update(
        split_metadata=splits,
        projects=projects,
        seeds=list(range(10)),
        run_id=name,
        script_sha256=hashlib.sha256(
            json.dumps(sources, sort_keys=True).encode()
        ).hexdigest(),
        config_sha256=regression.sha256(recipe),
        split_manifest=str(ROOT / "data/splits.json"),
        data_dir=str(ROOT / "data/splits"),
        results_dir=str(work / "regression" / name),
        cache_dir=str(work / "embeddings" / name),
    )
    return c


def make_pairs(labels, project, split, seed, k):
    seed_args = ("pairs-v1", project, seed, split)
    if k == 1:
        return pairs_k1.sample_pairs(labels, pairwise.stable_seed(*seed_args))[0]
    return pairwise.sample_pairs(labels, pairwise.stable_seed(*seed_args, k), k)[0]


def designs_for(k):
    records = read(ROOT / f"results/comparative/k-{k}.json")
    return {(r["project"], r["seed"]): r for r in records if r["loss"] == "hinge"}


def generate_split(c, designs, path, project, split, seed, k, data):
    source, _, labels, hashes = data
    # Pair identities refer to the original issue text, including withheld rows.
    # The pinned split checksum, row order and labels are checked before replay.
    for row, digest in c["split_metadata"][source.name]["withheld_row_hashes"].items():
        hashes[int(row)] = digest
    pairs = make_pairs(labels, project, split, seed, k)
    digest = pairwise.persist_pairs(path, split, pairs, labels, hashes)
    if digest != designs[project, seed][split + "_pairs_sha256"]:
        raise ValueError(
            f"Pair design differs for {project}, {split}, seed {seed}, k={k}"
        )
    return pairs


def fit_comparative(c, work, project, seed, k, designs, method):
    settings_file = HERE / "configs/comparative.json"
    settings = read(settings_file)
    reference = designs[project, seed]
    pair_root = work / "pairs" / f"k-{k}"
    design_dir = pair_root / project / f"seed-{seed:02}"
    design_dir.mkdir(parents=True, exist_ok=True)
    train = generate_split(
        c,
        designs,
        design_dir,
        project,
        "train",
        seed,
        k,
        regression.read_split(c, project, "train"),
    )
    base = dict(
        run_id=f"Qwen3-k{k}",
        config_sha256=hashlib.sha256(
            (c["config_sha256"] + regression.sha256(settings_file)).encode()
        ).hexdigest(),
        script_sha256=c["script_sha256"],
        k=k,
        encoder=c,
    )
    if method in ("all", "svm"):
        options = dict(
            **base,
            svm_settings=settings["svm"],
            pair_source_dir=str(pair_root),
            results_dir=str(work / "svm" / f"k-{k}"),
            neural_pair_sha256={f"{project}/{seed}": reference["train_pairs_sha256"]},
        )
        record = svm.fit_one(options, project, seed)
        if not record["converged"]:
            raise RuntimeError("LinearSVM did not converge")
    if method == "svm":
        return
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    tx, _, _ = regression.load_features(c, project, "train")
    vx, _, _ = regression.load_features(c, project, "val")
    val = generate_split(
        c,
        designs,
        design_dir,
        project,
        "val",
        seed,
        k,
        regression.read_split(c, project, "val"),
    )
    import numpy as np

    with np.load(
        HERE / "initial" / f"seed-{seed:02}.npz", allow_pickle=False
    ) as arrays:
        initial = {
            key: torch.from_numpy(arrays[key].copy()) for key in ("weight", "bias")
        }
    if pairwise.state_hash(initial) != reference["initial_state_sha256"]:
        raise ValueError(
            "Initial head differs from the publication run. Check the fitting runtime."
        )
    common = work / "neural" / f"k-{k}" / project / f"seed-{seed:02}"
    options = dict(**base, **settings["neural"])
    info = {
        key: reference[key]
        for key in (
            "train_pairs_sha256",
            "val_pairs_sha256",
            "initial_state_sha256",
            "train_pair_count",
            "val_pair_count",
        )
    }
    for loss in ("hinge", "bradley_terry"):
        row = pairwise.fit_loss(
            options,
            project,
            seed,
            loss,
            common,
            tx,
            vx,
            torch.from_numpy(train),
            torch.from_numpy(val),
            initial,
            info,
        )
        if row["batch_order_sha256"] != reference["batch_order_sha256"]:
            raise ValueError("Minibatch ordering differs from the publication run")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("fetch", "embed", "regression", "comparative", "check-pairs")
    )
    parser.add_argument("--model", choices=MODELS, default="Qwen3")
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Directory containing the original pinned project splits",
    )
    parser.add_argument("--project")
    parser.add_argument("--seed", type=int, choices=range(10))
    parser.add_argument("--k", type=int, choices=KS)
    parser.add_argument("--method", choices=("all", "svm", "neural"), default="all")
    args = parser.parse_args()
    c = config(args.model, args.work)
    if args.data_dir:
        c["data_dir"] = str(args.data_dir.resolve())
    if args.project and args.project not in c["projects"]:
        parser.error("Project must match a name in data/splits.json")
    if args.stage in ("comparative", "check-pairs") and args.model != "Qwen3":
        parser.error("The JSS comparative experiment uses Qwen3")
    if args.stage == "fetch":
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=c["model_name"], revision=c["model_revision"])
        return
    projects = [args.project] if args.project else c["projects"]
    seeds = [args.seed] if args.seed is not None else c["seeds"]
    budgets = [args.k] if args.k is not None else KS
    manifest = read(ROOT / "data/splits.json")
    for project in projects:
        for split in regression.SPLITS:
            file = Path(c["data_dir"]) / f"{project}_{split}.csv"
            entry = manifest[file.name]
            required = (
                "sha256"
                if args.stage == "check-pairs" and not args.data_dir
                else "original_sha256"
            )
            if args.stage == "fetch":
                continue
            if (
                required == "original_sha256"
                and not args.data_dir
                and entry["withheld_row_hashes"]
            ):
                raise ValueError(
                    f"{file.name} contains withheld issue text. Supply --data-dir with the original splits for model training."
                )
            if regression.sha256(file) != entry[required]:
                raise ValueError(f"Changed input {file.name}")
    if args.stage == "embed":
        c["projects"] = projects
        backend = {"Qwen3": qwen, "SBERT": sbert}.get(args.model, dedicated)
        backend.embed(c)
    elif args.stage == "regression":
        for project in projects:
            for seed in seeds:
                regression.fit_one(c, project, seed)
    elif args.stage == "check-pairs":
        count = 0
        with TemporaryDirectory() as tmp:
            for k in budgets:
                designs = designs_for(k)
                for project in projects:
                    for split in ("train", "val"):
                        data = regression.read_split(c, project, split)
                        for seed in seeds:
                            with TemporaryDirectory(dir=tmp) as scratch:
                                generate_split(
                                    c,
                                    designs,
                                    Path(scratch),
                                    project,
                                    split,
                                    seed,
                                    k,
                                    data,
                                )
                            count += 1
        print(
            f"Recreated {count} training/validation pair files with exact archived SHA-256 hashes."
        )
    else:
        for k in budgets:
            designs = designs_for(k)
            for project in projects:
                for seed in seeds:
                    fit_comparative(
                        c, args.work, project, seed, k, designs, args.method
                    )


if __name__ == "__main__":
    main()
