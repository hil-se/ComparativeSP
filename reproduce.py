"""Rebuild the JSS tables and Figure 6 from the archived results."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from decimal import Decimal
from itertools import combinations, product
from pathlib import Path
from statistics import mean

from analysis.figure import draw_figure
from analysis.predictions import verify as verify_predictions
from analysis.signed_rank import holm, signed_rank

ROOT = Path(__file__).resolve().parent
KS = (1, 2, 3, 4, 5, 10)
ENCODERS = ("SBERT", "Qwen3", "ModernBERT", "BGE", "E5")
HISTORICAL = ("FT-SVM", "GPT2SP", "Llama3SP", "EnsembleSP", "Original SBERT")
METHODS = ("Regression", "LinearSVM", "Hinge", "Bradley-Terry")


def read_json(name):
    return json.loads((ROOT / name).read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def group_mean_rows(scores, keys, projects):
    result = [
        [project, *[scores[project][key] for key in keys]] for project in projects
    ]
    result.append(["Average", *[mean(scores[p][k] for p in projects) for k in keys]])
    return result


def write_csv(out, name, columns, rows):
    with (out / (name + ".csv")).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def check_inputs():
    manifest = read_json("data/splits.json")
    projects = sorted({n.rsplit("_", 1)[0] for n in manifest})
    check(len(projects) == 16, "Expected sixteen projects")
    expected = {f"{p}_{s}.csv" for p, s in product(projects, ("train", "val", "test"))}
    check(set(manifest) == expected, "Missing project split")
    for name, metadata in manifest.items():
        path = ROOT / "data/splits" / name
        check(hashlib.sha256(path.read_bytes()).hexdigest() == metadata["sha256"], name)
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            check({"Issue", "Storypoint"} <= set(reader.fieldnames), name)
            check(sum(1 for _ in reader) == metadata["rows"], name)
    for name, entry in read_json("reference/result_sources.json").items():
        check(
            hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == entry["sha256"],
            name,
        )
    return projects


def model_results(projects):
    targets = set(product(projects, range(10)))
    point = {}
    expected = {}
    for name in ENCODERS:
        records = read_json(f"results/regression/{name}.json")
        check(
            len(records) == 160
            and {(r["project"], r["seed"]) for r in records} == targets,
            name,
        )
        for r in records:
            expected[r["project"], name, "Regression", 0, r["seed"]] = r["test"]
        point[name] = {
            m: {
                p: mean(r["test"][m] for r in records if r["project"] == p)
                for p in projects
            }
            for m in ("spearman", "mae")
        }
    path = ROOT / "data/historical/regression.csv"
    with path.open(newline="") as f:
        historic = {r[0]: list(map(Decimal, r[1:])) for r in list(csv.reader(f))[2:]}
    check(
        set(historic) == set(projects) | {"Average"},
        "Archived regressors cover different projects",
    )
    metrics = {}
    for idx, metric in enumerate(("spearman", "mae")):
        scores = {}
        for p in projects + ["Average"]:
            scores[p] = {
                name: historic[p][2 * i + idx] for i, name in enumerate(HISTORICAL)
            }
            for name in ENCODERS:
                v = point[name][metric]
                scores[p][name] = Decimal(
                    str(mean(v.values()) if p == "Average" else v[p])
                )
        scores["Average"]["EnsembleSP"] = mean(
            scores[p]["EnsembleSP"] for p in projects
        )
        metrics[metric] = scores

    with (ROOT / "results/comparative/linearsvm.csv").open(newline="") as f:
        svm = list(csv.DictReader(f))
    check(
        len(svm) == 960 and all(r["Converged"] == "True" for r in svm),
        "Incomplete SVM results",
    )
    svm_by_key = {
        (int(r["k"]), r["Project"], int(r["Seed"])): float(r["Spearman-Test"])
        for r in svm
    }
    check(
        set(svm_by_key) == set(product(KS, projects, range(10))), "SVM design coverage"
    )
    for (k, p, seed), score in svm_by_key.items():
        expected[p, "Qwen3", "LinearSVM", k, seed] = {"spearman": score}
    svm_hash = read_json("results/comparative/linearsvm_pair_hashes.json")
    curves, project_scores = {}, {}
    for k in KS:
        records = read_json(f"results/comparative/k-{k}.json")
        neural = {(r["project"], r["seed"], r["loss"]): r for r in records}
        check(
            len(records) == 320
            and set(neural)
            == set(product(projects, range(10), ("hinge", "bradley_terry"))),
            f"Neural design at k={k}",
        )
        for (p, seed, loss), r in neural.items():
            label = {"hinge": "Hinge", "bradley_terry": "Bradley-Terry"}[loss]
            expected[p, "Qwen3", label, k, seed] = r["test"]
        scores = defaultdict(dict)
        for p in projects:
            scores[p]["Regression"] = point["Qwen3"]["spearman"][p]
            scores[p]["LinearSVM"] = mean(svm_by_key[k, p, seed] for seed in range(10))
            for seed in range(10):
                a, b = neural[p, seed, "hinge"], neural[p, seed, "bradley_terry"]
                for field in (
                    "train_pairs_sha256",
                    "val_pairs_sha256",
                    "initial_state_sha256",
                    "batch_order_sha256",
                    "train_pair_count",
                    "val_pair_count",
                ):
                    check(
                        a[field] == b[field],
                        f"Neural design mismatch: {k}, {p}, {seed}, {field}",
                    )
                check(
                    a["k"] == b["k"] == k
                    and a["train_pairs_sha256"] == svm_hash[f"{k}/{p}/{seed}"],
                    "SVM and neural pair sets differ",
                )
            for label, loss in (("Hinge", "hinge"), ("Bradley-Terry", "bradley_terry")):
                scores[p][label] = mean(
                    neural[p, seed, loss]["test"]["spearman"] for seed in range(10)
                )
        project_scores[k] = scores
        curves[k] = {m: mean(scores[p][m] for p in projects) for m in METHODS}
    prediction_count = verify_predictions(ROOT, expected)
    print(
        f"Recomputed held-out metrics from {prediction_count:,} row-aligned predictions."
    )
    return metrics, project_scores, curves


def comparisons(scores, pairs, projects):
    return [
        dict(
            A=a,
            B=b,
            **signed_rank(
                *[[Decimal(str(scores[p][m])) for p in projects] for m in (a, b)]
            ),
        )
        for a, b in pairs
    ]


def human_results():
    professionals = read_json("data/human/professionals.json")

    def profile(row):
        return [
            row[s][k]
            for s in ("direct", "comp")
            for k in ("confidence", "time", "kappa")
        ]

    rows = [[f"P{i}", *profile(row)] for i, row in enumerate(professionals, 1)]
    rows.append(["Average", *[round(mean(v), 2) for v in zip(*(r[1:] for r in rows))]])
    teams = read_json("data/human/student_teams.json")
    students = []
    for team, subset in [(t, [g]) for t, g in teams.items()] + [
        ("Mean", list(teams.values()))
    ]:
        for stage in ("I", "G"):
            values = []
            for task in ("direct", "comp"):
                group = [r[task] for r in subset]
                fields = (
                    ("individual_time", None, "between_rater_kappa")
                    if stage == "I"
                    else (
                        "group_time",
                        "group_confidence",
                        "individual_consensus_kappa",
                    )
                )
                for field in fields:
                    if field is None:
                        values.append("NA")
                    elif any(r[field] is None for r in group):
                        values.append("NR")
                    else:
                        values.append(f"{mean(r[field] for r in group):.2f}")
            students.append([team, stage, *values])
    return rows, students


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    projects = check_inputs()
    metrics, project_scores, curves = model_results(projects)
    reference = read_json("reference/manuscript.json")
    gold = reference["tables"]
    visible = []
    for metric, scores in metrics.items():
        cols = HISTORICAL + ENCODERS
        rows = [
            [p, *[f"{scores[p][n]:.4f}" for n in cols]] for p in projects + ["Average"]
        ]
        write_csv(out, "table1_" + metric, ["Project", *cols], rows)
        visible.extend(r[1:] for r in rows)
    check(visible == gold["1"], "Table 1 differs from the manuscript")
    rows = group_mean_rows(project_scores[1], METHODS, projects)
    rows = [[p, *[f"{v:.4f}" for v in cells]] for p, *cells in rows]
    check([r[1:] for r in rows] == gold["2"], "Table 2 differs from the manuscript")
    write_csv(out, "table2", ["Project", *METHODS], rows)

    results = {}
    for metric, data in metrics.items():
        methods = HISTORICAL[:-1] + ENCODERS
        for label, subset in (("all", methods), ("without_fasttext", methods[1:])):
            tests = comparisons(data, combinations(subset, 2), projects)
            holm(tests)
            results[f"rq1_{metric}_{label}"] = tests
    contrasts = [(m, "Regression") for m in ("Hinge", "Bradley-Terry", "LinearSVM")]
    contrasts += [
        ("Hinge", "LinearSVM"),
        ("Bradley-Terry", "LinearSVM"),
        ("Bradley-Terry", "Hinge"),
    ]
    tests = comparisons(project_scores[1], contrasts, projects)
    holm(tests[:3])
    holm(tests[3:])
    results["rq2_joint_p"] = max(t["raw"] if t["rbc"] > 0 else 1 for t in tests[:3])
    results["rq2"] = tests
    sensitivity = [t.copy() for t in tests]
    holm(sensitivity)
    results["rq2_six_way_holm"] = sensitivity
    rows = [
        [t["A"], t["B"], *[f"{t[k]:.4f}" for k in ("delta", "raw", "holm", "rbc")]]
        for t in tests
    ]
    check([r[2:] for r in rows] == gold["3"], "Table 3 differs from the manuscript")
    write_csv(
        out,
        "table3",
        ["A", "B", "Delta Spearman", "raw p", "Holm p", "rank-biserial r"],
        rows,
    )
    (out / "paired_tests.json").write_text(json.dumps(results, indent=2) + "\n")

    for i in (4, 5):
        with (ROOT / f"data/human/table{i}_study_design.csv").open(newline="") as f:
            headers, *rows = csv.reader(f)
        write_csv(out, f"table{i}", headers, rows)
    professionals, students = human_results()
    check(
        [[Decimal(str(v)) for v in r[1:]] for r in professionals]
        == [list(map(Decimal, r)) for r in gold["6"]],
        "Table 6 differs from the manuscript",
    )
    check([r[2:] for r in students] == gold["7"], "Table 7 differs from the manuscript")
    write_csv(
        out,
        "table6",
        [
            "Participant",
            *[
                s + " " + k
                for s in ("direct", "comparative")
                for k in ("confidence", "time_s", "kappa")
            ],
        ],
        professionals,
    )
    write_csv(
        out,
        "table7",
        [
            "Team",
            "Stage",
            *[
                s + " " + k
                for s in ("direct", "comparative")
                for k in ("time_s", "confidence", "kappa")
            ],
        ],
        students,
    )
    write_csv(
        out,
        "figure6",
        ["k", *METHODS],
        [[k, *[curves[k][m] for m in METHODS]] for k in KS],
    )
    draw_figure(curves, out / "figure6.pdf")
    import re

    from pypdf import PdfReader

    content = PdfReader(out / "figure6.pdf").pages[0].get_contents().get_data().decode()
    paths = [
        re.findall(r"([\d.]+) ([\d.]+) [ml]", l)
        for l in content.splitlines()
        if l.startswith("n ") and l.count(" l") == 5
    ]
    check(
        len(paths) == 4 and all(len(path) == 6 for path in paths),
        "Figure 6 missing a series or point",
    )
    for path, expected in zip(paths, reference["figure6_paths_pt"]):
        for (x, y), (xx, yy) in zip(path, expected):
            check(
                abs(float(x) - xx) < 0.0001 and abs(float(y) - yy) < 0.0001,
                "Figure 6 differs from the manuscript",
            )
    print(
        f"Verified 48 splits, 3,680 fits, 432 modeling cells, 120 human-study cells and 24 plotted points. Tables 1–7 and Figure 6: {out}"
    )


if __name__ == "__main__":
    main()
