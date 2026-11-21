"""Rebuild the JSS tables and Figure 6 from the archived results."""

import argparse
import csv
import json
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from statistics import mean

from analysis.figure import draw_figure
from analysis.predictions import project_means
from analysis.signed_rank import holm, signed_rank

ROOT = Path(__file__).resolve().parent
KS = (1, 2, 3, 4, 5, 10)
ENCODERS = ("SBERT", "Qwen3", "ModernBERT", "BGE", "E5")
HISTORICAL = ("FT-SVM", "GPT2SP", "Llama3SP", "EnsembleSP", "Original SBERT")
METHODS = ("Regression", "LinearSVM", "Hinge", "Bradley-Terry")


def read_json(name):
    return json.loads((ROOT / name).read_text())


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


def model_results():
    projects, scores = project_means(ROOT)
    with (ROOT / "data/historical/regression.csv").open(newline="") as stream:
        historical = {
            r[0]: list(map(Decimal, r[1:])) for r in list(csv.reader(stream))[2:]
        }

    metrics = {}
    for column, metric in enumerate(("spearman", "mae")):
        table = {}
        for project in projects:
            table[project] = {
                model: historical[project][2 * i + column]
                for i, model in enumerate(HISTORICAL)
            }
            table[project].update(
                {
                    model: Decimal(str(scores[project, model, "Regression", 0, metric]))
                    for model in ENCODERS
                }
            )
        table["Average"] = {
            model: historical["Average"][2 * i + column]
            for i, model in enumerate(HISTORICAL)
        }
        for model in ("EnsembleSP", *ENCODERS):
            table["Average"][model] = mean(table[p][model] for p in projects)
        metrics[metric] = table

    project_scores, curves = {}, {}
    for k in KS:
        project_scores[k] = {
            p: {
                method: scores[
                    p, "Qwen3", method, 0 if method == "Regression" else k, "spearman"
                ]
                for method in METHODS
            }
            for p in projects
        }
        curves[k] = {
            m: mean(project_scores[k][p][m] for p in projects) for m in METHODS
        }
    return projects, metrics, project_scores, curves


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
    projects, metrics, project_scores, curves = model_results()
    for metric, scores in metrics.items():
        cols = HISTORICAL + ENCODERS
        rows = [
            [p, *[f"{scores[p][n]:.4f}" for n in cols]] for p in projects + ["Average"]
        ]
        write_csv(out, "table1_" + metric, ["Project", *cols], rows)
    rows = group_mean_rows(project_scores[1], METHODS, projects)
    rows = [[p, *[f"{v:.4f}" for v in cells]] for p, *cells in rows]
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
    print(f"Wrote Tables 1–7 and Figure 6 to {out}")


if __name__ == "__main__":
    main()
