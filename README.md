# ComparativeSP — JSS replication repository

This repository reproduces the November 17, 2026 JSS draft of *Efficient Story Point Estimation With Comparative Learning*. It contains the 16 within-project splits, archived baseline summaries, and the code and results for the five frozen encoders and three Qwen3 comparative treatments.

## Reproduce the paper

Use Python 3.11 or newer. From the repository root, run the following commands.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py
```

The last command runs offline on a CPU. It checks the split and result hashes, matches saved test predictions to their issue rows and labels, recomputes per-seed metrics, averages seeds within project, and then gives each project equal weight. It also runs the exact paired project tests and checks the plotted points in the generated PDF. Use `--out PATH` to select another output directory.

| Paper result | Generated file in `output/` | Evidence |
|---|---|---|
| Table 1, ranking and absolute error | `table1_spearman.csv`, `table1_mae.csv` | Five historical summaries and five frozen regressions, 800 new fits |
| Table 2, ranking at one pair per training item | `table2.csv` | Qwen3 regression, training-only LinearSVM, hinge, and Bradley–Terry |
| Table 3, paired comparisons | `table3.csv`, `paired_tests.json` | Six contrasts across 16 projects, plus the exploratory joint test and Holm sensitivity analyses |
| Tables 4 and 5, study design | `table4.csv`, `table5.csv` | The experience categories, team sizes and assignments printed in the manuscript |
| Tables 6 and 7, human judgments | `table6.csv`, `table7.csv` | Paper-level professional summaries and recalculated student-team measures |
| Figure 6, pair-budget sweep | `figure6.csv`, `figure6.pdf` | Four series at 1, 2, 3, 4, 5 and 10 pairs per training item |

The program checks all 432 modeling-table values, all 120 entries in Tables 6 and 7, and all 24 Figure 6 points against the verified manuscript. Tables 4 and 5 are transcriptions. `reference/manuscript.json` contains the extracted reference values and the manuscript PDF hash. The analysis calculates model results before comparing them with that file.

## Data and scope

- `data/splits/` contains all 23,313 modeling rows in their original train, validation and test order. Credential screening flagged 25 issue descriptions across 19 files. Those descriptions have a placeholder. Their labels, row positions and original text hashes are preserved. `data/splits.json` records both the packaged and original file hashes. Exact re-encoding of an affected project requires the original splits available to an authorized researcher. The saved-result replay and the pair-file check are fully local with the packaged data.
- `results/regression/` contains ten seed records per project and encoder. `results/comparative/` contains 1,920 hinge/Bradley–Terry records and 960 training-only SVM records. The two neural objectives share training and validation pairs, initial weights and minibatch order. The SVM uses the same training pairs. Its fitting routine reads training features and fixed settings, then scores the test set. Validation pairs select the neural checkpoints.
- `results/test_predictions.csv.gz` stores one CSV record per fitted treatment, project, seed and budget. Its final field contains space-separated scores in the archived test-row order. The row digest encodes both issue-text hashes and story points. `reproduce.py` recomputes Spearman for all 3,680 fits and MAE for the 800 regressions. Historical baselines have project summaries only. `reference/result_sources.json` traces the seed summaries to their study run directories.
- `data/historical/regression.csv` preserves the upstream summary. The analysis corrects EnsembleSP's displayed means by averaging its 16 project rows. The historical FastText-SVM ranking scores are provisional. Its released implementation could overwrite the first prediction before computing Spearman. The historical SBERT script could misalign texts and labels. The common-head SBERT supplies the SBERT values used in the paired tests. `paired_tests.json` includes the sensitivity analysis excluding FastText-SVM.
- `data/human/` contains published study-design rows and task summaries. Table 6 uses the five professionals' published summary values. Table 7 weights the six teams equally and distinguishes peer agreement from agreement with team consensus. `NA` marks individual confidence, which the questionnaire did not measure numerically. `NR` marks unavailable individual timing. The package contains no raw survey responses or student worksheets. Reanalysis from individual responses requires separately authorized source records.

Modeling splits and historical summaries come from the [upstream replication repository at commit b7790ad](https://github.com/hil-se/EfficientSPEComparativeLearning/tree/b7790add78bd7039005b6029a3df0233e5084f0f).

## Rerun the model code

See [training instructions](training/README.md) for the encoder, regression, pair reconstruction, and comparative fitting commands. Model weights are pinned by revision and are fetched separately. The code writes new caches and fits under `work/`. The paper's saved results stay under `results/`.
