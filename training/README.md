# Training and pair reconstruction

`run.py` reuses the sampling, pooling and fitting routines from the archived experiment runs. `reference/training_sources.json` in the repository root identifies their source files. The portable entry point replaces the original cluster paths and job orchestration. The five configuration files pin model revision, token budget, pooling, instructions and regression settings. `configs/comparative.json` records the neural and LinearSVM settings. Qwen3 uses the final non-padding token and the original task instruction.

## Verify pair reconstruction

From the repository root, use Python 3.11 with NumPy installed. The saved-result dependencies and this pair check can share an environment.

```sh
.venv/bin/python -m pip install numpy==1.26.4
.venv/bin/python training/run.py check-pairs
```

The command reconstructs the exact training and validation pair CSVs for every project, seed and budget, checks 1,920 SHA-256 hashes and discards the temporary CSVs. It uses labels, row order and original text digests, including those for withheld issue descriptions. A short check uses `--project jirasoftware --seed 0 --k 1`.

## Refit an individual treatment

Use separate environments for encoding and for fitting the scalar heads. The historical fitting environment used Python 3.11.7, PyTorch 2.1.1, NumPy 1.26.4, SciPy 1.11.4 and scikit-learn 1.4.0. SBERT was encoded on CPU with Transformers 4.46.3. Qwen3 and the three dedicated encoders used Python 3.12, CUDA PyTorch 2.9.1+cu128 and Transformers 5.17.0. Install `training/requirements-sbert.txt` for SBERT, `training/requirements-fit.txt` for fitting, or `training/requirements-gpu.txt` in the matching CUDA environment after installing PyTorch. Use the same model cache when fetching and embedding.

The following commands show the Qwen3 run for one project. `encoder_python` and `fit_python` are paths to the two Python interpreters. Set `splits` to the directory of original, unmodified split CSVs when an affected project needs encoding. The runner verifies their hashes. `--work` may be supplied to each stage to select a common cache and result directory.

```sh
"$encoder_python" training/run.py fetch --model Qwen3
"$encoder_python" training/run.py embed --model Qwen3 --project jirasoftware --data-dir "$splits"
"$fit_python" training/run.py regression --model Qwen3 --project jirasoftware --seed 0 --data-dir "$splits"
"$fit_python" training/run.py comparative --project jirasoftware --seed 0 --k 1 --data-dir "$splits"
```

Omit `--project`, `--seed`, and `--k` for the full applicable grid. The encoder and regression stages accept `SBERT`, `Qwen3`, `ModernBERT`, `BGE` and `E5`. Comparative training uses Qwen3. Use `--method svm` or `--method neural` to run a subset of the comparative fits. `initial/` contains the ten original Qwen3 linear-head initializations as numeric NumPy arrays. Their hashes agree with the saved records across all six budgets and 16 projects. Restoring them avoids platform-specific differences in random initialization. The neural fits also verify the archived minibatch-order hash.

Encoder checks retain pretrained-weight, row-order and pooling checks from the original runners. The Qwen3 run originally included an additional comparison with an unprefixed cache on the cluster. That private cache was used only for an encoder sanity check. The package retains the within-batch and single-input checks. Embeddings and new fitted predictions can differ across hardware, numerical libraries and kernels. The offline paper replay uses the saved test predictions from the original runs.
