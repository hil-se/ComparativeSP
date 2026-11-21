# Rerun the experiments

Use Python 3.11 with `training/requirements-fit.txt` for the scalar heads. For SBERT encoding, use `training/requirements-sbert.txt` on CPU. For Qwen3, ModernBERT, BGE, and E5, use Python 3.12 with CUDA-enabled PyTorch 2.9.1 and `training/requirements-gpu.txt`. The model revisions, prefixes, pooling, token limits, and fitting settings are in `training/configs/`.

From the repository root, the following commands run Qwen3 for one project and seed. Set `encoder_python` and `fit_python` to the corresponding interpreters.

```sh
"$encoder_python" training/run.py fetch --model Qwen3
"$encoder_python" training/run.py embed --model Qwen3 --project jirasoftware
"$fit_python" training/run.py regression --model Qwen3 --project jirasoftware --seed 0
"$fit_python" training/run.py comparative --project jirasoftware --seed 0 --k 1
```

For projects with withheld issue text, pass `--data-dir /path/to/original/splits` when encoding. The heads use the labels and embeddings saved together in `work/embeddings/`. Use `--work PATH` across stages to select another output directory.

Omit `--project`, `--seed`, and `--k` to run the full grid for a model. The comparative experiment uses Qwen3. LinearSVM fits training pairs only. Hinge and Bradley–Terry share the same sampled pairs, saved initial weights, and minibatch order. Validation pair loss selects the neural checkpoints. Use `--method svm` or `--method neural` for either subset.

To inspect the sampling independently of model training, run `python training/run.py check-pairs` with NumPy installed. This compares reconstructed training and validation pairs against the archives. It also accepts `--project`, `--seed`, and `--k`. The original training scripts are identified in `reference/training_sources.json`.
