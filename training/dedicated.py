import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import regression as base


def pool(hidden, mask, method):
    import torch.nn.functional as F

    if not mask.bool().any(1).all():
        raise ValueError("All-padding input")
    if method.startswith("attention-masked mean"):
        x = hidden.float().masked_fill(~mask.bool().unsqueeze(-1), 0).sum(1) / mask.sum(
            1, keepdim=True
        )
    elif method.startswith("CLS"):
        if not mask[:, 0].bool().all():
            raise ValueError("CLS requires right padding")
        x = hidden[:, 0].float()
    else:
        raise ValueError("Unknown pooling recipe")
    return F.normalize(x, p=2, dim=1)


def embed(c, probe_only=False):
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Encoder extraction requires allocated GPU")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    snapshot = Path(
        snapshot_download(
            c["model_name"], revision=c["model_revision"], local_files_only=True
        )
    )
    for f, h in c["model_recipe_sha256"].items():
        if base.sha256(snapshot / f) != h:
            raise ValueError("Downloaded model recipe differs: " + f)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    tokenizer.padding_side = "right"
    model, loading = AutoModel.from_pretrained(
        snapshot,
        local_files_only=True,
        torch_dtype=torch.float32,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    # Some sentence-transformer checkpoints omit BERT's unused dense pooler.
    allowed_missing = {"pooler.dense.weight", "pooler.dense.bias"}
    missing = set(loading.get("missing_keys", []))
    if (
        missing - allowed_missing
        or loading.get("mismatched_keys")
        or loading.get("error_msgs")
    ):
        raise ValueError("Incomplete pretrained backbone: " + str(loading))
    if missing and c["model_type"] != "bert":
        raise ValueError("Unexpected missing weights")
    model.eval().requires_grad_(False).to("cuda")
    if model.config.hidden_size != c["embedding_dimension"]:
        raise ValueError("Embedding dimension differs")
    if hasattr(model.config, "reference_compile"):
        model.config.reference_compile = False
    versions = dict(
        torch=torch.__version__,
        transformers=transformers.__version__,
        numpy=np.__version__,
    )
    output = Path(c["results_dir"])
    base.write_json(
        output / "encoder.json",
        dict(
            model_name=c["model_name"],
            model_revision=c["model_revision"],
            config_sha256=c["config_sha256"],
            script_sha256=c["script_sha256"],
            parameters=sum(p.numel() for p in model.parameters()),
            trainable_parameters=0,
            model_class=type(model).__name__,
            dtype=str(next(model.parameters()).dtype),
            gpu=torch.cuda.get_device_name(0),
            versions=versions,
            loading_info=json.loads(
                json.dumps(
                    loading,
                    default=lambda x: (
                        sorted(x, key=str)
                        if isinstance(x, (set, frozenset))
                        else str(x)
                    ),
                )
            ),
            unused_pooler_missing=sorted(missing),
            pooling=c["pooling"],
            input_prefix=c["input_prefix"],
        ),
    )

    def encode(texts):
        inputs = [c["input_prefix"] + t for t in texts]
        batch = tokenizer(
            inputs,
            padding=True,
            truncation=True,
            max_length=c["max_length"],
            return_tensors="pt",
        ).to("cuda")
        with torch.inference_mode():
            return pool(
                model(**batch).last_hidden_state, batch["attention_mask"], c["pooling"]
            )

    _, texts, _, _ = base.read_split(c, c["projects"][0], "train")
    lengths = [
        len(t)
        for t in tokenizer([c["input_prefix"] + t for t in texts], truncation=False)[
            "input_ids"
        ]
    ]
    order = np.argsort(lengths, kind="stable")
    indices = [order[0], order[len(order) // 2], order[-1]]
    probe_texts = [texts[i] for i in indices]
    batched = encode(probe_texts)
    similarities = [
        float((batched[i] * encode([t])[0]).sum()) for i, t in enumerate(probe_texts)
    ]
    prod_texts = probe_texts + [
        texts[order[i]]
        for i in np.linspace(
            0, len(order) - 1, c["embedding_batch_size"] - 3, dtype=int
        )
    ]
    production = encode(prod_texts)
    production_cosines = (production[:3] * batched).sum(1).tolist()
    if (
        min(similarities + production_cosines) < 0.99999
        or not torch.isfinite(production).all()
    ):
        raise ValueError("Padding/batch invariance failed")
    # Independent library path verifies the checkpoint's native pooling recipe.
    reference = SentenceTransformer(
        str(snapshot),
        device="cuda",
        model_kwargs={"torch_dtype": torch.float32, "attn_implementation": "sdpa"},
    )
    reference.max_seq_length = c["max_length"]
    reference.eval()
    if hasattr(reference[0].auto_model.config, "reference_compile"):
        reference[0].auto_model.config.reference_compile = False
    expected = reference.encode(
        [c["input_prefix"] + t for t in probe_texts],
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    native_cosines = (expected * batched).sum(1).tolist()
    if min(native_cosines) < 0.99999 or not torch.allclose(
        expected, batched, atol=2e-5, rtol=2e-5
    ):
        raise ValueError(
            "Native sentence-transformers recipe does not reproduce adapter"
        )
    del reference, expected, production, batched
    torch.cuda.empty_cache()
    base.write_json(
        output / "encoder_probe.json",
        dict(
            passed=True,
            real_pretrained_gpu=True,
            config_sha256=c["config_sha256"],
            script_sha256=c["script_sha256"],
            model_name=c["model_name"],
            model_revision=c["model_revision"],
            batch_single_cosine=similarities,
            production_batch_cosine=production_cosines,
            production_batch_size=c["embedding_batch_size"],
            native_recipe_cosine=native_cosines,
            max_length=c["max_length"],
            probe_only=probe_only,
        ),
    )
    print(
        json.dumps(
            dict(
                stage="encoder_probe_passed",
                model=c["model_name"],
                native_cosines=native_cosines,
            )
        ),
        flush=True,
    )
    if probe_only:
        return
    started = time.monotonic()
    files = {}
    for project in c["projects"]:
        for split in base.SPLITS:
            source, raw, labels, hashes = base.read_split(c, project, split)
            inputs = [c["input_prefix"] + t for t in raw]
            input_hashes = [hashlib.sha256(t.encode()).hexdigest() for t in inputs]
            lens = np.asarray(
                [len(t) for t in tokenizer(inputs, truncation=False)["input_ids"]]
            )
            target = base.feature_path(c, project, split)
            identity = base.feature_identity(c, source)
            files[f"{project}/{split}"] = dict(
                rows=len(raw), sha256=base.sha256(source)
            )
            if target.exists():
                base.load_features(c, project, split)
                with np.load(target, allow_pickle=False) as z:
                    if z["input_sha256"].tolist() != input_hashes or not np.array_equal(
                        z["token_lengths"], lens
                    ):
                        raise ValueError("Stale cache input hashes/lengths")
                continue
            order = np.argsort(lens, kind="stable")
            features = np.empty((len(raw), c["embedding_dimension"]), dtype=np.float32)
            for start in range(0, len(order), c["embedding_batch_size"]):
                ix = order[start : start + c["embedding_batch_size"]]
                features[ix] = encode([raw[i] for i in ix]).cpu().numpy()
            if not np.isfinite(features).all() or not np.allclose(
                np.linalg.norm(features, axis=1), 1, atol=2e-5
            ):
                raise ValueError("Invalid embeddings")
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                embeddings=features,
                labels=labels,
                text_sha256=hashes,
                input_sha256=input_hashes,
                identity=json.dumps(identity),
                token_lengths=lens,
            )
            tmp.replace(target)
            print(
                json.dumps(
                    dict(
                        stage="embedded",
                        model=c["model_name"],
                        project=project,
                        split=split,
                        rows=len(raw),
                        elapsed_seconds=round(time.monotonic() - started, 1),
                    )
                ),
                flush=True,
            )
    base.write_json(
        output / "manifest.json",
        dict(
            config=c,
            files=files,
            versions=versions,
            protocol_notes=[
                "Frozen FP32 dedicated embeddings; full native dimension; 256 total tokens.",
                "Regression and comparative heads reuse the validated fixed training protocol.",
                "Prefixes fixed before running; test outcomes never select an encoder recipe.",
            ],
        ),
    )
    base.write_json(
        output / "embedding_complete.json",
        dict(
            passed=True,
            splits=len(files),
            elapsed_seconds=time.monotonic() - started,
            max_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
