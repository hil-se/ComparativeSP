import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import regression as baseline
from pairwise import tags


def encoder_config(config):
    return {**config, "results_dir": str(Path(config["results_dir"]) / "encoder")}


def pool_hidden(hidden, attention_mask):
    from torch.nn import functional as F

    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    return F.normalize((hidden * mask).sum(1) / mask.sum(1).clamp_min(1e-9), p=2, dim=1)


def load_encoder(config):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    snapshot = Path(
        snapshot_download(
            config["model_name"],
            revision=config["model_revision"],
            local_files_only=True,
        )
    )
    native = json.loads((snapshot / "sentence_bert_config.json").read_text())
    modules = json.loads((snapshot / "modules.json").read_text())
    pooling = json.loads((snapshot / "1_Pooling/config.json").read_text())
    if (
        native["max_seq_length"] != config["max_length"]
        or not pooling["pooling_mode_mean_tokens"]
    ):
        raise ValueError("The native SBERT token/pooling setup differs")
    if [m["type"].split(".")[-1] for m in modules] != [
        "Transformer",
        "Pooling",
        "Normalize",
    ]:
        raise ValueError("Unexpected native sentence-transformer pipeline")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model, loading = AutoModel.from_pretrained(
        snapshot,
        local_files_only=True,
        torch_dtype=torch.float32,
        add_pooling_layer=False,
        output_loading_info=True,
    )
    if (
        loading.get("missing_keys")
        or loading.get("mismatched_keys")
        or loading.get("error_msgs")
    ):
        raise ValueError("SBERT encoder weights were not completely loaded")
    if any(not k.startswith("pooler.") for k in loading.get("unexpected_keys", [])):
        raise ValueError("Unexpected SBERT checkpoint tensors")
    if model.config.hidden_size != config["embedding_dimension"]:
        raise ValueError("Unexpected SBERT dimension")
    model.eval().requires_grad_(False)
    return (
        model,
        tokenizer,
        dict(
            snapshot=str(snapshot),
            loading_info=loading,
            native_pipeline=modules,
            native_sentence_config=native,
            native_pooling=pooling,
        ),
    )


def encode_texts(model, tokenizer, texts, config):
    import torch

    batch = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=config["max_length"],
        return_tensors="pt",
    )
    with torch.inference_mode():
        return (
            pool_hidden(model(**batch).last_hidden_state, batch["attention_mask"])
            .cpu()
            .numpy()
        )


def probe(config, loaded=None):
    import torch
    import transformers

    model, tokenizer, native = loaded or load_encoder(config)
    texts = [
        "A short issue.",
        "Implement a software configuration migration and add validation.",
        "Improve database transactions, logging and recovery. " * 100,
    ]
    batch = encode_texts(model, tokenizer, texts, config)
    cosines = [
        float(np.dot(batch[i], encode_texts(model, tokenizer, [t], config)[0]))
        for i, t in enumerate(texts)
    ]
    if min(cosines) < 0.99999 or not np.isfinite(batch).all():
        raise ValueError("SBERT batch versus single-input check failed")
    result = dict(
        **tags(config),
        passed=True,
        model_name=config["model_name"],
        model_revision=config["model_revision"],
        parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        dtype=str(next(model.parameters()).dtype),
        device="cpu",
        batch_single_cosine=cosines,
        versions=dict(
            python=platform.python_version(),
            torch=torch.__version__,
            transformers=transformers.__version__,
            numpy=np.__version__,
        ),
        **native,
    )
    baseline.write_json(Path(config["results_dir"]) / "encoder_probe.json", result)
    print(json.dumps(dict(stage="encoder_probe_passed", cosine=cosines)), flush=True)
    return result


def embed(config):
    encoded = encoder_config(config)
    loaded = load_encoder(config)
    metadata = probe(config, loaded)
    model, tokenizer, _ = loaded
    started, files = time.monotonic(), {}
    reference = json.loads(Path(config["split_manifest"]).read_text())
    for project in config["projects"]:
        for split in baseline.SPLITS:
            source, texts, labels, hashes = baseline.read_split(encoded, project, split)
            if baseline.sha256(source) != reference[source.name]["original_sha256"]:
                raise ValueError("Data differ from the Llama run")
            target = baseline.feature_path(encoded, project, split)
            target.parent.mkdir(parents=True, exist_ok=True)
            identity = baseline.feature_identity(encoded, source)
            if target.exists():
                baseline.load_features(encoded, project, split)
            else:
                lengths = np.asarray(
                    [len(x) for x in tokenizer(texts, truncation=False)["input_ids"]]
                )
                order = np.argsort(lengths, kind="stable")
                vectors = np.empty(
                    (len(texts), config["embedding_dimension"]), dtype=np.float32
                )
                for start in range(0, len(order), config["embedding_batch_size"]):
                    index = order[start : start + config["embedding_batch_size"]]
                    vectors[index] = encode_texts(
                        model, tokenizer, [texts[i] for i in index], config
                    )
                if not np.isfinite(vectors).all() or not np.allclose(
                    np.linalg.norm(vectors, axis=1), 1, atol=2e-5
                ):
                    raise ValueError("Invalid SBERT features")
                temporary = target.with_suffix(".tmp.npz")
                np.savez_compressed(
                    temporary,
                    embeddings=vectors,
                    labels=labels,
                    text_sha256=np.asarray(hashes),
                    identity=json.dumps(identity),
                    token_lengths=lengths,
                )
                temporary.replace(target)
            files[f"{project}/{split}"] = dict(
                rows=len(labels),
                dimensions=config["embedding_dimension"],
                cache_sha256=baseline.sha256(target),
                source_sha256=baseline.sha256(source),
            )
            print(
                json.dumps(
                    dict(
                        stage="embedded",
                        project=project,
                        split=split,
                        rows=len(labels),
                        seconds=round(time.monotonic() - started, 1),
                    )
                ),
                flush=True,
            )
    baseline.write_json(
        Path(config["results_dir"]) / "manifest.json",
        dict(
            **tags(config),
            config=config,
            files=files,
            encoder=metadata,
            protocol_notes=[
                "Text, labels and row hashes remain in original CSV order.",
                "Native frozen FP32 SBERT, masked mean plus L2 normalization and 256 tokens.",
                "Llama used BF16 encoder weights; both pipelines train FP32 scalar heads.",
                "Regression and comparative head functions are reused unchanged from the Llama runs.",
            ],
        ),
    )
