import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import regression as baseline


def versions():
    import torch
    import transformers

    return dict(
        python=platform.python_version(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        numpy=np.__version__,
    )


def format_inputs(config, texts):
    prefix = config.get("input_prefix", "")
    return [prefix + text for text in texts]


def pool_hidden(hidden, attention_mask, pooling):
    import torch
    from torch.nn import functional as F

    hidden = hidden.float()
    mask = attention_mask.to(hidden.device)
    if pooling.startswith("last non-padding token"):
        # Supports both padding sides without assuming that pad ID differs from EOS.
        positions = torch.arange(mask.shape[1], device=hidden.device)[None, :]
        indices = positions.masked_fill(mask == 0, -1).max(dim=1).values
        if (indices < 0).any():
            raise ValueError("All-padding input")
        pooled = hidden[torch.arange(len(hidden), device=hidden.device), indices]
    elif pooling.startswith("attention-masked mean"):
        expanded = mask.unsqueeze(-1)
        pooled = (hidden * expanded).sum(1) / expanded.sum(1).clamp_min(1)
    else:
        raise ValueError("Unknown pooling strategy")
    return F.normalize(pooled, p=2, dim=1)


def model_placement(model):
    """Record placement without requiring Accelerate's optional metadata."""
    device_map = getattr(model, "hf_device_map", None)
    if device_map is not None:
        return {name: str(device) for name, device in device_map.items()}
    tensors = list(model.named_parameters()) + list(model.named_buffers())
    devices = {str(tensor.device) for _, tensor in tensors}
    if not devices:
        raise ValueError("Cannot record placement of a model without tensors")
    if len(devices) == 1:
        return {"": next(iter(devices))}
    return {name: str(tensor.device) for name, tensor in tensors}


def loading_metadata(loading):
    """Normalize diagnostic containers without changing strict weight checks."""

    def encode(value):
        if isinstance(value, (set, frozenset)):
            return sorted(value, key=str)
        return str(value)

    return json.loads(json.dumps(loading, default=encode, allow_nan=False))


def embed(config, probe_only=False):
    import torch
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("The full Qwen runs require a CUDA GPU")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(
        config["model_name"], revision=config["model_revision"], local_files_only=True
    )
    tokenizer.pad_token = (
        tokenizer.eos_token
        if config["model_type"] == "llama"
        else (tokenizer.pad_token or tokenizer.eos_token)
    )
    tokenizer.padding_side = config["padding_side"]
    loaded, loading = AutoModel.from_pretrained(
        config["model_name"],
        revision=config["model_revision"],
        local_files_only=True,
        **(
            {"torch_dtype": torch.bfloat16}
            if config["model_type"] == "llama"
            else {"dtype": torch.bfloat16}
        ),
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        device_map="auto",
        max_memory={0: config["gpu_memory"], "cpu": config["cpu_memory"]},
        output_loading_info=True,
    )
    if (
        loading.get("missing_keys")
        or loading.get("mismatched_keys")
        or loading.get("error_msgs")
    ):
        raise ValueError(
            "Pretrained encoder weights were not loaded completely: " + str(loading)
        )
    placement = model_placement(loaded)
    loaded.eval().requires_grad_(False)
    if config["model_type"] == "qwen3_5":
        model = loaded.language_model
    else:
        model = loaded
    model.config.use_cache = False
    if config["model_type"] != "llama":
        model.config.pad_token_id = tokenizer.pad_token_id
    model.eval().requires_grad_(False)
    device = model.get_input_embeddings().weight.device
    baseline.write_json(
        Path(config["results_dir"]) / "encoder.json",
        dict(
            model_name=config["model_name"],
            model_revision=config["model_revision"],
            config_sha256=config["config_sha256"],
            script_sha256=config["script_sha256"],
            parameters=sum(p.numel() for p in model.parameters()),
            trainable_parameters=sum(
                p.numel() for p in model.parameters() if p.requires_grad
            ),
            model_class=type(model).__name__,
            dtype=str(next(model.parameters()).dtype),
            device_map=placement,
            device_map_source="hf_device_map"
            if getattr(loaded, "hf_device_map", None) is not None
            else "tensor_devices",
            gpu=torch.cuda.get_device_name(0),
            versions=versions(),
            pooling=config["pooling"],
            padding_side=tokenizer.padding_side,
            loading_info=loading_metadata(loading),
        ),
    )
    # Verify real pretrained inference before writing a split cache. Padding must
    # not change an issue's representation materially under BF16 arithmetic.
    _, probe_texts, _, _ = baseline.read_split(config, config["projects"][0], "train")
    probe_texts = format_inputs(config, probe_texts)
    probe_lengths = [
        len(ids) for ids in tokenizer(probe_texts, truncation=False)["input_ids"]
    ]
    probe_order = np.argsort(probe_lengths)
    all_probe_texts = probe_texts
    probe_indices = [
        probe_order[0],
        probe_order[len(probe_order) // 2],
        probe_order[-1],
    ]
    probe_texts = [all_probe_texts[i] for i in probe_indices]

    def encode_probe(texts):
        batch = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=config["max_length"],
            return_tensors="pt",
            return_token_type_ids=False,
        ).to(device)
        with torch.inference_mode():
            hidden = model(**batch, use_cache=False).last_hidden_state
            return pool_hidden(hidden, batch["attention_mask"], config["pooling"])

    batched_probe = encode_probe(probe_texts)
    similarities = []
    for i, text in enumerate(probe_texts):
        single_probe = encode_probe([text])
        similarity = float((batched_probe[i : i + 1] * single_probe).sum())
        if not np.isfinite(similarity) or similarity < 0.999:
            raise ValueError(
                "Padded/single-input encoder probe failed: " + str(similarity)
            )
        similarities.append(similarity)
    # Exercise the actual production batch size and maximum sequence length too.
    batch_indices = probe_indices + [
        probe_order[i]
        for i in np.linspace(
            0,
            len(probe_order) - 1,
            max(0, config["embedding_batch_size"] - 3),
            dtype=int,
        )
    ]
    production_probe = encode_probe([all_probe_texts[i] for i in batch_indices])
    if not torch.isfinite(production_probe).all() or not torch.allclose(
        production_probe.norm(dim=1),
        torch.ones(len(production_probe), device=production_probe.device),
        atol=2e-5,
    ):
        raise ValueError("Invalid production-size pretrained encoder batch")
    production_cosines = (production_probe[:3] * batched_probe).sum(dim=1).tolist()
    if min(production_cosines) < 0.999:
        raise ValueError(
            "Production-batch encoder probe failed: " + str(production_cosines)
        )
    baseline.write_json(
        Path(config["results_dir"]) / "encoder_probe.json",
        dict(
            passed=True,
            real_pretrained_gpu=True,
            probe_only=probe_only,
            config_sha256=config["config_sha256"],
            script_sha256=config["script_sha256"],
            model_name=config["model_name"],
            model_revision=config["model_revision"],
            batch_single_cosine=similarities,
            production_batch_cosine=production_cosines,
            production_batch_size=len(batch_indices),
            max_length=config["max_length"],
            pooling=config["pooling"],
        ),
    )
    print(
        json.dumps(
            dict(
                stage="encoder_probe_passed",
                cosine=similarities,
                production_batch_cosine=production_cosines,
                probe_only=probe_only,
            )
        ),
        flush=True,
    )
    if probe_only:
        return
    del production_probe, batched_probe
    started = time.monotonic()
    for project in config["projects"]:
        for split in baseline.SPLITS:
            path, texts, labels, hashes = baseline.read_split(config, project, split)
            target = baseline.feature_path(config, project, split)
            identity = baseline.feature_identity(config, path)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                with np.load(target, allow_pickle=False) as cached:
                    if json.loads(str(cached["identity"])) != identity:
                        raise ValueError("Stale feature cache: " + str(target))
                    if cached["text_sha256"].tolist() != hashes or not np.array_equal(
                        cached["labels"], labels
                    ):
                        raise ValueError(
                            "Feature/label alignment mismatch: " + str(target)
                        )
                continue
            model_inputs = format_inputs(config, texts)
            tokenized = tokenizer(
                model_inputs, add_special_tokens=True, truncation=False
            )
            lengths = np.asarray([len(ids) for ids in tokenized["input_ids"]])
            order = np.argsort(lengths, kind="stable")
            features = np.empty(
                (len(texts), model.config.hidden_size), dtype=np.float32
            )
            for start in range(0, len(order), config["embedding_batch_size"]):
                indices = order[start : start + config["embedding_batch_size"]]
                batch = tokenizer(
                    [model_inputs[i] for i in indices],
                    padding=True,
                    truncation=True,
                    max_length=config["max_length"],
                    return_tensors="pt",
                    return_token_type_ids=False,
                ).to(device)
                with torch.inference_mode():
                    hidden = model(**batch, use_cache=False).last_hidden_state
                    features[indices] = (
                        pool_hidden(hidden, batch["attention_mask"], config["pooling"])
                        .cpu()
                        .numpy()
                    )
                if start % (10 * config["embedding_batch_size"]) == 0:
                    print(
                        json.dumps(
                            dict(
                                stage="embed",
                                project=project,
                                split=split,
                                done=min(start + len(indices), len(texts)),
                                total=len(texts),
                                elapsed_seconds=round(time.monotonic() - started, 1),
                            )
                        ),
                        flush=True,
                    )
            if not np.isfinite(features).all():
                raise ValueError("Nonfinite embeddings")
            temporary = target.with_suffix(".tmp.npz")
            np.savez_compressed(
                temporary,
                embeddings=features,
                labels=labels,
                text_sha256=np.asarray(hashes),
                identity=json.dumps(identity),
                token_lengths=lengths,
                input_sha256=np.asarray(
                    [hashlib.sha256(t.encode()).hexdigest() for t in model_inputs]
                ),
            )
            temporary.replace(target)
            print(
                json.dumps(
                    dict(
                        stage="embedded",
                        project=project,
                        split=split,
                        rows=len(texts),
                        truncated=int((lengths > config["max_length"]).sum()),
                        elapsed_seconds=round(time.monotonic() - started, 1),
                    )
                ),
                flush=True,
            )
