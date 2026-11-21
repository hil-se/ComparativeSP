"""Encode the project splits with the five frozen encoders used in Table 1."""

import json
import os
from pathlib import Path

import numpy as np
import regression
import torch
from torch.nn.functional import normalize


def load_encoder(config):
    from transformers import AutoModel, AutoTokenizer

    name = config["run_id"]
    source = {"revision": config["model_revision"], "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], **source)
    tokenizer.padding_side = config.get("padding_side", "right")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.manual_seed(0)

    if name == "Qwen3":
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
        options = {
            "dtype": torch.bfloat16,
            "attn_implementation": "sdpa",
            "low_cpu_mem_usage": True,
            "device_map": "auto",
            "max_memory": {0: config["gpu_memory"], "cpu": config["cpu_memory"]},
        }
    elif name == "SBERT":
        options = {"torch_dtype": torch.float32, "add_pooling_layer": False}
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        options = {"torch_dtype": torch.float32, "attn_implementation": "sdpa"}

    model = AutoModel.from_pretrained(config["model_name"], **source, **options)
    if name == "Qwen3":
        model.config.use_cache = False
        model.config.pad_token_id = tokenizer.pad_token_id
    elif name != "SBERT":
        model.to("cuda")
        if name == "ModernBERT":
            model.config.reference_compile = False
    return model.eval().requires_grad_(False), tokenizer


def pool(hidden, mask, method):
    if method.startswith("last non-padding token"):
        # Qwen3 uses left padding, so the last position is always a real token.
        vector = hidden[:, -1].float()
    elif method.startswith("CLS"):
        vector = hidden[:, 0].float()
    else:
        mask = mask.unsqueeze(-1)
        vector = hidden.float().masked_fill(mask == 0, 0).sum(1) / mask.sum(1)
    return normalize(vector, dim=1)


def embed(config, projects):
    model, tokenizer = load_encoder(config)
    device = model.get_input_embeddings().weight.device
    name = config["run_id"]
    batch_size = config["embedding_batch_size"]
    tokenizer_options = {"return_token_type_ids": False} if name == "Qwen3" else {}
    forward_options = {"use_cache": False} if name == "Qwen3" else {}
    for project in projects:
        for split in regression.SPLITS:
            path = Path(config["data_dir"]) / f"{project}_{split}.csv"
            source_hash = regression.sha256(path)
            if source_hash != config["split_metadata"][path.name]["original_sha256"]:
                raise ValueError(
                    f"Encoding {path.name} requires the original split. Use --data-dir."
                )
            target = regression.feature_path(config, project, split)
            identity = regression.feature_identity(config, source_hash)
            if target.exists():
                regression.check_feature_recipe(target, identity)
                continue

            texts, labels, hashes = regression.read_split(path)
            inputs = [config.get("input_prefix", "") + text for text in texts]
            lengths = [
                len(ids) for ids in tokenizer(inputs, truncation=False)["input_ids"]
            ]
            # Batch similar lengths, then put each embedding back in its original CSV row.
            order = np.argsort(lengths, kind="stable")
            vectors = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
            with torch.inference_mode():
                for start in range(0, len(order), batch_size):
                    rows = order[start : start + batch_size]
                    batch = tokenizer(
                        [inputs[i] for i in rows],
                        padding=True,
                        truncation=True,
                        max_length=config["max_length"],
                        return_tensors="pt",
                        **tokenizer_options,
                    ).to(device)
                    hidden = model(**batch, **forward_options).last_hidden_state
                    vectors[rows] = (
                        pool(hidden, batch["attention_mask"], config["pooling"])
                        .cpu()
                        .numpy()
                    )
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                embeddings=vectors,
                labels=labels,
                text_sha256=hashes,
                identity=json.dumps(identity),
            )
            tmp.replace(target)
            print(f"Encoded {name} {project} {split} ({len(texts)} issues)", flush=True)
