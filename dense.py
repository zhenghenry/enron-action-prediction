"""MiniLM reranking for lexical shortlists. Compute embeddings once on CPU."""

import json
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from prepare import D
from screening import OUT

REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def fetch(name):
    path = D / "models" / Path(name).name
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(
            "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/"
            + REV
            + "/"
            + name,
            tmp,
        )
        tmp.replace(path)
    return str(path)


def encode():
    tok = Tokenizer.from_file(fetch("tokenizer.json"))
    tok.enable_truncation(max_length=96)
    tok.enable_padding()
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 3
    sess = ort.InferenceSession(
        fetch("onnx/model_qint8_arm64.onnx"), opt, providers=["CPUExecutionProvider"]
    )
    texts = {}
    for x in map(json.loads, (OUT / "screen.jsonl").open()):
        if x["reason"]:
            continue
        texts[x["id"]] = (
            x["subject"] + " " + x["request"] + " " + " ".join(x["thread"][-1:])
        )
        if x["split"] in ("earlier", "train", "later"):
            texts["a" + x["id"]] = x["reply"]
    for m in map(json.loads, (OUT / "memories.jsonl").open()):
        texts[m["mid"]] = m["subject"] + " " + m["text"]
    keys = sorted(texts, key=lambda k: (len(texts[k]), k))
    print("Embedding", len(keys), flush=True)
    vec = np.zeros((len(keys), 384), dtype=np.float32)
    for i in range(0, len(keys), 32):
        batch = tok.encode_batch([texts[k] for k in keys[i : i + 32]])
        ids = np.asarray([e.ids for e in batch], dtype="int64")
        mask = np.asarray([e.attention_mask for e in batch], dtype="int64")
        y = sess.run(
            None,
            dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids)),
        )[0]
        v = (y * mask[:, :, None].astype(np.float32)).sum(axis=1)
        vec[i : i + len(batch)] = v / np.maximum(
            1e-8, np.linalg.norm(v, axis=1, keepdims=True)
        )
        if i % 3200 == 0:
            print(i, flush=True)
    np.save(OUT / "vectors.npy", vec)
    (OUT / "vector-ids.json").write_text(json.dumps(keys))


if __name__ == "__main__":
    encode()
