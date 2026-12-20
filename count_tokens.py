import argparse, datetime, gzip, json, platform, unicodedata
from collections import defaultdict

DATASET = "openlanguagedata/flores_plus"
TOKENIZERS = {
    "gpt-4_cl100k": ("tiktoken", "cl100k_base"),
    "gpt-4o_o200k": ("tiktoken", "o200k_base"),
    "mistral-7b-v0.3": ("hf", "mistralai/Mistral-7B-v0.3"),
    "llama-3-8b": ("hf", "meta-llama/Meta-Llama-3-8B"),
    "qwen2.5-7b": ("hf", "Qwen/Qwen2.5-7B"),
    "deepseek-v3": ("hf", "deepseek-ai/DeepSeek-V3"),
    "gemma-2-9b": ("hf", "google/gemma-2-9b"),
}


def load_split(split):
    from datasets import load_dataset
    ds = load_dataset(DATASET, split=split)
    by_lang = defaultdict(dict)
    for row in ds:
        if row["text"]:
            key = f'{row["iso_639_3"]}_{row["iso_15924"]}'
            by_lang[key][int(row["id"])] = unicodedata.normalize("NFC", row["text"])
    return by_lang


def load_tokenizers():
    out, log = {}, {}
    for name, (kind, ident) in TOKENIZERS.items():
        try:
            if kind == "tiktoken":
                import tiktoken
                out[name] = ("tiktoken", tiktoken.get_encoding(ident))
            else:
                from transformers import AutoTokenizer
                out[name] = ("hf", AutoTokenizer.from_pretrained(ident))
            log[name] = "ok"
        except Exception as e:
            log[name] = f"skipped: {type(e).__name__}"
    return out, log


def count_batch(kind, tok, texts):
    if kind == "tiktoken":
        return [len(x) for x in tok.encode_batch(texts, disallowed_special=())]
    return [len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]]


ap = argparse.ArgumentParser()
ap.add_argument("--splits", nargs="+", default=["devtest", "dev"])
ap.add_argument("--out", default="counts_v2.json.gz")
a = ap.parse_args()

import importlib.metadata as md
versions = {}
for p in ("datasets", "transformers", "tiktoken", "tokenizers", "numpy"):
    try:
        versions[p] = md.version(p)
    except Exception:
        versions[p] = None
versions["python"] = platform.python_version()

toks, tok_log = load_tokenizers()
try:
    from huggingface_hub import HfApi
    sha = HfApi().dataset_info(DATASET).sha
except Exception as e:
    sha = f"unavailable: {type(e).__name__}"

result = {"meta": {"date": datetime.datetime.now().isoformat(timespec="seconds"), "dataset": DATASET,
                   "dataset_revision": sha, "versions": versions, "tokenizer_status": tok_log,
                   "normalisation": "NFC", "word_definition": "str.split() on whitespace"},
          "splits": {}}

for split in a.splits:
    by_lang = load_split(split)
    stats, counts = {}, {name: {} for name in toks}
    for lang, d in by_lang.items():
        ids = sorted(d)
        texts = [d[i] for i in ids]
        stats[lang] = {"ids": ids, "words": [len(t.split()) for t in texts],
                       "chars": [len(t) for t in texts], "bytes": [len(t.encode("utf-8")) for t in texts]}
    for name, (kind, tok) in toks.items():
        for lang, d in by_lang.items():
            counts[name][lang] = count_batch(kind, tok, [d[i] for i in sorted(d)])
    result["splits"][split] = {"text_stats": stats, "tokens": counts}

with gzip.open(a.out, "wt", encoding="utf-8") as fh:
    json.dump(result, fh)
