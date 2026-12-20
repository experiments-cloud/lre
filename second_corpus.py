import argparse, gzip, json, os, unicodedata, urllib.request
import numpy as np, pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr

BASE = "https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/main/"
NO_SPACE_SCRIPTS = {"Hans", "Hant", "Hani", "Jpan", "Hira", "Kana", "Thai", "Laoo", "Khmr", "Mymr", "Tibt"}


def read_ntrex(fname, cache):
    fpath = f"{cache}/{fname}"
    if not os.path.exists(fpath):
        open(fpath, "wb").write(urllib.request.urlopen(BASE + fname.replace("__", "/"), timeout=60).read())
    t = [unicodedata.normalize("NFC", x) for x in open(fpath, encoding="utf-8").read().split("\n")]
    return t[:-1] if t and t[-1] == "" else t


ap = argparse.ArgumentParser()
ap.add_argument("counts")
ap.add_argument("--split", default="devtest")
ap.add_argument("--outdir", default="salida")
ap.add_argument("--cache", default="cache_ntrex")
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
os.makedirs(a.cache, exist_ok=True)

codes = [l.split()[0] for l in urllib.request.urlopen(BASE + "LANGUAGES.tsv", timeout=30).read().decode().splitlines()]
codes = ["afr"] + codes if codes[0] != "afr" else codes
en = read_ntrex("NTREX-128__newstest2019-src.eng.txt", a.cache)
we = sum(len(x.split()) for x in en)
word_counts = {}
for c in codes:
    try:
        t = read_ntrex(f"NTREX-128__newstest2019-ref.{c}.txt", a.cache)
    except Exception:
        continue
    if len(t) == len(en):
        word_counts[c] = sum(len(x.split()) for x in t)

d = json.load(gzip.open(a.counts, "rt", encoding="utf-8"))
st = d["splits"][a.split]["text_stats"]
wf = sum(st["eng_Latn"]["words"])
flores = {}
for l, s in st.items():
    if l != "eng_Latn" and l.split("_")[1] not in NO_SPACE_SCRIPTS:
        flores.setdefault(l.split("_")[0], []).append((l, wf / sum(s["words"])))

rows = []
for c, w in word_counts.items():
    iso, _, scr = c.partition("-")
    cand = flores.get(iso, [])
    if scr:
        cand = [x for x in cand if x[0].endswith("_" + scr)]
    if len(cand) == 1:
        rows.append(dict(ntrex=c, flores=cand[0][0], g_flores=cand[0][1], g_ntrex=we / w))
M = pd.DataFrame(rows)
M.to_csv(f"{a.outdir}/g_two_corpora.csv", index=False)
lf, ln = np.log(M.g_flores), np.log(M.g_ntrex)
print("ntrex sentences", len(en), "files read", len(word_counts), "matched", len(M))
print("spearman", spearmanr(M.g_flores, M.g_ntrex)[0], "kendall", kendalltau(M.g_flores, M.g_ntrex)[0],
      "pearson log", pearsonr(lf, ln)[0])
print("median abs log diff", (lf - ln).abs().median(), "max", (lf - ln).abs().max(),
      "sd log g", lf.std(), ln.std())
