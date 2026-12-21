import argparse, gzip, json, os
import numpy as np, pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr

NO_SPACE_SCRIPTS = {"Hans", "Hant", "Hani", "Jpan", "Hira", "Kana", "Thai", "Laoo", "Khmr", "Mymr", "Tibt"}
EN = "eng_Latn"

ap = argparse.ArgumentParser()
ap.add_argument("counts")
ap.add_argument("--split", default="devtest")
ap.add_argument("--outdir", default="salida")
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)

d = json.load(gzip.open(a.counts, "rt", encoding="utf-8"))
sd = d["splits"][a.split]
st = sd["text_stats"]
ids = st[EN]["ids"]
rows = []
for tok, c in sd["tokens"].items():
    Te, We = sum(c[EN]), sum(st[EN]["words"])
    for lang, t in c.items():
        if lang == EN or st[lang]["ids"] != ids:
            continue
        T, W = sum(t), sum(st[lang]["words"])
        rows.append(dict(split=a.split, tok=tok, lang=lang, script=lang.split("_")[1],
                          r_sent=T / Te, r_word=(T / W) / (Te / We), wps_ratio=We / W))
R = pd.DataFrame(rows)
R = R[~R.script.isin(NO_SPACE_SCRIPTS)].copy()
R["identity_err"] = (R.r_word - R.r_sent * R.wps_ratio).abs()
R["rk_word"] = R.groupby("tok").r_word.rank(ascending=False)
R["rk_sent"] = R.groupby("tok").r_sent.rank(ascending=False)
R["shift"] = R.rk_sent - R.rk_word
R.to_csv(f"{a.outdir}/shifts_long.csv", index=False)

M = R.groupby("lang").agg(mean_shift=("shift", "mean"), min_shift=("shift", "min"), max_shift=("shift", "max"),
                          r_word=("r_word", "mean"), r_sent=("r_sent", "mean"), wps=("wps_ratio", "mean"),
                          n=("tok", "size"), script=("script", "first"))
M = M[M.n == R.tok.nunique()]
M.drop(columns="script").to_csv(f"{a.outdir}/shifts_summary.csv")
(M.reset_index()[["lang", "script", "r_sent", "r_word", "wps", "mean_shift"]]
 .rename(columns={"wps": "g"}).sort_values("lang").to_csv(f"{a.outdir}/per_language.csv", index=False))

rows = []
for tok, g in R.groupby("tok"):
    ls, lw, lg = np.log(g.r_sent), np.log(g.r_word), np.log(g.wps_ratio)
    rows.append(dict(tokenizer=tok, n=len(g), sd_log_sent=ls.std(), sd_log_word=lw.std(), sd_log_g=lg.std(),
                      pearson_logsent_logg=pearsonr(ls, lg)[0], spearman_sent_g=spearmanr(g.r_sent, g.wps_ratio)[0],
                      tau_sent_g=kendalltau(g.r_sent, g.wps_ratio)[0], tau_word_g=kendalltau(g.r_word, g.wps_ratio)[0],
                      tau_sent_word=kendalltau(g.r_sent, g.r_word)[0], var_share_g=lg.var() / lw.var(),
                      var_share_cov=2 * np.cov(ls, lg)[0, 1] / lw.var()))
pd.DataFrame(rows).set_index("tokenizer").to_csv(f"{a.outdir}/independence.csv")

rows = []
for tok, g in R.groupby("tok"):
    s2, w2 = g.r_sent > 2, g.r_word > 2
    row = dict(tokenizer=tok, n=len(g), above2_sent=int(s2.sum()), above2_word=int(w2.sum()),
               above2_sent_not_word=int((s2 & ~w2).sum()), above2_word_not_sent=int((~s2 & w2).sum()))
    for k in (10, 20, 30):
        row[f"top{k}_overlap"] = len(set(g.nlargest(k, "r_sent").lang) & set(g.nlargest(k, "r_word").lang))
    rows.append(row)
pd.DataFrame(rows).set_index("tokenizer").to_csv(f"{a.outdir}/threshold_topk_{a.split}.csv")

mm = M.mean_shift
same_dir = int((((M.min_shift > 0) | (M.max_shift < 0)) & (mm.abs() >= 25)).sum())
print("max log identity error", (np.log(R.r_word) - np.log(R.r_sent) - np.log(R.wps_ratio)).abs().max())
print("max spread across tokenizers of r_word / r_sent", (R.r_word / R.r_sent).groupby(R.lang).agg(lambda v: v.max() - v.min()).max())
print("languages", len(M), "g range", M.wps.min(), M.wps.max(), "sd log g", np.log(M.wps).std())
print("g<1", int((M.wps < 1).sum()), "g>1", int((M.wps > 1).sum()),
      "outside 0.8-1.25", int(((M.wps < 0.8) | (M.wps > 1.25)).sum()))
print("shift range single", R["shift"].min(), R["shift"].max(), "sd mean shift", mm.std(),
      "mean abs", mm.abs().mean(), "median abs", mm.abs().median())
print(">=25", int((mm.abs() >= 25).sum()), "up", int((mm >= 25).sum()), "down", int((mm <= -25).sum()),
      ">=50", int((mm.abs() >= 50).sum()), ">=75", int((mm.abs() >= 75).sum()), ">100", int((mm.abs() > 100).sum()))
print("same direction in all tokenizers among >=25:", same_dir)
print("spearman(mean shift, log g)", spearmanr(mm, np.log(M.wps))[0])
print("rank sd across tokenizers, median: word", R.groupby("lang").rk_word.std().median(),
      "sent", R.groupby("lang").rk_sent.std().median())
