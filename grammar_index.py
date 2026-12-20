import argparse, gzip, io, json, os, urllib.request
import numpy as np, pandas as pd
from scipy.stats import spearmanr

GB = "https://raw.githubusercontent.com/grambank/grambank/master/cldf/"
GLOTTO = "https://raw.githubusercontent.com/glottolog/glottolog-cldf/master/cldf/languages.csv"
WALS = "https://raw.githubusercontent.com/cldf-datasets/wals/v2020.6/cldf/"
EN = "eng_Latn"
NO_SPACE_SCRIPTS = {"Hans", "Hant", "Hani", "Jpan", "Hira", "Kana", "Thai", "Laoo", "Khmr", "Mymr", "Tibt"}
ISO_FIX = {"ekk": "est", "lvs": "lav", "zsm": "msa"}
MIN_FEATURES = 15
B, SEED = 2000, 42


def fetch(url, cache, **kw):
    if os.path.exists(cache):
        return pd.read_csv(cache, **kw)
    raw = urllib.request.urlopen(url, timeout=120).read()
    open(cache, "wb").write(raw)
    return pd.read_csv(io.BytesIO(raw), **kw)


def ratio_table(path, split):
    d = json.load(gzip.open(path, "rt"))
    sd = d["splits"][split]
    st = sd["text_stats"]
    ids = st[EN]["ids"]
    rows = []
    for tok, c in sd["tokens"].items():
        te, we = sum(c[EN]), sum(st[EN]["words"])
        for lang, t in c.items():
            if lang == EN or st[lang]["ids"] != ids:
                continue
            w = sum(st[lang]["words"])
            T = sum(t)
            rows.append(dict(tok=tok, lang=lang, script=lang.split("_")[1],
                              r_sent=T / te, r_word=(T / w) / (te / we), wps_ratio=we / w))
    R = pd.DataFrame(rows)
    R = R[~R.script.isin(NO_SPACE_SCRIPTS)].copy()
    R["rk_word"] = R.groupby("tok").r_word.rank(ascending=False)
    R["rk_sent"] = R.groupby("tok").r_sent.rank(ascending=False)
    R["shift"] = R.rk_sent - R.rk_word
    ntok = R.tok.nunique()
    S = R.groupby("lang").agg(mean_shift=("shift", "mean"), wps=("wps_ratio", "mean"),
                              n=("tok", "size"), script=("script", "first")).reset_index()
    S = S[S.n == ntok].copy()
    S["log_wps"] = np.log(S.wps)
    S["iso"] = S.lang.str.split("_").str[0]
    return S


def bound_index(cache, min_n=MIN_FEATURES):
    P = fetch(GB + "parameters.csv", f"{cache}/gb_parameters.csv", low_memory=False)
    V = fetch(GB + "values.csv", f"{cache}/gb_values.csv", low_memory=False)
    L = fetch(GB + "languages.csv", f"{cache}/gb_languages.csv", low_memory=False)
    feats = P[P.Boundness == 1].ID.tolist()
    v = V[V.Parameter_ID.isin(feats) & V.Value.astype(str).isin(["0", "1"])].copy()
    v["Value"] = v.Value.astype(int)
    g = v.groupby("Language_ID").agg(n_feat=("Value", "size"), bound_share=("Value", "mean")).reset_index()
    g = g[g.n_feat >= min_n]
    g["gb_family"] = g.Language_ID.map(L.set_index("ID").Family_name)
    return g, P[P.Boundness == 1][["ID", "Name"]]


def boot_ci(fun, n, rng):
    out = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        v = fun(i)
        if np.isfinite(v):
            out.append(v)
    return np.percentile(out, [2.5, 97.5])


def within_family(d):
    d = d.copy()
    d["fam"] = d.gb_family.fillna("isolate_" + d.lang)
    for c in ("bound_share", "log_wps"):
        d[c + "_dm"] = d[c] - d.groupby("fam")[c].transform("mean")
    return d[d.groupby("fam").lang.transform("size") >= 2]


def wals_22a(G, cache):
    kw = dict(keep_default_na=False, na_values=[""], dtype=str)
    wl = fetch(WALS + "languages.csv", f"{cache}/wals_languages.csv", **kw)
    wv = fetch(WALS + "values.csv", f"{cache}/wals_values.csv", **kw)
    wl = wl.dropna(subset=["ISO639P3code"]).drop_duplicates("ISO639P3code")
    v = wv[wv.Parameter_ID == "22A"][["Language_ID", "Value"]].dropna()
    v["Value"] = v.Value.astype(int)
    S = G[["lang", "iso", "log_wps", "mean_shift"]].copy()
    S["iso"] = S.iso.replace(ISO_FIX)
    m = S.merge(wl[["ID", "ISO639P3code"]], left_on="iso", right_on="ISO639P3code", how="inner")
    return m.merge(v, left_on="ID", right_on="Language_ID", how="inner").rename(columns={"Value": "w22A"})


ap = argparse.ArgumentParser()
ap.add_argument("counts")
ap.add_argument("--split", default="devtest")
ap.add_argument("--outdir", default="salida")
ap.add_argument("--cache", default="cache")
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
os.makedirs(a.cache, exist_ok=True)

S = ratio_table(a.counts, a.split)
g, feats = bound_index(a.cache)
feats.to_csv(f"{a.outdir}/grambank_features.csv", index=False)
GG = fetch(GLOTTO, f"{a.cache}/glottolog_languages.csv", low_memory=False)
iso2g = GG.dropna(subset=["ISO639P3code"]).drop_duplicates("ISO639P3code").set_index("ISO639P3code").ID
S["glotto"] = S.iso.replace(ISO_FIX).map(iso2g)
gi = g.set_index("Language_ID")
S["bound_share"] = S.glotto.map(gi.bound_share)
S["n_feat"] = S.glotto.map(gi.n_feat)
S["gb_family"] = S.glotto.map(gi.gb_family)
S.to_csv(f"{a.outdir}/grambank_{a.split}.csv", index=False)

d = S.dropna(subset=["bound_share"]).copy()
print(len(S), "word-valid;", len(d), "with index;", d.glotto.nunique(), "distinct grambank languages")
rng = np.random.default_rng(SEED)
rows = []


def add_row(label, x, y, boot):
    r, p = spearmanr(x, y)
    rows.append(dict(row=label, n=len(x), rho=r, p=p, lo=boot[0], hi=boot[1]))


x, y = d.bound_share.values, d.log_wps.values
add_row("index_all_scripts", x, y, boot_ci(lambda i: spearmanr(x[i], y[i])[0], len(x), rng))
la = d[d.script == "Latn"]
x, y = la.bound_share.values, la.log_wps.values
add_row("index_latin_only", x, y, boot_ci(lambda i: spearmanr(x[i], y[i])[0], len(x), rng))
dd = within_family(d)


def fw(i):
    s = within_family(d.iloc[i].reset_index(drop=True))
    return spearmanr(s.bound_share_dm, s.log_wps_dm)[0] if len(s) > 10 else np.nan


add_row(f"index_within_{dd.fam.nunique()}_families", dd.bound_share_dm.values, dd.log_wps_dm.values,
     boot_ci(fw, len(d), rng))
W = wals_22a(S, a.cache)
x, y = W.w22A.values, W.log_wps.values
add_row("wals_22A", x, y, boot_ci(lambda i: spearmanr(x[i], y[i])[0], len(x), rng))
out = pd.DataFrame(rows)
out.to_csv(f"{a.outdir}/correlations.csv", index=False)
print(out.round(4).to_string(index=False))
for label, df in (("all", d), ("latin", la)):
    r, p = spearmanr(df.bound_share, df.mean_shift)
    print(f"index vs mean shift, {label}: rho={r:.3f} p={p:.2g}")
d["q"] = pd.qcut(d.bound_share, 4, labels=False, duplicates="drop")
print(d.groupby("q").wps.median().round(3).to_dict())

rows = []
for sp in ("devtest", "dev"):
    Z = ratio_table(a.counts, sp)
    Z["glotto"] = Z.iso.replace(ISO_FIX).map(iso2g)
    for min_n in (10, 15, 20, 25):
        gz = bound_index(a.cache, min_n)[0].set_index("Language_ID")
        z = Z.assign(bound_share=Z.glotto.map(gz.bound_share)).dropna(subset=["bound_share"])
        r, p = spearmanr(z.bound_share, z.log_wps)
        rows.append(dict(split=sp, min_features=min_n, n=len(z), rho=r, p=p))
pd.DataFrame(rows).to_csv(f"{a.outdir}/sensitivity.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
