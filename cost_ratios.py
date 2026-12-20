import argparse, gzip, json, os
import numpy as np, pandas as pd
from scipy.stats import kendalltau, spearmanr

NO_SPACE_SCRIPTS = {"Hans", "Hant", "Hani", "Jpan", "Hira", "Kana", "Thai", "Laoo", "Khmr", "Mymr", "Tibt"}
TIER_EDGES = [1.5, 2, 3, 5]
EN = "eng_Latn"


def tier_of(x):
    return np.digitize(x, TIER_EDGES)


def matrices(sd, tok):
    st, cnt = sd["text_stats"], sd["tokens"][tok]
    ids_en = st[EN]["ids"]
    keep, T, W, C, B, dropped = [], [], [], [], [], []
    for lang, c in cnt.items():
        s = st[lang]
        if s["ids"] != ids_en:
            dropped.append((lang, len(s["ids"])))
            continue
        keep.append(lang); T.append(c); W.append(s["words"]); C.append(s["chars"]); B.append(s["bytes"])
    return keep, np.array(T, float), np.array(W, float), np.array(C, float), np.array(B, float), dropped


def ratios(T, W, C, B, ie, w=None):
    if w is None:
        w = np.ones(T.shape[1])
    St, Sw, Sc, Sb = T @ w, W @ w, C @ w, B @ w
    return (St / St[ie], (St / Sw) / (St[ie] / Sw[ie]),
            (St / Sc) / (St[ie] / Sc[ie]), (St / Sb) / (St[ie] / Sb[ie]))


ap = argparse.ArgumentParser()
ap.add_argument("counts")
ap.add_argument("--outdir", default="salida")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
rng = np.random.default_rng(a.seed)

with gzip.open(a.counts, "rt", encoding="utf-8") as fh:
    data = json.load(fh)
long_rows, stability, latin, notes = [], [], [], []

for split, sd in data["splits"].items():
    for tok in sd["tokens"]:
        keep, T, W, C, B, dropped = matrices(sd, tok)
        if dropped:
            notes.append(f"[{split}/{tok}] excluded, ids differ from English: {dropped}")
        if EN not in keep:
            notes.append(f"[{split}/{tok}] no English text"); continue
        ie = keep.index(EN)
        n = T.shape[1]
        script = np.array([k.split("_")[1] for k in keep])
        valid = ~np.isin(script, list(NO_SPACE_SCRIPTS))
        sent, word, char, byte = ratios(T, W, C, B, ie)

        weights = rng.multinomial(n, np.full(n, 1.0 / n), size=a.boot).T.astype(float)
        bs, bw, _, _ = ratios(T, W, C, B, ie, weights)
        ic = lambda M: (np.percentile(M, 2.5, axis=1), np.percentile(M, 97.5, axis=1))
        (s_lo, s_hi), (w_lo, w_hi) = ic(bs), ic(bw)

        for i, lang in enumerate(keep):
            long_rows.append(dict(split=split, tokenizer=tok, lang=lang, iso=lang.split("_")[0], script=script[i],
                              n_sent=n, word_valid=bool(valid[i]),
                              r_sent=sent[i], r_sent_lo=s_lo[i], r_sent_hi=s_hi[i],
                              r_word=word[i], r_word_lo=w_lo[i], r_word_hi=w_hi[i],
                              r_char=char[i], r_byte=byte[i]))

        m = valid.copy(); m[ie] = False
        if m.sum() >= 5:
            k = kendalltau(word[m], sent[m])[0]
            kb = np.array([kendalltau(bw[m, j], bs[m, j])[0] for j in range(a.boot)])
            changed = int((tier_of(word[m]) != tier_of(sent[m])).sum())
            stability.append(dict(split=split, tokenizer=tok, set="word_valid_excl_eng", n_lang=int(m.sum()),
                              spearman=spearmanr(word[m], sent[m])[0], kendall=k,
                              kendall_lo=np.nanpercentile(kb, 2.5), kendall_hi=np.nanpercentile(kb, 97.5),
                              tier_changed=changed, tier_changed_pct=100 * changed / m.sum()))

        lat = (script == "Latn"); lat[ie] = False
        for iso in ("quy", "ayr"):
            idx = [i for i, k in enumerate(keep) if k.startswith(iso + "_")]
            if not idx:
                notes.append(f"[{split}/{tok}] {iso} not found"); continue
            i = idx[0]
            rec = dict(split=split, tokenizer=tok, lang=keep[i], n_latin_group=int(lat.sum()))
            for met, vec in (("r_word", word), ("r_sent", sent)):
                rec[f"{met}_value"] = vec[i]
                rec[f"{met}_n_latin_above"] = int((vec[lat] > vec[i]).sum())
                mask = valid.copy() if met == "r_word" else np.ones(len(keep), bool)
                mask[ie] = False
                rec[f"{met}_n_all_above"] = int((vec[mask] > vec[i]).sum())
                rec[f"{met}_n_all"] = int(mask.sum())
            latin.append(rec)

pd.DataFrame(long_rows).to_csv(f"{a.outdir}/ratios_long.csv", index=False)
st = pd.DataFrame(stability); st.to_csv(f"{a.outdir}/rank_stability.csv", index=False)
lt = pd.DataFrame(latin); lt.to_csv(f"{a.outdir}/latin_ranks.csv", index=False)
with open(f"{a.outdir}/summary.txt", "w") as fh:
    fh.write(json.dumps(data["meta"], indent=1) + "\n\n")
    fh.write(st.round(3).to_string(index=False) + "\n\n")
    fh.write(lt.round(3).to_string(index=False) + "\n\n" + "\n".join(notes) + "\n")
