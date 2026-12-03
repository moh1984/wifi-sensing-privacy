"""Supplementary diagnostics (RF attacker only) run during manuscript preparation."""
import numpy as np, json, zlib, sys, glob, os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from scipy.stats import binomtest
from lib import feat_stats, d_keycloak2
d = np.load("../work/wiar.npz"); X, yid, yact = d["X"], d["yid"], d["yact"]
out = {}
def rf(Ftr, ytr, Fte, yte, seed):
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    p = RandomForestClassifier(400, n_jobs=2, random_state=seed).fit((Ftr-mu)/sd, ytr).predict((Fte-mu)/sd)
    return dict(acc=accuracy_score(yte, p), bal_acc=balanced_accuracy_score(yte, p), macro_f1=f1_score(yte, p, average="macro"),
                per_class_recall=[float(np.mean(p[yte==c]==c)) for c in np.unique(yte)])
A = np.abs(X).reshape(len(X), X.shape[1], -1)
F_all = feat_stats(X)
F_static = A.mean(1)                                            # time-averaged amplitude profile only (90)
Ad = A - A.mean(1, keepdims=True)
S = np.abs(np.fft.rfft(Ad, axis=1))**2; nb = S.shape[1]
F_dyn = np.concatenate([Ad.std(1), np.abs(np.diff(Ad, axis=1)).mean(1)] + [np.log(S[:, a:b].sum(1)+1e-9) for a,b in [(1,nb//8),(nb//8,nb//4),(nb//4,nb//2),(nb//2,nb)]], 1)
dups = [[104,425],[1797,1919],[1894,1940],[3933,4128]]
SEEDS = sorted(int(os.path.basename(f).split("_")[0]) for f in glob.glob("../results/*_static.json"))   # every seed with a static run
KC_SEEDS = sorted(int(os.path.basename(f).split("_")[0]) for f in glob.glob("../results/*_keycloak.json"))
for s in SEEDS:
    tr, te = train_test_split(np.arange(len(X)), test_size=0.3, stratify=yid*16+yact, random_state=s)
    r = out.setdefault(f"seed{s}", {})
    r["clean_id"] = rf(F_all[tr], yid[tr], F_all[te], yid[te], s)
    r["clean_act"] = rf(F_all[tr], yact[tr], F_all[te], yact[te], s)
    r["static_profile_id"] = rf(F_static[tr], yid[tr], F_static[te], yid[te], s)
    r["dynamics_only_id"] = rf(F_dyn[tr], yid[tr], F_dyn[te], yid[te], s)
    drop = {i for g in dups for i in g[1:]}
    tr2 = np.array([i for i in tr if i not in drop]); te2 = np.array([i for i in te if i not in drop])
    r["clean_id_dedup"] = rf(F_all[tr2], yid[tr2], F_all[te2], yid[te2], s)
    # KeyMix adaptive RF, same key derivation as run.py
    def kc(idx, part):
        rng = np.random.default_rng(zlib.crc32(f"{s}-keycloak-{part}".encode()))
        keys = rng.integers(1, 2**62, len(idx)); return d_keycloak2(X[idx], keys, sig_s=0.3, sig_d=0.3, gs=1.0)
    Ktr, Kte = feat_stats(kc(tr, "train")), feat_stats(kc(te, "test"))
    r["keycloak_adaptive_id"] = rf(Ktr, yid[tr], Kte, yid[te], s)
    r["keycloak_adaptive_act"] = rf(Ktr, yact[tr], Kte, yact[te], s)
    print(s, {k: (round(100*v["acc"],2), round(100*v["bal_acc"],2), round(100*v["macro_f1"],2)) for k, v in r.items()}, flush=True)
# cross-activity identity: train on activities 1-8, test on 9-16 (and reverse)
lo, hi = yact < 8, yact >= 8
out["cross_activity_id"] = {"train1-8_test9-16": rf(F_all[lo], yid[lo], F_all[hi], yid[hi], 0),
                            "train9-16_test1-8": rf(F_all[hi], yid[hi], F_all[lo], yid[lo], 0),
                            "static_profile_train1-8_test9-16": rf(F_static[lo], yid[lo], F_static[hi], yid[hi], 0)}
print({k: round(100*v["acc"],2) for k, v in out["cross_activity_id"].items()})
# binomial tests: KeyMix eavesdropper activity (best of 3 attacks per seed) vs uniform 1/16 and vs test-majority 79/1249
for s in KC_SEEDS:
    j = json.load(open(f"../results/{s}_keycloak.json")); a = max(j["adaptive_act"].values()); k = round(a*1249)
    out[f"binom_act_seed{s}"] = dict(correct=k, n=1249, acc=a, p_vs_uniform=binomtest(k, 1249, 1/16, alternative="greater").pvalue,
                                     p_vs_majority=binomtest(k, 1249, 79/1249, alternative="greater").pvalue)
    print(out[f"binom_act_seed{s}"])
json.dump(out, open("../results/diagnostics.json", "w"), indent=1, default=float)
