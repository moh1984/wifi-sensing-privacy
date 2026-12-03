import numpy as np, time
from lib import *
from sklearn.model_selection import train_test_split
d = np.load("../work/wiar.npz"); X, yid, yact = d["X"], d["yid"], d["yact"]
tr, _ = train_test_split(np.arange(len(X)), test_size=0.3, stratify=yid * 16 + yact, random_state=0)   # test split untouched
a, b = train_test_split(tr, test_size=0.3, stratify=yid[tr] * 16 + yact[tr], random_state=1)          # validation inside train
rng = np.random.default_rng(7)
t = time.time(); _ = d_keycloak2(X[:20], rng.integers(1, 2**62, 20)); print("v2 speed per sample", (time.time() - t) / 20)
V = {"E_static_g0.5":       lambda H, k: d_keycloak2(H, k, sig_s=0.5, sig_d=0.0),
     "F_g0.5_fine":         lambda H, k: d_keycloak2(H, k, gs=1.0),
     "G_g0.3_fine":         lambda H, k: d_keycloak2(H, k, sig_s=0.3, sig_d=0.3, gs=1.0)}
for n, f in V.items():
    Ha, Hb = f(X[a], rng.integers(1, 2**62, len(a))), f(X[b], rng.integers(1, 2**62, len(b)))
    r = dict(comm=comm_cost(X[b], Hb, "mult"), rf_id=Attacker("WiWho-RF", 10).fit(Ha, yid[a]).acc(Hb, yid[b]),
             rf_act=Attacker("WiWho-RF", 16).fit(Ha, yact[a]).acc(Hb, yact[b]))
    print(n, {k: round(v, 3) for k, v in r.items()}, flush=True)
