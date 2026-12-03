"""Re-run the abandoned v1 design (per-antenna keyed log-normal chaff, no spatial mixing) on the seed-0 test split,
RF attacker only, using the same key derivation as the original run. Archives the historical result."""
import numpy as np, zlib, json
from sklearn.model_selection import train_test_split
from lib import d_keycloak, Attacker
d = np.load("../work/wiar.npz"); X, yid, yact = d["X"], d["yid"], d["yact"]
tr, te = train_test_split(np.arange(len(X)), test_size=0.3, stratify=yid*16+yact, random_state=0)
def defend(idx, part):
    rng = np.random.default_rng(zlib.crc32(f"0-keycloak-{part}".encode()))
    keys = rng.integers(1, 2**62, len(idx)); return d_keycloak(X[idx], rng, keys=keys, spatial=True, shaped=True)
Htr, Hte = defend(tr, "train"), defend(te, "test")
r = {"rf_adaptive_id": Attacker("WiWho-RF", 10, seed=0).fit(Htr, yid[tr]).acc(Hte, yid[te]),
     "rf_adaptive_act": Attacker("WiWho-RF", 16, seed=0).fit(Htr, yact[tr]).acc(Hte, yact[te])}
print(r); json.dump(r, open("../results/v1_design_seed0_rf.json", "w"), indent=1)
