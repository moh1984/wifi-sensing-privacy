"""One job = (seed, defense). Writes results/<seed>_<defense>.json. Job 'static' trains clean attackers & tests on every defense."""
import sys, json, os, time, zlib, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from lib import *

data, outdir, seed, job = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
EP = 25
d = np.load(data); X, yid, yact = d["X"], d["yid"], d["yact"]
tr, te = train_test_split(np.arange(len(X)), test_size=0.3, stratify=yid * 16 + yact, random_state=seed)
NID, NACT = 10, 16
DEFS = ["none", "csi_rand", "irshield", "beamdancer", "dp_noise", "dp_noise0", "adv_pert", "keycloak", "keycloak_strong", "keycloak_nospatial", "keycloak_white"]
COMM = {"none": "mult", "csi_rand": "mult", "irshield": "mult", "beamdancer": "beam", "dp_noise": "additive", "dp_noise0": "additive", "adv_pert": "additive",
        "keycloak": "mult", "keycloak_strong": "mult", "keycloak_nospatial": "mult", "keycloak_white": "mult"}
_adv = {}
KC_BASE = dict(sig_s=0.3, sig_d=0.3, gs=1.0)
KC_PARAMS = {"keycloak": KC_BASE, "keycloak_strong": dict(sig_s=0.5, sig_d=0.5, gs=1.0),
             "keycloak_nospatial": dict(KC_BASE, spatial=False), "keycloak_white": dict(KC_BASE, shaped=False)}

def defend(name, idx, part):
    """part='test' -> defender's real deployment draw; part='train' -> attacker's own emulation (independent randomness/keys)."""
    rng = np.random.default_rng(zlib.crc32(f"{seed}-{name}-{part}".encode()))
    H = X[idx]
    if name.startswith("keycloak"):
        keys = rng.integers(1, 2 ** 62, len(idx))
        kw = dict(KC_PARAMS[name])
        return d_keycloak2(H, keys, **kw), keys, kw
    if name == "adv_pert":
        if "m" not in _adv: _adv["m"] = AdvPert(X[tr], yid[tr], seed=seed)
        return _adv["m"](H, rng, yid=yid[idx]), None, None
    return {"none": d_none, "csi_rand": d_csi_rand, "irshield": d_irshield, "beamdancer": d_beamdancer, "dp_noise": lambda H, r: d_dp_noise(H, r, snr_db=10.0),
            "dp_noise0": lambda H, r: d_dp_noise(H, r, snr_db=0.0)}[name](H, rng), None, None

res = {"seed": seed, "job": job}
t0 = time.time()
os.makedirs(outdir, exist_ok=True)
if job == "static":
    tests = {n: defend(n, te, "test")[0] for n in DEFS}
    res["static_id"], res["static_act"] = {}, {}
    for a in ATTACKS:
        m = Attacker(a, NID, seed=seed, epochs=EP).fit(X[tr], yid[tr])
        res["static_id"][a] = {n: m.acc(tests[n], yid[te]) for n in DEFS}; print(a, res["static_id"][a], flush=True)
    for a in ["WiWho-RF", "CNN", "BFId"]:
        m = Attacker(a, NACT, seed=seed, epochs=EP).fit(X[tr], yact[tr])
        res["static_act"][a] = {n: m.acc(tests[n], yact[te]) for n in DEFS}; print(a, res["static_act"][a], flush=True)
    res["comm_cost"] = {n: comm_cost(X[te], tests[n], COMM[n]) for n in DEFS}
else:
    Htr, ktr, kw = defend(job, tr, "train"); Hte, kte, kw = defend(job, te, "test")
    res["comm_cost"] = comm_cost(X[te], Hte, COMM[job])
    # (1) adaptive eavesdropper, identity: retrained on its own emulation of the defence (Kerckhoffs: knows algorithm, not key)
    res["adaptive_id"] = {a: Attacker(a, NID, seed=seed, epochs=EP).fit(Htr, yid[tr]).acc(Hte, yid[te]) for a in ATTACKS}
    print("adaptive_id", res["adaptive_id"], flush=True)
    # (2) adaptive eavesdropper, activity (unconsented activity inference)
    res["adaptive_act"] = {a: Attacker(a, NACT, seed=seed, epochs=EP).fit(Htr, yact[tr]).acc(Hte, yact[te]) for a in ["WiWho-RF", "CNN", "BFId"]}
    print("adaptive_act", res["adaptive_act"], flush=True)
    # (3) consented receiver utility. Non-keyed defences: it sees exactly what the eavesdropper sees -> same as (2).
    if job in ("keycloak", "keycloak_strong", "none"):
        if job.startswith("keycloak"):   # authorised receiver regenerates K from the session key and divides it out
            Atr = X[tr]          # its own (consented) training captures are de-chaffed with the key, i.e. clean
            Ate = d_keycloak2(Hte, kte, inverse=True, **kw)
            res["inversion_err"] = float(np.abs(Ate - X[te]).max())
        else:
            Atr, Ate = X[tr], X[te]
        res["auth_act"] = {a: Attacker(a, NACT, seed=seed, epochs=EP).fit(Atr, yact[tr]).acc(Ate, yact[te]) for a in ["WiWho-RF", "CNN", "BFId"]}
        res["insider_id_rawcsi"] = max(Attacker(a, NID, seed=seed, epochs=EP).fit(Atr, yid[tr]).acc(Ate, yid[te]) for a in ["WiWho-RF", "BFId"])
        if job == "keycloak":
            # (4) purpose-limited release: consented app only receives a privacy-adversarial activity embedding
            Ftr, Fte = feat_amp(Atr), feat_amp(Ate); mu, sd = Ftr.mean((0, 1), keepdims=True), Ftr.std((0, 1), keepdims=True) + 1e-6
            Ftr, Fte = ((Ftr - mu) / sd).astype(np.float32), ((Fte - mu) / sd).astype(np.float32)
            for lam, noise in [(0.0, 0.0), (1.0, 0.3), (3.0, 0.5)]:
                pl = train_pl(Ftr, yact[tr], yid[tr], lam=lam, noise=noise, epochs=40, seed=seed); pl.eval()
                with torch.no_grad():
                    Ztr = pl.embed(torch.tensor(Ftr), noise).numpy(); Zte = pl.embed(torch.tensor(Fte), noise).numpy()
                    act = float((pl.act(torch.tensor(Zte)).argmax(1).numpy() == yact[te]).mean())
                ins = max(MLPClassifier((256, 256), max_iter=600, random_state=seed).fit(Ztr, yid[tr]).score(Zte, yid[te]),
                          KNeighborsClassifier(5).fit(Ztr, yid[tr]).score(Zte, yid[te]),
                          RandomForestClassifier(300, n_jobs=2, random_state=seed).fit(Ztr, yid[tr]).score(Zte, yid[te]))
                res.setdefault("pl", {})[f"lam{lam}_n{noise}"] = {"act": act, "insider_id": float(ins)}
                print("PL", lam, noise, act, ins, flush=True)
res["time_s"] = time.time() - t0
json.dump(res, open(os.path.join(outdir, f"{seed}_{job}.json"), "w"), indent=1)
print("done", job, res["time_s"])
