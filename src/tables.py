"""Aggregate results/*.json into tables (markdown + json) across available seeds."""
import json, glob, sys, os, numpy as np
R = sys.argv[1]
runs = {}
for f in glob.glob(os.path.join(R, "*_*.json")):
    j = json.load(open(f))
    if "job" in j and "seed" in j: runs.setdefault(j["job"], []).append(j)
seeds = sorted({j["seed"] for v in runs.values() for j in v})
ATT = ["WiWho-RF", "LSTM", "CNN", "BFId", "Ratio-CNN"]
NAMES = {"none": "No defence", "csi_rand": "CSI randomisation", "irshield": "IRShield",
         "beamdancer": "BeamDancer Rand50", "dp_noise": "Gaussian noise, 10 dB", "dp_noise0": "Gaussian noise, 0 dB",
         "adv_pert": "Adversarial perturbation", "keycloak": "KeyMix (σ = 0.3)", "keycloak_strong": "KeyMix (σ = 0.5)",
         "keycloak_nospatial": "Ablation: no spatial mixing", "keycloak_white": "Ablation: temporally white"}
def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals: return None
    return (float(np.mean(vals)), float(np.std(vals)) if len(vals) > 1 else 0.0, len(vals))
def fmt(x, pct=True):
    if x is None: return "–"
    m, s, n = x; m, s = (100 * m, 100 * s) if pct else (m, s)
    return f"{m:.1f}" + (f" ± {s:.1f}" if n > 1 else "")
out = {"seeds": seeds}
st = runs.get("static", [])
# Table 1: related-work attacks (static attacker) x defenses
T1 = {}
for dname in NAMES:
    row = {a: ms([r["static_id"][a][dname] for r in st if dname in r["static_id"][a]]) for a in ATT}
    row["act_best"] = ms([max(r["static_act"][a][dname] for a in r["static_act"]) for r in st if dname in r["static_act"]["CNN"]])
    T1[dname] = row
# Table 2: adaptive attacks
T2 = {}
for dname in NAMES:
    rs = runs.get(dname, [])
    if dname == "none":   # adaptive == static on clean data
        T2[dname] = {a: T1["none"][a] for a in ATT}
        T2[dname]["max"] = ms([max(r["static_id"][a]["none"] for a in ATT) for r in st])
        T2[dname]["act"] = ms([max(r["adaptive_act"].values()) for r in rs]) if rs else T1["none"]["act_best"]
    else:
        T2[dname] = {a: ms([r["adaptive_id"][a] for r in rs]) for a in ATT}
        T2[dname]["max"] = ms([max(r["adaptive_id"].values()) for r in rs])
        T2[dname]["act"] = ms([max(r["adaptive_act"].values()) for r in rs])
    T2[dname]["comm"] = ms([r["comm_cost"] for r in rs]) if rs else ms([r["comm_cost"][dname] for r in st])
    # consented receiver: keyed defences invert; others see the same thing as the eavesdropper
    if dname in ("keycloak", "keycloak_strong", "none") and rs and "auth_act" in rs[0]:
        T2[dname]["auth"] = ms([max(r["auth_act"].values()) for r in rs])
        T2[dname]["insider"] = ms([r["insider_id_rawcsi"] for r in rs])
    else:
        T2[dname]["auth"] = T2[dname]["act"]; T2[dname]["insider"] = T2[dname]["max"]
PL = {}
for r in runs.get("keycloak", []):
    for k, v in r.get("pl", {}).items(): PL.setdefault(k, []).append(v)
PL = {k: {"act": ms([x["act"] for x in v]), "insider_id": ms([x["insider_id"] for x in v])} for k, v in PL.items()}
out.update(T1=T1, T2=T2, PL=PL)
json.dump(out, open(os.path.join(R, "tables.json"), "w"), indent=1)
L = [f"Seeds: {seeds}\n", "Article Table 6 – static attacker: identity accuracy (%) of attacks trained on clean CSI, tested on defended CSI",
     "| Defence | " + " | ".join(ATT) + " | Activity (best) |", "|---" * (len(ATT) + 2) + "|"]
for d, row in T1.items():
    L.append(f"| {NAMES[d]} | " + " | ".join(fmt(row[a]) for a in ATT) + f" | {fmt(row['act_best'])} |")
L += ["", "Article Table 7 (and Table 8 consent columns) – adaptive attacker retrained on defended data (%). 'No defence' activity/insider here come from the separate seed-0 adaptive 'none' job; the article reports the two-seed static values (see Table 7 footnote).",
      "| Defence | " + " | ".join(ATT) + " | ID max ↓ | Eaves. activity ↓ | Consented utility ↑ | Insider ID ↓ | Capacity cost ↓ |", "|---" * (len(ATT) + 6) + "|"]
for d, row in T2.items():
    L.append(f"| {NAMES[d]} | " + " | ".join(fmt(row[a]) for a in ATT) + f" | {fmt(row['max'])} | {fmt(row['act'])} | {fmt(row['auth'])} | {fmt(row['insider'])} | {fmt(row['comm'], False)} |")
L += ["", "Article Table 8 – purpose-limited encoder (KeyMix consented-app release):"] + [f"  {k}: act={fmt(v['act'])} insider_id={fmt(v['insider_id'])}" for k, v in PL.items()]
open(os.path.join(R, "tables.md"), "w").write("\n".join(L)); print("\n".join(L))
