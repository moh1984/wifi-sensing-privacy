# Identity Leakage in Wi-Fi Sensing Under Adaptive Attackers

Code, per-run results and figures for the article:

> M. Baklizi, M. Alkhazaleh, M. Alzghoul, L. Al Sardy, "Identity Leakage in Wi-Fi Sensing Under Adaptive Attackers: An Offline Evaluation of Channel Obfuscation, Keyed Spatial Mixing, and Purpose-Limited Representations," submitted, 2026.

The study evaluates identity and activity inference from Wi-Fi channel state information (CSI) and emulated beamforming feedback on the public WiAR dataset. Five literature-inspired attacks are tested against six channel-domain approximations of published defences, under **static** attackers (trained on clean CSI) and **adaptive** attackers (retrained on defended CSI). The study also evaluates **KeyMix**, a keyed unitary spatial mixing with a scalar gain that a key holder can invert exactly, and a **purpose-limited embedding** that releases activity information to an application.

> **Scope.** All defences, including KeyMix, are offline channel-domain emulations on recorded CSI. Nothing here is a deployed system or an IEEE 802.11bf-compliant implementation. The key schedule uses NumPy pseudorandom generators and is **not** cryptographic.

## Main results (accuracy %, mean ± population SD over seeds 0–4; two seeds for the Gaussian-noise, adversarial-perturbation and ablation rows)

| Configuration | Eavesdropper identity (best adaptive attack) | Eavesdropper activity | Consented activity | Insider identity | Capacity-proxy cost |
|---|---|---|---|---|---|
| No defence | 99.6 ± 0.1 | 91.1 ± 0.4 | 91.1 ± 0.4 | 99.6 ± 0.1 | 0.0 |
| Emulated published defences | 96.3 – 100.0 | 54.2 – 89.3 | same as eavesdropper | 96.3 – 100.0 | 0.1 – 85.3 |
| KeyMix (σ = 0.3) + purpose-limited embedding | 77.7 ± 0.7 | 13.6 ± 1.0 | 78.6 ± 1.3 | 26.5 ± 1.8 | 6.5 |

Baselines: identity majority class 11.6% (uniform 10%); activity majority class 6.3% (uniform 6.25%). The complete tables are in `results/tables.md` and in the article.

## Repository layout

```
src/
  extract.py        unpack the WiAR .rar archives
  prep.py           parse Intel 5300 CSI -> work/wiar.npz (4,161 x 128 frames x 30 subcarriers x 3 antennas)
  lib.py            BFI emulation, attacks, defences, KeyMix, purpose-limited encoder, capacity proxy
  run.py            one experiment job: python run.py DATA OUTDIR SEED JOB
  tables.py         aggregate results/*.json -> results/tables.{md,json}
  diagnostics.py    Random Forest diagnostics: balanced accuracy, macro-F1, confound probes, binomial tests
  figures.py        Figures 2 and 3 from the result files
  fig1.py           Figure 1 (conceptual system model)
  pilot.py, pilot2.py   design pilots on a validation split carved from the training data
  v1_reproduce.py   re-runs the abandoned first design (disclosed in the article, Sec. 5.4)
scripts/
  run_all.sh        end-to-end reproduction
  run_seed.sh       resumable runner for one seed
results/            per-job JSON, logs, tables, diagnostics, pilot outputs
figures/            Figures 1-3 (300 dpi)
paper/              manuscript (DOCX, PDF)
```

## Requirements

Python ≥ 3.10, with `pip install -r requirements.txt`. A GPU is not needed. The reference runs used PyTorch 2.15 (CPU), scikit-learn and csiread 1.4.1 on 2 CPU cores.

## Reproducing

```bash
git clone https://github.com/moh1984/wifi-sensing-privacy.git
cd wifi-sensing-privacy
pip install -r requirements.txt
bash scripts/run_all.sh          # downloads WiAR, runs everything; about 1–1.5 h per seed for the main configurations on 2 cores
```

Steps can also be run individually:

```bash
git clone --depth 1 https://github.com/linteresa/WiAR data/wiar
python src/extract.py data/wiar/data data/wiar_raw
python src/prep.py data/wiar_raw work/wiar.npz
bash scripts/run_seed.sh 0 static none keycloak            # any subset of jobs
cd src && python tables.py ../results
```

Jobs: `static` (clean-trained attackers tested on every defence), `none`, `csi_rand`, `irshield`, `beamdancer`, `dp_noise` (10 dB), `dp_noise0` (0 dB), `adv_pert`, `keycloak`, `keycloak_strong`, `keycloak_nospatial`, `keycloak_white`. The `keycloak` job also trains the purpose-limited encoder at three operating points.

> **Naming.** The method is called **KeyMix** in the article. Job names, result files and functions keep the historical identifier `keycloak` (`keycloak`, `keycloak_strong`, `keycloak_nospatial`, `keycloak_white`, `d_keycloak2`) because `run.py` derives the key seeds from the job name; renaming them would change every key and break exact reproduction.

### Where each result comes from

| Article item | Produced by | Result file(s) |
|---|---|---|
| Table 2 (dataset accounting) | `prep.py` | `results/prep_log.txt` |
| Table 5 (clean + diagnostics) | `run.py static`, `diagnostics.py` | `*_static.json`, `diagnostics.json` |
| Table 6 (static attacker) | `run.py static` | `*_static.json` |
| Table 7, Fig. 2 (adaptive attacker) | `run.py <defence>`, `figures.py` | `<seed>_<defence>.json` (the *No defence* row uses the two-seed static results; `tables.md` also lists the separate seed-0 adaptive `none` job, 91.2 / 98.7) |
| Table 8 (consent and insider) | `run.py keycloak` | `*_keycloak.json` (`auth_act`, `insider_id_rawcsi`, `pl`) |
| Fig. 1 (system model) | `fig1.py` | – |
| Fig. 3 (per-attack KeyMix) | `figures.py` | `*_static.json`, `*_keycloak.json` |
| Sec. 5.4 (design history) | `v1_reproduce.py`, `pilot*.py` | `v1_design_seed0_rf.json`, `pilot*_validation.txt` |

## Reproducibility notes

- Seeds set the train/test split, model initialisation and defence randomness jointly.
- Seeds 0 and 1 were run first; seeds 2–4 and the seed-1 runs of `dp_noise`, `dp_noise0`, `adv_pert`, `keycloak_nospatial` and `keycloak_white` were added during revision (PyTorch 2.15.0 CPU, scikit-learn 1.9.1, NumPy 2.5.3, csiread 1.4.1, Python 3.13). Random Forest results for seeds 0 and 1 reproduced exactly in that environment (`results/diagnostics.json`).
- Random Forest results reproduce exactly. CNN, LSTM and BFI-model training on CPU is **not bit-reproducible**; differences of about 1–3 points were observed between identical runs.
- Reported SD is the population SD (`ddof = 0`); with two seeds this equals half the difference between them.
- "Best attack" is the mean over seeds of the per-seed maximum over attacks.
- The WiAR data contain four byte-identical recording pairs. They are kept in the main runs; removing them changes Random Forest identity accuracy by at most 0.3 points (`diagnostics.json`).

## Data

WiAR is **not redistributed** here. It is downloaded from its public repository (https://github.com/linteresa/WiAR); please cite: L. Guo et al., "WiAR: A public dataset for WiFi-based activity recognition," *IEEE Access*, vol. 7, 2019, doi:10.1109/ACCESS.2019.2947024.

## Citation

See `CITATION.cff`. Bibliographic details will be updated after publication.

## License

MIT. See `LICENSE`.

## Contact

Mahmoud Baklizi, University of Petra (mbaklizi@uop.edu.jo)
