Seeds: [0, 1, 2, 3, 4]

Article Table 6 – static attacker: identity accuracy (%) of attacks trained on clean CSI, tested on defended CSI
| Defence | WiWho-RF | LSTM | CNN | BFId | Ratio-CNN | Activity (best) |
|---|---|---|---|---|---|---|
| No defence | 98.8 ± 0.1 | 98.5 ± 0.5 | 99.6 ± 0.1 | 98.8 ± 0.2 | 98.9 ± 0.2 | 91.1 ± 0.4 |
| CSI randomisation | 48.9 ± 1.5 | 96.1 ± 0.6 | 42.8 ± 9.1 | 98.8 ± 0.2 | 98.9 ± 0.2 | 79.1 ± 1.1 |
| IRShield | 16.8 ± 2.5 | 52.3 ± 3.1 | 11.5 ± 0.0 | 50.7 ± 3.4 | 18.0 ± 3.6 | 15.9 ± 0.8 |
| BeamDancer Rand50 | 72.2 ± 2.2 | 96.3 ± 0.8 | 36.1 ± 8.0 | 95.3 ± 0.5 | 32.7 ± 5.8 | 56.9 ± 4.7 |
| Gaussian noise, 10 dB | 89.6 ± 0.3 | 98.2 ± 0.5 | 69.6 ± 25.5 | 98.3 ± 0.4 | 79.6 ± 4.1 | 70.9 ± 1.2 |
| Gaussian noise, 0 dB | 16.4 ± 2.3 | 51.5 ± 2.8 | 11.5 ± 0.0 | 61.8 ± 5.4 | 16.5 ± 5.6 | 20.0 ± 0.6 |
| Adversarial perturbation | 83.1 ± 4.2 | 80.0 ± 2.3 | 2.5 ± 2.1 | 96.9 ± 0.5 | 29.1 ± 4.6 | 74.3 ± 1.8 |
| KeyMix (σ = 0.3) | 12.2 ± 0.3 | 20.8 ± 1.0 | 12.5 ± 0.3 | 12.1 ± 0.4 | 12.8 ± 3.1 | 8.7 ± 0.7 |
| KeyMix (σ = 0.5) | 12.1 ± 0.5 | 16.6 ± 1.0 | 12.5 ± 0.7 | 12.4 ± 0.6 | 13.1 ± 3.3 | 8.2 ± 0.6 |
| Ablation: no spatial mixing | 72.0 ± 0.7 | 78.1 ± 1.5 | 36.9 ± 12.9 | 98.8 ± 0.2 | 98.9 ± 0.2 | 79.1 ± 1.1 |
| Ablation: temporally white | 11.3 ± 0.3 | 21.4 ± 0.8 | 12.6 ± 0.4 | 12.1 ± 0.3 | 12.2 ± 2.8 | 9.2 ± 0.7 |

Article Table 7 (and Table 8 consent columns) – adaptive attacker retrained on defended data (%). 'No defence' activity/insider here come from the separate seed-0 adaptive 'none' job; the article reports the two-seed static values (see Table 7 footnote).
| Defence | WiWho-RF | LSTM | CNN | BFId | Ratio-CNN | ID max ↓ | Eaves. activity ↓ | Consented utility ↑ | Insider ID ↓ | Capacity cost ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| No defence | 98.8 ± 0.1 | 98.5 ± 0.5 | 99.6 ± 0.1 | 98.8 ± 0.2 | 98.9 ± 0.2 | 99.6 ± 0.1 | 91.2 | 91.2 | 98.7 | 0.0 |
| CSI randomisation | 97.9 ± 0.3 | 97.8 ± 0.5 | 98.8 ± 0.3 | 98.8 ± 0.1 | 99.0 ± 0.2 | 99.1 ± 0.1 | 84.3 ± 0.8 | 84.3 ± 0.8 | 99.1 ± 0.1 | 4.4 ± 0.0 |
| IRShield | 92.9 ± 0.3 | 95.0 ± 0.9 | 96.0 ± 0.4 | 95.5 ± 0.7 | 92.2 ± 0.5 | 96.3 ± 0.4 | 54.2 ± 0.8 | 54.2 ± 0.8 | 96.3 ± 0.4 | 0.1 ± 0.0 |
| BeamDancer Rand50 | 98.3 ± 0.3 | 98.2 ± 0.4 | 98.8 ± 0.0 | 97.9 ± 0.3 | 97.2 ± 0.5 | 98.8 ± 0.0 | 88.5 ± 0.7 | 88.5 ± 0.7 | 98.8 ± 0.0 | 6.5 ± 0.0 |
| Gaussian noise, 10 dB | 98.4 ± 0.2 | 98.6 ± 0.0 | 99.1 ± 0.2 | 98.8 ± 0.0 | 98.0 ± 0.4 | 99.1 ± 0.2 | 89.1 ± 0.7 | 89.1 ± 0.7 | 99.1 ± 0.2 | 52.2 ± 0.0 |
| Gaussian noise, 0 dB | 96.2 ± 0.3 | 96.9 ± 0.6 | 96.9 ± 0.3 | 94.4 ± 0.3 | 93.9 ± 0.0 | 97.1 ± 0.4 | 70.7 ± 0.0 | 70.7 ± 0.0 | 97.1 ± 0.4 | 85.3 ± 0.0 |
| Adversarial perturbation | 100.0 ± 0.0 | 99.9 ± 0.1 | 100.0 ± 0.0 | 99.9 ± 0.0 | 99.9 ± 0.1 | 100.0 ± 0.0 | 89.3 ± 0.2 | 89.3 ± 0.2 | 100.0 ± 0.0 | 50.8 ± 0.1 |
| KeyMix (σ = 0.3) | 54.7 ± 0.9 | 63.7 ± 1.0 | 77.7 ± 0.7 | 16.7 ± 0.7 | 30.1 ± 1.1 | 77.7 ± 0.7 | 13.6 ± 1.0 | 91.1 ± 0.4 | 98.9 ± 0.1 | 6.5 ± 0.0 |
| KeyMix (σ = 0.5) | 44.5 ± 0.5 | 48.8 ± 1.6 | 73.9 ± 1.1 | 17.0 ± 1.2 | 29.3 ± 1.1 | 73.9 ± 1.1 | 10.7 ± 0.8 | 91.1 ± 0.4 | 98.9 ± 0.1 | 17.4 ± 0.0 |
| Ablation: no spatial mixing | 93.2 ± 0.8 | 95.6 ± 1.4 | 98.0 ± 0.4 | 98.8 ± 0.0 | 99.0 ± 0.2 | 99.1 ± 0.2 | 79.3 ± 1.1 | 79.3 ± 1.1 | 99.1 ± 0.2 | 7.2 ± 0.0 |
| Ablation: temporally white | 46.8 ± 0.2 | 64.7 ± 0.8 | 74.3 ± 0.4 | 12.5 ± 0.4 | 25.6 ± 0.5 | 74.3 ± 0.4 | 13.3 ± 0.2 | 13.3 ± 0.2 | 74.3 ± 0.4 | 6.5 ± 0.0 |

Article Table 8 – purpose-limited encoder (KeyMix consented-app release):
  lam0.0_n0.0: act=82.8 ± 0.7 insider_id=80.3 ± 0.3
  lam1.0_n0.3: act=78.6 ± 1.3 insider_id=26.5 ± 1.8
  lam3.0_n0.5: act=60.4 ± 21.1 insider_id=21.6 ± 3.0