"""Parse WiAR Intel-5300 CSI -> complex tensor [N, T, 30 subcarriers, 3 antennas] + labels."""
import os, re, glob, sys, numpy as np, csiread
from scipy.signal import resample
root, out = sys.argv[1], sys.argv[2]
T = 128
vmap = {"volunteer_a_all_data":"A","volunteer_b_all_data":"B","volunteer_c_all_data":"C","volunteerD_1":"D","volunteerD_2":"D",
        "volunteerE_1":"E","volunteerE_2":"E","volunteer_f_all_data":"F","volunteer_7":"7","volunteer_8":"8","volunteer_9":"9","volunteer_10":"10"}
persons = sorted(set(vmap.values()), key=lambda s:(len(s),s))
X, yid, yact, lens = [], [], [], []
skipped = 0
for d, p in vmap.items():
    for f in glob.glob(os.path.join(root, d, "**", "csi_a*"), recursive=True):
        m = re.search(r"csi_a(\d+)_(\d+)", os.path.basename(f))
        if not m: continue
        try:
            c = csiread.Intel(f, nrxnum=3, ntxnum=2, if_report=False); c.read()
            H = c.csi[:, :, :, 0]                      # [n,30,3], first TX stream
            ok = (c.Nrx == 3)
            H = H[ok]
        except Exception as e:
            skipped += 1; continue
        if len(H) < 60: skipped += 1; continue
        H = H / (np.linalg.norm(H.reshape(len(H), -1), axis=1)[:, None, None] + 1e-9)   # per-packet AGC normalisation
        ref = np.angle(H[:, :, 0].sum(1))                                                # remove common (CFO) phase
        H = H * np.exp(-1j * ref)[:, None, None]
        Hr = resample(H.real, T, axis=0) + 1j * resample(H.imag, T, axis=0)
        X.append(Hr.astype(np.complex64)); yid.append(persons.index(p)); yact.append(int(m.group(1)) - 1); lens.append(len(H))
X = np.stack(X); yid = np.array(yid); yact = np.array(yact)
np.savez_compressed(out, X=X, yid=yid, yact=yact, lens=np.array(lens), persons=np.array(persons))
print("samples", X.shape, "skipped", skipped, "len median", np.median(lens))
import collections
print("per person", collections.Counter(yid.tolist())); print("per activity", sorted(collections.Counter(yact.tolist()).items()))
