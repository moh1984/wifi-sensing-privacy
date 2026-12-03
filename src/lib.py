"""Attacks, defenses and the proposed consent-aware obfuscation for 802.11bf-style Wi-Fi sensing privacy.
Channel tensor convention: H complex [N, T, F=30, A=3]  (frames x subcarriers x spatial streams)."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from scipy.stats import skew, kurtosis
from sklearn.ensemble import RandomForestClassifier

torch.set_num_threads(2)
DEV = "cpu"

# ----------------------------------------------------------------------------------------------
# 802.11ac/ax compressed beamforming feedback (BFI) for Nt=3, Nss=1  -> angles phi11, phi21, psi21, psi31
# ----------------------------------------------------------------------------------------------
def bfi_angles(H, bpsi=7, bphi=9, quantize=True):
    v = np.conj(H)                                   # beamformee DL channel is 1x3; right singular vector = h^H/|h|
    v = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
    v = v * np.exp(-1j * np.angle(v[..., 2:3]))      # last row real, non-negative
    phi11 = np.mod(np.angle(v[..., 0]), 2 * np.pi); phi21 = np.mod(np.angle(v[..., 1]), 2 * np.pi)
    r = np.abs(v)
    psi21 = np.arctan2(r[..., 1], r[..., 0])                       # in [0, pi/2]
    psi31 = np.arctan2(r[..., 2], np.sqrt(r[..., 0] ** 2 + r[..., 1] ** 2))
    if quantize:
        qphi = lambda a: (np.floor(a / (2 * np.pi / 2 ** bphi)) + 0.5) * (2 * np.pi / 2 ** bphi)
        qpsi = lambda a: (np.clip(np.floor(a / (np.pi / 2 / 2 ** bpsi)), 0, 2 ** bpsi - 1) + 0.5) * (np.pi / 2 / 2 ** bpsi)
        phi11, phi21, psi21, psi31 = qphi(phi11), qphi(phi21), qpsi(psi21), qpsi(psi31)
    return phi11, phi21, psi21, psi31

def angles_to_channel(phi11, phi21, psi21, psi31, norm, cphase):
    """Inverse Givens: rebuild a 3-antenna channel with given BFI angles, norm and common phase."""
    r1 = np.cos(psi31) * np.cos(psi21); r2 = np.cos(psi31) * np.sin(psi21); r3 = np.sin(psi31)
    v = np.stack([r1 * np.exp(1j * phi11), r2 * np.exp(1j * phi21), r3 + 0j], -1)
    return np.conj(v) * norm[..., None] * np.exp(1j * cphase)[..., None]

# ----------------------------------------------------------------------------------------------
# Feature extractors (what a passive sniffer computes)
# ----------------------------------------------------------------------------------------------
def feat_amp(H):            # [N,T,90]  CSI amplitude (Yousefi LSTM / SenseFi CNN / WiWho features)
    return np.abs(H).reshape(len(H), H.shape[1], -1).astype(np.float32)

def feat_bfi(H):            # [N,T,180] BFId-style input: quantised angles (phi as cos/sin)
    p1, p2, s1, s2 = bfi_angles(H)
    f = np.concatenate([np.cos(p1), np.sin(p1), np.cos(p2), np.sin(p2), s1, s2], -1)
    return f.astype(np.float32)

def feat_ratio(H):          # [N,T,180] FarSense-style CSI ratio between antenna pairs (cancels common TX distortions)
    r01 = H[..., 0] / (H[..., 1] + 1e-9); r21 = H[..., 2] / (H[..., 1] + 1e-9)
    f = np.concatenate([np.log(np.abs(r01) + 1e-6), np.log(np.abs(r21) + 1e-6),
                        np.cos(np.angle(r01)), np.sin(np.angle(r01)), np.cos(np.angle(r21)), np.sin(np.angle(r21))], -1)
    return f.astype(np.float32)

def feat_stats(H):          # WiWho/WiFiU-style hand-crafted per-stream statistics + spectral band energies
    A = np.abs(H).reshape(len(H), H.shape[1], -1)
    d = np.abs(np.diff(A, axis=1)).mean(1)
    S = np.abs(np.fft.rfft(A - A.mean(1, keepdims=True), axis=1)) ** 2
    nb = S.shape[1]; bands = [S[:, a:b].sum(1) for a, b in [(1, nb // 8), (nb // 8, nb // 4), (nb // 4, nb // 2), (nb // 2, nb)]]
    f = [A.mean(1), A.std(1), A.min(1), A.max(1), np.median(A, 1), np.percentile(A, 25, 1), np.percentile(A, 75, 1),
         skew(A, 1), kurtosis(A, 1), d] + [np.log(b + 1e-9) for b in bands]
    return np.nan_to_num(np.concatenate(f, 1)).astype(np.float32)

# ----------------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------------
class LSTMNet(nn.Module):           # Yousefi et al. 2017 style
    def __init__(s, d, c, h=128):
        super().__init__(); s.l = nn.LSTM(d, h, batch_first=True); s.fc = nn.Linear(h, c)
    def forward(s, x): o, _ = s.l(x); return s.fc(o[:, -1])

class BFIdNet(nn.Module):           # BFId (Todt et al., CCS'25): LSTM -> 2x(FC+BN+ReLU) -> softmax
    def __init__(s, d, c, h=128):
        super().__init__(); s.l = nn.LSTM(d, h, batch_first=True)
        s.head = nn.Sequential(nn.Linear(h, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, c))
    def forward(s, x): o, _ = s.l(x); return s.head(o[:, -1])

class CNNNet(nn.Module):            # SenseFi-style 2-D CNN on the [T x features] CSI image (strided for CPU budget)
    def __init__(s, d, c, emb=False):
        super().__init__()
        def blk(i, o, k, st): return nn.Sequential(nn.Conv2d(i, o, k, stride=st, padding=k // 2), nn.BatchNorm2d(o), nn.ReLU())
        s.f = nn.Sequential(blk(1, 16, 5, 2), blk(16, 32, 3, 2), blk(32, 64, 3, 2), nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
                            nn.Linear(1024, 128), nn.ReLU(), nn.Dropout(0.3))
        s.fc = nn.Linear(128, c)
    def forward(s, x): return s.fc(s.f(x.unsqueeze(1)))

def _std(tr, te):
    mu = tr.mean((0, 1), keepdims=True) if tr.ndim == 3 else tr.mean(0, keepdims=True)
    sd = tr.std((0, 1), keepdims=True) if tr.ndim == 3 else tr.std(0, keepdims=True)
    return (tr - mu) / (sd + 1e-6), (te - mu) / (sd + 1e-6)

def train_torch(model, Xtr, ytr, epochs=30, lr=1e-3, bs=64, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2: continue
            loss = Fn.cross_entropy(model(Xt[idx]), yt[idx]); opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        sched.step()
    return model

@torch.no_grad()
def predict(model, X, bs=256):
    model.eval(); return np.concatenate([model(torch.tensor(X[i:i + bs])).argmax(1).numpy() for i in range(0, len(X), bs)])

ATTACKS = {   # name -> (feature fn, model ctor or 'rf', related work)
    "WiWho-RF":  (feat_stats, "rf"),
    "LSTM":      (feat_amp, lambda d, c: LSTMNet(d, c)),
    "CNN":       (feat_amp, lambda d, c: CNNNet(d, c)),
    "BFId":      (feat_bfi, lambda d, c: BFIdNet(d, c)),
    "Ratio-CNN": (feat_ratio, lambda d, c: CNNNet(d, c)),
}

class Attacker:
    def __init__(s, name, ncls, seed=0, epochs=30):
        s.name, s.ncls, s.seed, s.epochs = name, ncls, seed, epochs; s.ff, s.ctor = ATTACKS[name]
    def fit(s, Htr, ytr):
        F = s.ff(Htr)
        s.mu = F.mean((0, 1) if F.ndim == 3 else 0, keepdims=True); s.sd = F.std((0, 1) if F.ndim == 3 else 0, keepdims=True) + 1e-6
        F = (F - s.mu) / s.sd
        if s.ctor == "rf":
            s.m = RandomForestClassifier(400, n_jobs=2, random_state=s.seed).fit(F, ytr)
        else:
            s.m = train_torch(s.ctor(F.shape[-1], s.ncls), F, ytr, epochs=s.epochs, seed=s.seed)
        return s
    def acc(s, Hte, yte):
        F = (s.ff(Hte) - s.mu) / s.sd
        p = s.m.predict(F) if s.ctor == "rf" else predict(s.m, F.astype(np.float32))
        return float((p == yte).mean())

# ----------------------------------------------------------------------------------------------
# Defenses from related work (emulated on recorded CSI)
# ----------------------------------------------------------------------------------------------
def d_none(H, rng, **k): return H

def d_csi_rand(H, rng, sigma_db=4.0, rho=0.9, **k):
    """Cominelli et al. (WiNTECH'20 / ComNet'21 / ComCom'22): TX pre-filter = per-frame, per-subcarrier amplitude
    multiplication from a Markov process across subcarriers, clipped; identical on every antenna (single TX chain)."""
    N, T, F, A = H.shape
    z = np.zeros((N, T, F)); z[..., 0] = rng.standard_normal((N, T))
    for f in range(1, F): z[..., f] = rho * z[..., f - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal((N, T))
    g_db = np.clip(sigma_db * z, -2 * sigma_db, 2 * sigma_db)
    return H * (10 ** (g_db / 20))[..., None]

def d_irshield(H, rng, n_paths=16, power_ratio=1.0, **k):
    """IRShield (Staat et al., S&P'22): IRS adds reflected paths whose binary element phases are re-randomised per packet."""
    N, T, F, A = H.shape
    fk = (np.arange(F) - F / 2) * 625e3
    tau = rng.uniform(10e-9, 60e-9, (N, n_paths))
    g = (rng.standard_normal((N, n_paths, A)) + 1j * rng.standard_normal((N, n_paths, A))) / np.sqrt(2)
    c = rng.choice([-1.0, 1.0], (N, T, n_paths))
    steer = np.exp(-2j * np.pi * fk[None, None, :] * tau[:, :, None])            # N,P,F
    G = np.einsum("ntp,npf,npa->ntfa", c, steer, g)
    p_h = np.mean(np.abs(H) ** 2, axis=(1, 2, 3), keepdims=True); p_g = np.mean(np.abs(G) ** 2, axis=(1, 2, 3), keepdims=True)
    return H + G * np.sqrt(power_ratio * p_h / p_g)

def d_beamdancer(H, rng, R=0.5, **k):
    """BeamDancer (Cominelli et al., TWC'24): random offsets on the beamforming angles phi11,phi21,psi21,psi31 per report and
    per subcarrier, offset range = R x angle range (Rand50 here). Re-synthesised as an equivalent channel."""
    p1, p2, s1, s2 = bfi_angles(H, quantize=False)
    u = lambda w: rng.uniform(-w, w, p1.shape)
    p1 = np.mod(p1 + u(R * np.pi), 2 * np.pi); p2 = np.mod(p2 + u(R * np.pi), 2 * np.pi)
    refl = lambda a: np.abs(np.mod(a + np.pi / 2, np.pi) - np.pi / 2)   # reflect into [0, pi/2]
    s1 = refl(s1 + u(R * np.pi / 4)); s2 = refl(s2 + u(R * np.pi / 4))
    norm = np.linalg.norm(H, axis=-1); cph = np.angle(H[..., 2])
    return angles_to_channel(p1, p2, s1, s2, norm, cph).astype(np.complex64)

def d_dp_noise(H, rng, snr_db=0.0, **k):
    """Gaussian-mechanism CSI perturbation (DP-style noise injection, e.g. Wozniak & Ayyalasomayajula 2026)."""
    p = np.mean(np.abs(H) ** 2, axis=(1, 2, 3), keepdims=True) * 10 ** (-snr_db / 10)
    return H + np.sqrt(p / 2) * (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape))

class AdvPert:
    """Adversarial-example obfuscation (GRAW-like, Kim et al. 2026; adversarial perturbation as a privacy defence): the defender
    holds a surrogate identity CNN and adds an L2-bounded PGD perturbation to CSI amplitude (budget = given SNR)."""
    def __init__(s, Htr, yid, snr_db=10.0, steps=10, seed=0):
        s.snr = snr_db; s.steps = steps
        s.sur = Attacker("CNN", int(yid.max()) + 1, seed=seed + 101, epochs=20).fit(Htr, yid)
    def __call__(s, H, rng, yid=None, **k):
        A = feat_amp(H); out = []
        for i in range(0, len(A), 128):
            a = torch.tensor(A[i:i + 128]); y = torch.tensor(yid[i:i + 128])
            eps = a.flatten(1).norm(dim=1) * 10 ** (-s.snr / 20); alpha = 2.5 * eps / s.steps
            d = torch.zeros_like(a, requires_grad=True); s.sur.m.eval()
            for _ in range(s.steps):
                loss = Fn.cross_entropy(s.sur.m(((a + d) - torch.tensor(s.sur.mu)) / torch.tensor(s.sur.sd)), y)
                g, = torch.autograd.grad(loss, d)
                with torch.no_grad():
                    d += alpha[:, None, None] * g / (g.flatten(1).norm(dim=1)[:, None, None] + 1e-12)
                    n = d.flatten(1).norm(dim=1); d *= torch.clamp(eps / (n + 1e-12), max=1.0)[:, None, None]
            out.append((a + d).detach().clamp_min(0).numpy())
        Anew = np.concatenate(out).reshape(np.abs(H).shape)
        return Anew * np.exp(1j * np.angle(H))

# ----------------------------------------------------------------------------------------------
# ABANDONED first design (v1, Sec. 5.4 of the article): keyed per-antenna multiplicative chaff. Kept only for v1_reproduce.py and pilot.py.
# The evaluated method (KeyMix) is d_keycloak2 below.
# ----------------------------------------------------------------------------------------------
def keyed_chaff(shape, key, sig_amp=0.5, sig_phase=np.pi, fc=0.4, f_smooth=2.0, spatial=True, shaped=True):
    """Returns K [N,T,F,A]. key = per-sample session key seeds (array of ints). Low-pass in time (incl. DC) up to fc*Nyquist so
    the chaff lives in the same band as human-induced Doppler; smooth across subcarriers (short FIR precoder per stream, delay
    spread << CP, hence transparent to OFDM equalisation); independent across spatial streams (breaks BFI/CSI-ratio invariance)."""
    N, T, F, A = shape
    K = np.empty(shape, np.complex64)
    fr = np.fft.rfftfreq(T, d=0.5)                                     # normalised to Nyquist = 1
    lp = (fr <= fc).astype(float) if shaped else np.ones_like(fr)
    kf = np.exp(-0.5 * (np.arange(-6, 7) / f_smooth) ** 2); kf /= kf.sum()
    for n in range(N):
        r = np.random.default_rng(int(key[n]))
        Aa = A if spatial else 1
        z = r.standard_normal((2, T, F, Aa))
        z = np.fft.irfft(np.fft.rfft(z, axis=1) * lp[None, :, None, None], n=T, axis=1)
        z = np.apply_along_axis(lambda x: np.convolve(np.pad(x, 6, mode="wrap"), kf, "valid"), 2, z)
        z /= z.std(axis=(1, 2), keepdims=True) + 1e-9
        if not spatial: z = np.repeat(z, A, axis=-1)
        k = np.exp(sig_amp * z[0] + 1j * sig_phase * z[1])
        k /= np.sqrt(np.mean(np.abs(k) ** 2, axis=(1, 2), keepdims=True))   # constant TX power per frame
        K[n] = k
    return K

def d_keycloak(H, rng, keys=None, **kw):
    return H * keyed_chaff(H.shape, keys, **kw)

# ----------------------------------------------------------------------------------------------
# Purpose-limiting encoder (authorised side): activity head + gradient-reversal identity adversary + noisy bottleneck
# ----------------------------------------------------------------------------------------------
class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, l): ctx.l = l; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.l * g, None

class PLEncoder(nn.Module):
    def __init__(s, d, n_act, n_id, z=16):
        super().__init__(); s.cnn = CNNNet(d, z); s.act = nn.Linear(z, n_act)
        s.adv = nn.Sequential(nn.Linear(z, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, n_id))
    def embed(s, x, noise=0.0):
        z = torch.tanh(s.cnn(x)); return z + noise * torch.randn_like(z) if noise > 0 else z

def train_pl(Xtr, yact, yid, lam=1.0, noise=0.3, epochs=40, seed=0, bs=64):
    torch.manual_seed(seed)
    m = PLEncoder(Xtr.shape[-1], int(yact.max()) + 1, int(yid.max()) + 1)
    opt_e = torch.optim.Adam(list(m.cnn.parameters()) + list(m.act.parameters()), 1e-3, weight_decay=1e-4)
    opt_a = torch.optim.Adam(m.adv.parameters(), 1e-3)
    Xt, ya, yi = torch.tensor(Xtr), torch.tensor(yact), torch.tensor(yid)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(Xt)); l_now = lam * min(1.0, ep / 10)
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2: continue
            z = m.embed(Xt[idx], noise)
            for _ in range(2):   # strengthen adversary
                la = Fn.cross_entropy(m.adv(z.detach()), yi[idx]); opt_a.zero_grad(); la.backward(); opt_a.step()
            loss = Fn.cross_entropy(m.act(z), ya[idx]) + Fn.cross_entropy(m.adv(GradRev.apply(z, l_now)), yi[idx])
            opt_e.zero_grad(); opt_a.zero_grad(); loss.backward(); opt_e.step()
    return m

# ----------------------------------------------------------------------------------------------
# Communication-cost proxy: relative loss of mean Shannon capacity at a nominal 20 dB SNR
# ----------------------------------------------------------------------------------------------
def comm_cost(H, Hd, kind, snr_db=20.0):
    snr = 10 ** (snr_db / 10); P = np.mean(np.abs(H) ** 2)
    c0 = np.log2(1 + snr * np.abs(H) ** 2 / P).mean()
    if kind == "additive":          # artificial noise also hits the legitimate receiver
        D = np.mean(np.abs(Hd - H) ** 2); c1 = np.log2(1 + np.abs(H) ** 2 / P / (1 / snr + D / P)).mean()
    elif kind == "beam":            # 3-antenna MRT beamforming with (possibly) randomised steering vector
        v_true = np.conj(H) / np.linalg.norm(H, axis=-1, keepdims=True); v_used = np.conj(Hd) / np.linalg.norm(Hd, axis=-1, keepdims=True)
        g = np.abs(np.sum(H * v_used, -1)) ** 2 / np.abs(np.sum(H * v_true, -1)) ** 2
        c0 = np.log2(1 + snr * np.abs(np.sum(H * v_true, -1)) ** 2 / P).mean(); c1 = np.log2(1 + snr * g * np.abs(np.sum(H * v_true, -1)) ** 2 / P).mean()
    else:                           # multiplicative / channel-domain: effective channel is equalised, SNR follows |Hd|^2
        Hn = Hd * np.sqrt(np.mean(np.abs(H) ** 2, axis=(2, 3), keepdims=True) / np.mean(np.abs(Hd) ** 2, axis=(2, 3), keepdims=True))
        c1 = np.log2(1 + snr * np.abs(Hn) ** 2 / P).mean()   # same received power per frame: only selectivity counts
    return float(100 * (1 - c1 / c0))

# ---------------- KeyMix (evaluated method): keyed unitary spatial precoder + keyed scalar gain -----------------
# Function and job names keep the historical "keycloak" identifier: run.py derives the key seeds from the job name
# (crc32(f"{seed}-{job}-{part}")), so renaming it would change every key and break exact reproduction of the results.
def _lowpass_t(z, fc):
    T = z.shape[0]; lp = (np.abs(np.fft.fftfreq(T, d=0.5)) <= fc).astype(float).reshape(-1, *[1] * (z.ndim - 1))
    out = np.fft.ifft(np.fft.fft(z, axis=0) * lp, axis=0)
    return out if np.iscomplexobj(z) else out.real

def _smooth_f(z, axis, s=2.0):
    k = np.exp(-0.5 * (np.arange(-6, 7) / s) ** 2); k /= k.sum()
    return np.apply_along_axis(lambda x: np.convolve(np.pad(x, 6, mode="wrap"), k, "valid"), axis, z)

def keycloak2_params(T, F, A, key, beta=1.0, sig_s=0.5, sig_d=0.5, fc=0.4, spatial=True, shaped=True, gs=2.0):
    """Per-session key -> (U[T,F,A,A] unitary, g[T,F] positive scalar). M = M_static(f) + beta*M_dyn(t,f); U = polar(M)."""
    r = np.random.default_rng(int(key))
    cg = lambda *s: (r.standard_normal(s) + 1j * r.standard_normal(s)) / np.sqrt(2)
    M0 = _smooth_f(cg(F, A, A), 0); M0 /= M0.std()
    Md = cg(T, F, A, A); Md = _lowpass_t(Md, fc) if shaped else Md; Md = _smooth_f(Md, 1); Md /= Md.std()
    M = M0[None] + beta * Md
    W, _, Vh = np.linalg.svd(M); U = W @ Vh
    if not spatial:   # ablation: no spatial mixing, only a common phase per (t,f)
        U = np.exp(1j * np.angle(np.linalg.det(U)) / A)[..., None, None] * np.eye(A)
    zs = _smooth_f(r.standard_normal(F), 0, gs); zs /= zs.std()
    zd = r.standard_normal((T, F)); zd = _lowpass_t(zd, fc) if shaped else zd; zd = _smooth_f(zd, 1, gs); zd /= zd.std()
    g = np.exp(sig_s * zs[None] + sig_d * zd); g /= np.sqrt(np.mean(g ** 2, axis=1, keepdims=True))
    return U.astype(np.complex64), g.astype(np.float32)

def d_keycloak2(H, keys, inverse=False, **kw):
    out = np.empty_like(H)
    for n in range(len(H)):
        U, g = keycloak2_params(*H.shape[1:3], H.shape[3], keys[n], **kw)
        if not inverse: out[n] = g[..., None] * np.einsum("tfab,tfb->tfa", U, H[n])
        else:           out[n] = np.einsum("tfba,tfb->tfa", U.conj(), H[n] / g[..., None])
    return out
