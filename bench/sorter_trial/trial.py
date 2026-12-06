import glob, os, sys, json
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(4); torch.manual_seed(0)
D = os.path.expanduser("~/.cache/sorter-trial")
ids = sorted(os.path.basename(f)[:-4] for f in glob.glob(D + "/*.npz"))
A = {k: [] for k in ("iq", "bg", "lab", "pk", "conf", "hum", "comb", "gate_kept", "dist", "dt", "cap")}
for ci, cid in enumerate(ids):
    z = np.load(f"{D}/{cid}.npz")
    for k in A:
        A[k].append(np.full(len(z["lab"]), ci) if k == "cap" else z[k])
A = {k: np.concatenate(v) for k, v in A.items()}
day = np.array([i[:8] for i in ids])[A["cap"]]
L = (A["lab"] == 0) & ~A["comb"] & A["hum"]          # GLM-matched, not on the comb, inside a hum stretch
M = (A["lab"] == 1)                                   # comb member in a hum stretch, far from any GLM group
print("L", L.sum(), "M", M.sum(), "| by day L:", {d: int((L & (day == d)).sum()) for d in np.unique(day)}, "M:", {d: int((M & (day == d)).sum()) for d in np.unique(day)})
sel = L | M; y = M[sel].astype(np.float32)
cap = A["cap"][sel]; pk = A["pk"][sel]; conf = A["conf"][sel].astype(np.float32); gk = A["gate_kept"][sel]

def feats(raw):
    x = raw[sel].astype(np.float32); x = torch.complex(torch.tensor(x[:, 0::2]), torch.tensor(x[:, 1::2]))
    x = x - x.mean(1, keepdim=True); x = x / x.abs().pow(2).mean(1, keepdim=True).sqrt()
    S = torch.stft(x, 32, hop_length=8, window=torch.hann_window(32), center=False, return_complex=True)
    return torch.log10(S.abs().pow(2) + 1e-3)          # (n, 32 bins, 29 frames)
Fp, Fb = feats(A["iq"]), feats(A["bg"])

# folds: contiguous blocks of captures, so a test block never shares a recording (or its neighbours) with training
ucap = np.unique(cap); nM = np.array([y[cap == c].sum() for c in ucap]); cum = np.cumsum(nM) / max(1, nM.sum())
fold_of = dict(zip(ucap, np.minimum((cum * 5).astype(int), 4))); fold = np.array([fold_of[c] for c in cap])
print("folds: M per fold", [int(y[fold == f].sum()) for f in range(5)], "L per fold", [int((1 - y[fold == f]).sum()) for f in range(5)],
      "captures per fold", [int((np.array(list(fold_of.values())) == f).sum()) for f in range(5)])

def auc(s, t):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    # average ranks for ties
    ss = s[o]; i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]: j += 1
        if j > i: r[o[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    n1 = t.sum(); n0 = len(t) - n1
    return float((r[t == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")

class CNN(nn.Module):
    def __init__(s):
        super().__init__()
        s.net = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
                              nn.MaxPool2d(2), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(32, 1))
    def forward(s, x): return s.net(x.unsqueeze(1)).squeeze(1)

def fit_predict(X, kind, tr, te):
    mu, sd = X[tr].mean(0, keepdim=True), X[tr].std(0, keepdim=True) + 1e-6
    Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd; yt = torch.tensor(y[tr])
    pos_w = (1 - yt).sum() / yt.sum().clamp(min=1)
    if kind == "linear":
        m = nn.Sequential(nn.Flatten(), nn.Linear(int(np.prod(X.shape[1:])), 1)); ep, wd = 12, 1e-2
    else:
        m = CNN(); ep, wd = 8, 1e-4
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=wd); lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    n = len(yt)
    for e in range(ep):
        m.train(); p = torch.randperm(n)
        for i in range(0, n, 256):
            b = p[i:i + 256]; opt.zero_grad(); out = m(Xtr[b]); out = out.squeeze(-1) if out.ndim > 1 else out
            lossf(out, yt[b]).backward(); opt.step()
    m.eval()
    with torch.no_grad():
        out = torch.cat([m(Xte[i:i + 4096]).reshape(-1) for i in range(0, len(Xte), 4096)])
    return out.numpy()

res = {}
for name, X, kind in (("pulse/linear", Fp, "linear"), ("pulse/cnn", Fp, "cnn"), ("background/linear", Fb, "linear"), ("background/cnn", Fb, "cnn"),
                      ("strength+conf only", torch.tensor(np.c_[pk, conf]), "linear")):
    s = np.zeros(len(y))
    for f in range(5):
        te = fold == f; tr = ~te
        s[te] = fit_predict(X, kind, torch.tensor(tr), torch.tensor(te))
    per = [auc(s[fold == f], y[fold == f]) for f in range(5)]
    # machine share rejected while keeping 95 % / 99 % of lightning (threshold set per fold on the TRAINING-free pooled score is optimistic; use pooled out-of-fold scores)
    out = {"auc_pooled": round(auc(s, y), 4), "auc_folds": [round(a, 3) for a in per]}
    for keep in (0.95, 0.99):
        thr = np.quantile(s[y == 0], keep); out[f"M_rejected_keep{int(keep*100)}"] = round(float(np.mean(s[y == 1] > thr)), 3)
    for lo, hi in ((0, 13), (13, 17), (17, 25), (25, 99)):
        k = (pk >= lo) & (pk < hi); out[f"auc_pk{lo}-{hi}"] = (round(auc(s[k], y[k]), 3), int(y[k].sum()), int((1 - y[k]).sum()))
    k = gk | (y == 0); out["auc_M_that_passed_gate"] = (round(auc(s[k], y[k]), 3), int(y[k].sum()))
    res[name] = out; print(name, json.dumps(out), flush=True)
    np.save(f"score_{name.replace('/', '_').replace(' ', '_').replace('+','')}.npy", s)
np.save("y.npy", y); np.save("fold.npy", fold); np.save("pk.npy", pk)
json.dump(res, open("trial.json", "w"), indent=1)
