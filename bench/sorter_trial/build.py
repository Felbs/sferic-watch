"""Build the labelled snippet set for the lightning-vs-machine trial from the banked captures + GLM npz files.
Labels per v2 event:  L = a GLM group within DMAX km predicted within +-W of the event;  M = member of a 120 Hz comb
inside a hum-flagged stretch with no GLM group predicted within +-FAR;  U = neither.  Also counts chance matches
(GLM shifted in time).  Writes one npz per capture: pulse snippet + a background snippet 400 samples earlier."""
import json, os, sys, glob
from pathlib import Path
import numpy as np
HOME = Path.home()
EV = HOME / ".cache/claude-scratch-archive/storm/glm/match/events"
GLM = HOME / ".local/share/sferic-watch/glm"
OUT = HOME / ".cache/sorter-trial"
RES = json.load(open(HOME / ".cache/claude-scratch-archive/storm/glm/match/results.json"))
FS = 62500.0; PRE, POST = 64, 192; BG = 400
V = RES["v_over_c_used"] * 299792.458
LAGS = RES["lag_model"]["per_capture_lag_ms_used_even_odd"]; L0 = RES["lag_model"]["pooled_s"]
W = 0.006; FAR = 0.040; DMAX = 2000.0
CAP = {"L": 1500, "M": 1500, "U": 400}
SHIFTS = np.array([-47.0, -31.0, -13.0, 11.0, 29.0, 53.0])

def paths():
    p = {}
    for f in glob.glob(str(HOME / "dlayer_run/data/vlf/*/vlf_*.cs16")):
        f = Path(f); p[f"{f.parent.name}_{f.stem[4:]}"] = f
    for f in glob.glob(str(HOME / "storm_live/vlf_*.cs16")):
        p[Path(f).stem[4:]] = Path(f)
    return p

def near(sorted_t, q):
    i = np.searchsorted(sorted_t, q); i0 = np.clip(i - 1, 0, len(sorted_t) - 1); i1 = np.clip(i, 0, len(sorted_t) - 1)
    return np.minimum(np.abs(q - sorted_t[i0]), np.abs(q - sorted_t[i1])) if len(sorted_t) else np.full(len(q), np.inf)

def one(cid, path):
    e = np.load(EV / f"{cid}.npz"); g = np.load(GLM / f"glm_{cid}.npz")
    t0 = float(e["t0"]); ts = np.asarray(e["v2_detect_t"], float); tp = np.asarray(e["v2_detect_tpeak"], float)
    kept_by_gate = np.isin(np.round(ts * FS).astype(np.int64), np.round(np.asarray(e["v2_t"], float) * FS).astype(np.int64))
    hiv = np.asarray(e["hum_iv"], float).reshape(-1, 2)
    hum = np.zeros(len(ts), bool)
    for a_, b_ in hiv: hum |= (ts >= a_) & (ts < b_)
    lag = np.mean(LAGS[cid]) / 1e3 if cid in LAGS else L0
    gd = g["group_dist_km"]; gt = g["group_t"] + gd / V + lag - t0          # predicted event time, s from sample 0
    k = gd <= DMAX
    gn = np.sort(gt[k]); ga = np.sort(gt[gd <= 4000.0])
    o = np.argsort(gt[k]); gdn = gd[k][o]
    dt_near = near(gn, ts); dt_any = near(ga, ts)
    j = np.clip(np.searchsorted(gn, ts), 1, max(1, len(gn) - 1))
    if len(gn) > 1:
        pick = np.where(np.abs(ts - gn[j - 1]) <= np.abs(ts - gn[j]), j - 1, j); dist = gdn[pick]
    else:
        dist = np.full(len(ts), np.nan)
    isL = dt_near <= W
    chance = float(np.mean([np.mean(near(gn + s, ts) <= W) for s in SHIFTS])) if len(gn) else 0.0
    # comb membership: another event k/120 s away (k = 1, 2), +-0.2 ms
    comb = np.zeros(len(ts), bool)
    for kk in (1, 2):
        for sgn in (-1, 1):
            comb |= near(ts, ts + sgn * kk / 120.0) <= 0.0002
    isM = comb & hum & (dt_any > FAR)
    lab = np.where(isL, 0, np.where(isM, 1, 2))
    rng = np.random.default_rng(abs(hash(cid)) % 2**32)
    n = os.path.getsize(path) // 4
    c = np.round(tp * FS).astype(np.int64)
    ok = (c - BG - PRE >= 0) & (c + POST <= n)
    keep = []
    for li, name in enumerate("LMU"):
        idx = np.nonzero((lab == li) & ok)[0]
        keep.append(idx if len(idx) <= CAP[name] else np.sort(rng.choice(idx, CAP[name], replace=False)))
    keep = np.sort(np.concatenate(keep))
    mm = np.memmap(path, np.int16, "r")
    iq = np.stack([mm[2 * (i - PRE):2 * (i + POST)] for i in c[keep]]) if len(keep) else np.zeros((0, 512), np.int16)
    bg = np.stack([mm[2 * (i - BG - PRE):2 * (i - BG + POST)] for i in c[keep]]) if len(keep) else iq
    np.savez(OUT / f"{cid}.npz", iq=iq, bg=bg, lab=lab[keep].astype(np.int8), pk=np.asarray(e["v2_detect_pk"], np.float32)[keep],
             conf=np.asarray(e["v2_detect_conf"], bool)[keep], gate_kept=kept_by_gate[keep], hum=hum[keep], comb=comb[keep],
             dist=dist[keep].astype(np.float32),
             dt=dt_near[keep].astype(np.float32), t=ts[keep])
    return {"id": cid, "events": int(len(ts)), "L": int(isL.sum()), "chance_L": round(chance * len(ts), 1),
            "M": int(isM.sum()), "L_in_hum": int((isL & hum).sum()), "L_comb": int((isL & comb).sum()),
            "gate_kept": int(kept_by_gate.sum()), "L_gate_kept": int((isL & kept_by_gate).sum()), "M_gate_kept": int((isM & kept_by_gate).sum()), "kept": [int((lab[keep] == i).sum()) for i in range(3)], "groups_2000": int(k.sum())}

if __name__ == "__main__":
    P = paths(); ids = sorted(p.stem for p in EV.glob("*.npz") if (GLM / f"glm_{p.stem}.npz").exists() and p.stem in P)
    w, nw = int(sys.argv[1]), int(sys.argv[2])
    for cid in ids[w::nw]:
        print(json.dumps(one(cid, P[cid])), flush=True)
