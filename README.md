# Voxel Heart 💖
pip install numpy matplotlib
```python
# ===== The Growth Diaries : LIVE 3D animation (opens a window, no video file) =====
# Needs: pip install numpy matplotlib   (NO ffmpeg needed).   Run: python THIS_FILE.py  -> a window opens and animates. Close window to stop.
import numpy as np, subprocess, sys, matplotlib
import os
if os.environ.get("LIVE_TEST"): matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.colors import hsv_to_rgb

W, H, FPS = 720, 1280, 30
FOOT1, FOOT2 = "The Growth Diaries", "LEARN. BUILD. REPEAT."
import os, matplotlib.font_manager as fm
for _p in ("/home/claude/series/fonts/GreatVibes.ttf",):
    if os.path.exists(_p): fm.fontManager.addfont(_p)
SCRIPT = "Great Vibes" if any(x.name == "Great Vibes" for x in fm.fontManager.ttflist) else "DejaVu Sans"
SECS, DRAW = 18, 8            # video length, seconds spent drawing
CAM, PX, CY = 4.0, 300, 640   # camera distance, size in pixels, vertical centre

def neon(h, s=0.85, v=1.0):   # hue(s) 0..1 -> RGB array
    h = np.asarray(h, float)
    return hsv_to_rgb(np.stack([h % 1, np.full_like(h, s), np.full_like(h, v)], -1))

def prepare(polys):
    """polys = list of (points[M,d], colours[M,3]) -> sorted segments, so every line grows together"""
    rng = np.random.default_rng(1); A, B, C, K = [], [], [], []
    clean = []                                   # split lines wherever the maths gives NaN / infinity
    for P, col in polys:
        ok = np.isfinite(P).all(1); idx = np.where(ok)[0]
        if len(idx) == 0: continue
        for run_ in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            if len(run_) >= 2: clean.append((P[run_], col[run_]))
    for P, col in clean:
        M = len(P); key = np.arange(M-1)/max(M-2, 1)*0.88 + 0.12*rng.random()
        A.append(P[:-1]); B.append(P[1:]); C.append((col[:-1]+col[1:])/2); K.append(key)
    A, B, C, K = map(np.concatenate, (A, B, C, K)); o = np.argsort(K)
    return A[o], B[o], C[o]

CAMF = lambda f: (f*0.021, 0.45 + 0.25*np.sin(f/75))
def run(TITLE, SUB, polys, project=None, out="video.mp4", fit=None, px=None):
    A, B, C = prepare(polys); S = len(A)
    if project is None: project = lambda A, B, f: (A, B, None)
    A0, B0, _ = project(A, B, 0)
    nr = np.linalg.norm(np.concatenate([A0, B0])[:, :3], axis=1)
    R = fit or nr.max(); PXX = px or PX
    fig = plt.figure(figsize=(W/160, H/160), dpi=100, facecolor="black")
    try: fig.canvas.manager.set_window_title(TITLE)
    except Exception: pass
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    ax.text(W/2, 100, TITLE.title(), color="#ffd1e8", ha="center", fontsize=28, family=SCRIPT)
    ax.text(W/2, 160, SUB, color="#ff8fc7", ha="center", fontsize=10)
    ax.text(W/2, H-95, FOOT1, color="#ffd60a", ha="center", fontsize=21, family=SCRIPT)
    ax.text(W/2, H-55, FOOT2, color="white", ha="center", fontsize=9)
    glow = LineCollection([], linewidths=5, alpha=.13); core = LineCollection([], linewidths=1.3)
    ax.add_collection(glow); ax.add_collection(core)
    def step(f):
        e = min(1, (f+1)/(DRAW*FPS)); e = e*e*(3-2*e); n = max(2, int(S*e))
        a, b, col = project(A[:n], B[:n], f)
        col = C[:n] if col is None else col
        az, el = CAMF(f)
        Rz = np.array([[np.cos(az),0,np.sin(az)],[0,1,0],[-np.sin(az),0,np.cos(az)]])
        Rx = np.array([[1,0,0],[0,np.cos(el),-np.sin(el)],[0,np.sin(el),np.cos(el)]])
        M3 = Rx @ Rz
        a = a[:, :3]/R @ M3.T; b = b[:, :3]/R @ M3.T
        sa = CAM/(CAM-a[:,2]); sb = CAM/(CAM-b[:,2])
        pa = np.stack([W/2+PXX*a[:,0]*sa, CY-PXX*a[:,1]*sa], 1)
        pb = np.stack([W/2+PXX*b[:,0]*sb, CY-PXX*b[:,1]*sb], 1)
        depth = (a[:,2]+b[:,2])/2; o = np.argsort(depth)
        bright = (0.40 + 0.60*np.clip((depth+1)/2, 0, 1))[:, None]
        segs = np.stack([pa, pb], 1)[o]; cc = np.clip(col*bright, 0, 1)[o]
        glow.set_segments(segs); glow.set_color(cc); core.set_segments(segs); core.set_color(cc)
        return glow, core
    n_frames = int(os.environ.get("LIVE_FRAMES", 100000))
    ani = FuncAnimation(fig, step, frames=n_frames, interval=1000/FPS, blit=False, repeat=False)
    if os.environ.get("LIVE_TEST"):
        for k in (60, 200, 420): step(k); fig.savefig(f"live_test_{k}.png", facecolor="black")
        print("live ok", S, "segments"); return
    plt.show()

V8 = np.array([[(i >> k & 1)*2 - 1 for k in range(3)] for i in range(8)], float)
E12 = [(i, i | 1 << k) for i in range(8) for k in range(3) if not i >> k & 1]
def hh(n, h, s=0.9, v=1.0): return neon(np.full(n, h), s, v)
def box_edges(c, hs):
    c = np.asarray(c, float); hs = np.broadcast_to(np.asarray(hs, float), (3,)); return [(c + V8[i]*hs, c + V8[j]*hs) for i, j in E12]
def uniq(edges):
    seen = set(); out = []
    for a, b in edges:
        k = (tuple(np.round(np.minimum(a, b), 4)), tuple(np.round(np.maximum(a, b), 4)))
        if k not in seen: seen.add(k); out.append((a, b))
    return out
def smooth01(x): x = np.clip(x, 0, 1); return x*x*(3 - 2*x)
CAMF = lambda f: (f*0.021, 0.45 + 0.25*np.sin(f/75))

# 10 VOXEL HEART - a heart built from 3D cubes, with a real double heartbeat
def build():
    n = 24; xs = np.linspace(-1.3, 1.3, n); zs = np.linspace(-1.25, 1.45, n); ys = np.linspace(-1.0, 1.0, int(n*0.8)); h = xs[1] - xs[0]; hz = zs[1] - zs[0]; hy = ys[1] - ys[0]
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij"); S = (X**2 + 2.25*Y**2 + Z**2 - 1)**3 - X**2*Z**3 - 0.1125*Y**2*Z**3 < 0
    Sp = np.pad(S, 1); E = []
    for i, j, k in np.argwhere(S):
        nb = Sp[i, j+1, k+1] and Sp[i+2, j+1, k+1] and Sp[i+1, j, k+1] and Sp[i+1, j+2, k+1] and Sp[i+1, j+1, k] and Sp[i+1, j+1, k+2]
        if not nb: E += box_edges([xs[i], ys[j], zs[k]], [h*0.45, hy*0.45, hz*0.45])
    E = uniq(E); return [(np.stack([[a[0], a[2], a[1]], [b[0], b[2], b[1]]]), hh(2, 0.93 + 0.08*(a[2] + 1.2)/2.7, 0.85)) for a, b in E]
def one(X, f):
    m = f % 42; b = 1 + 0.09*np.exp(-(m/4.5)**2) + 0.06*np.exp(-((m - 11)/4.5)**2); return X[:, :3]*b
def project(A, B, f): return one(A, f), one(B, f), None
run("VOXEL HEART", "a heart made of cubes, beating", build(), project=project, px=330, fit=1.7)
```
