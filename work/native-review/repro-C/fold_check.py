"""Review repro (part C): lens_ray past a fold, and fisheye Newton range."""

import subprocess

import numpy as np

EXE = "./lens_dump"


def run(mode, model, intr, d, rows):
    args = [EXE, mode, str(model), *map(repr, intr), str(len(d)), *map(repr, d)]
    out = subprocess.run(
        args,
        input="\n".join(" ".join(repr(float(v)) for v in r) for r in rows) + "\n",
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return np.array([[float(v) for v in line.split()] for line in out.strip().splitlines()])


f = 420.0
intr = [f, f, 319.5, 239.5, 0.0]
# r_d = r (1 - 0.6 r^2): fold at r = 0.745, r_d max 0.497 (209 px)
radii = np.linspace(0, 300, 61)
pix = np.column_stack([319.5 + radii, np.full_like(radii, 239.5)])
rr = run("ray", 1, intr, [-0.6, 0, 0, 0], pix)
for rad, (ok, x, _y, z) in zip(radii, rr, strict=True):
    if rad in (0, 100, 200, 205, 208, 209, 210, 250, 300) or (ok == 1 and x / z > 0.745):
        print(f"BC fold: r_d {rad / f:.3f} ok {int(ok)} r_u {x / z if ok else float('nan'):.4f}")
print(
    "BC fold: accepted past fold:",
    int(((rr[:, 0] == 1) & (rr[:, 1] / rr[:, 3] > 0.7454)).sum()),
    "max accepted r_d",
    radii[rr[:, 0] == 1].max() / f,
)
# Fisheye: theta_d up to large values; compare with a bisection inverse
for d in ([0.02, -0.01, 0.003, -0.001], [0.3, -0.2, 0.1, -0.02], [-0.05, 0.01, -0.002, 0.0003]):
    td = np.linspace(0.01, 3.5, 300)
    pix = np.column_stack([319.5 + td * f, np.full_like(td, 239.5)])
    rr = run("ray", 2, intr, d, pix)

    def th(t, d=d):
        return t * (1 + t**2 * (d[0] + t**2 * (d[1] + t**2 * (d[2] + t**2 * d[3]))))

    # monotonic range of theta_d(theta) on (0, pi)
    tt = np.linspace(1e-6, np.pi, 200001)
    vals = th(tt)
    mono = np.all(np.diff(vals[: np.searchsorted(tt, 3.0)]) > 0)
    bad = 0
    miss = 0
    for t_d, (ok, x, y, z) in zip(td, rr, strict=True):
        tn = np.arctan2(np.hypot(x, y), z) if ok else np.nan
        # true root on the increasing branch from 0
        dv = np.diff(vals)
        stop = np.argmax(dv <= 0) if np.any(dv <= 0) else len(dv)
        has = t_d <= vals[stop]
        if ok and abs(th(tn) - t_d) > 1e-8:
            bad += 1
        if has and not ok:
            miss += 1
    print(f"fisheye {d}: accepted {int(rr[:, 0].sum())}/{len(td)}, wrong {bad}, missed solvable {miss}")
