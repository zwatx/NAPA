"""Review repro (part C): NAPA's lens model (lens_dump) against OpenCV's projectPoints / undistortPoints."""

import subprocess
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
EXE = str(HERE / "lens_dump")
fx, fy, cx, cy = 420.0, 415.0, 319.5, 239.5
W, H = 640, 480


def run(mode, model, intr, coeffs, rows):
    args = [EXE, mode, str(model), *map(repr, intr), str(len(coeffs)), *map(repr, coeffs)]
    text = "\n".join(" ".join(repr(float(v)) for v in r) for r in rows) + "\n"
    out = subprocess.run(args, input=text, capture_output=True, text=True, check=True).stdout
    return np.array([[float(v) for v in line.split()] for line in out.strip().splitlines()])


rng = np.random.default_rng(1)
cases = [
    ("BC5", 1, [-0.32, 0.12, 0.0005, -0.0003, -0.02], 0.0),
    ("BC5 OV9281-like", 1, [0.05, -0.08, 0.0002, 0.0001, 0.02], 0.0),
    ("BC8 rational", 1, [0.5, -0.1, 0.001, -0.0005, 0.02, 0.8, 0.05, 0.01], 0.0),
    ("BC12 prism", 1, [0.5, -0.1, 0.001, -0.0005, 0.02, 0.8, 0.05, 0.01, 0.001, -0.0005, 0.0008, 0.0002], 0.0),
    ("BC14 tau0", 1, [-0.2, 0.05, 0.001, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 0.0),
    ("fisheye", 2, [0.02, -0.01, 0.003, -0.001], 0.0),
    ("fisheye skew", 2, [0.02, -0.01, 0.003, -0.001], 0.01),
    ("fisheye wide", 2, [-0.0137, -0.0036, 0.0021, -0.0006], 0.0),
]
for name, model, d, alpha in cases:
    d = np.array(d, float)
    skew = fx * alpha
    intr = [fx, fy, cx, cy, skew]
    K = np.array([[fx, skew, cx], [0, fy, cy], [0, 0, 1.0]])
    # rays inside about 50 degrees (BC) / 80 degrees (fisheye)
    lim = 0.9 if model == 1 else 4.0
    xy = rng.uniform(-lim, lim, (2000, 2))
    rays = np.column_stack([xy, np.ones(len(xy))]) * rng.uniform(0.5, 3, (len(xy), 1))
    nap = run("proj", model, intr, d.tolist(), rays)
    if model == 1:
        ref, _ = cv2.projectPoints(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, d)
    else:
        ref, _ = cv2.fisheye.projectPoints(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, d, alpha=alpha)
    ref = ref.reshape(-1, 2)
    ok = nap[:, 0] == 1
    perr = np.abs(nap[ok, 1:] - ref[ok]).max()
    jac = run("jac", model, intr, d.tolist(), rays)
    jok = jac[:, 0] == 1
    jerr = jac[jok, 1].max()
    # pixels over the image; undistort and reproject both ways
    gu, gv = np.meshgrid(np.linspace(0, W - 1, 41), np.linspace(0, H - 1, 31))
    pix = np.column_stack([gu.ravel(), gv.ravel()])
    rr = run("ray", model, intr, d.tolist(), pix)
    rok = rr[:, 0] == 1
    norm = rr[rok, 1:3] / rr[rok, 3:4]
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-15)
    if model == 1:
        cvn = cv2.undistortPoints(pix[rok].reshape(-1, 1, 2), K, d, criteria=crit).reshape(-1, 2)
        back, _ = cv2.projectPoints(np.column_stack([norm, np.ones(len(norm))]), np.zeros(3), np.zeros(3), K, d)
    else:
        cvn = cv2.fisheye.undistortPoints(pix[rok].reshape(-1, 1, 2), K, d, criteria=crit).reshape(-1, 2)
        back, _ = cv2.fisheye.projectPoints(
            np.column_stack([norm, np.ones(len(norm))]).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, d, alpha=alpha
        )
    rerr = np.abs(back.reshape(-1, 2) - pix[rok]).max()
    nerr = np.abs(cvn - norm).max()
    print(
        f"{name:18s} proj ok {ok.sum()}/{len(ok)} max|napa-cv| {perr:.2e} px | jac ok {jok.sum()} relerr {jerr:.2e} | "
        f"ray ok {rok.sum()}/{len(rok)} reproj(cv) {rerr:.2e} px, |napa-cv undistort| {nerr:.2e}"
    )

# Does OpenCV's standard model use K[0][1]?
K = np.array([[fx, 30.0, cx], [0, fy, cy], [0, 0, 1.0]])
p1, _ = cv2.projectPoints(np.array([[0.3, 0.2, 1.0]]), np.zeros(3), np.zeros(3), K, np.zeros(5))
K[0, 1] = 0
p0, _ = cv2.projectPoints(np.array([[0.3, 0.2, 1.0]]), np.zeros(3), np.zeros(3), K, np.zeros(5))
print("cv2", cv2.__version__, "projectPoints skew effect:", (p1 - p0).ravel())
