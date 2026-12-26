#!/usr/bin/env python3
"""Generate 3 publication-grade native vector PDF figures for Paper III
(zero external plotting dependencies; pure PDF 1.4 vector primitives + Helvetica):
  1. paper/fig1_king_plot_and_scaling.pdf
     (a) Experimental Yb+ (Counts 2020) King-plot nonlinearity residuals & QFS/Yukawa collinearity
         (with Ca+ Solaro 2020 linear null benchmark)
     (b) Universal Relativistic Nuclear-Moment Scaling Laws: |C_Seltzer(Z)| & |C_QFS(Z)| across Z=20..120
  2. paper/fig2_fifth_force_bounds_and_tradeoff.pdf
     (a) Yukawa Fifth-Force 95% CL Exclusion Bounds & 1 Hz Optical-Clock Reach (100 eV -> 100 MeV)
     (b) High-Z Trade-Off Theorem: 10 MeV Fifth-Force Boost vs. Nuclear Separation Ratio S_5 (Z=20..120)
  3. paper/fig3_casimir_pole_and_bulk_172.pdf
     (a) Finite-Nucleus Regularization of the Z=118.68 Casimir Spin-Orbit Pole (Z=10..172)
     (b) Zero-Parameter 172-Element Relativistic Total Atomic Binding Energy Residuals (Z=10..172)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PAPER = ROOT / "paper"
ALPHA = 1.0 / 137.035999084


class VectorPDF:
    """Minimal native PDF 1.4 vector canvas with Helvetica & Helvetica-Bold."""

    def __init__(self, width: float, height: float):
        self.w = width
        self.h = height
        self.cmds: list[str] = []

    def rgb_stroke(self, r: float, g: float, b: float):
        self.cmds.append(f"{r:.3f} {g:.3f} {b:.3f} RG")

    def rgb_fill(self, r: float, g: float, b: float):
        self.cmds.append(f"{r:.3f} {g:.3f} {b:.3f} rg")

    def lw(self, w: float):
        self.cmds.append(f"{w:.2f} w")

    def dash(self, arr: list[float] | None = None):
        if not arr:
            self.cmds.append("[] 0 d")
        else:
            self.cmds.append("[" + " ".join(f"{x:.1f}" for x in arr) + "] 0 d")

    def rect(self, x: float, y: float, w: float, h: float, stroke=True, fill=False):
        op = "B" if (stroke and fill) else ("f" if fill else "S")
        self.cmds.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re {op}")

    def line(self, x1: float, y1: float, x2: float, y2: float):
        self.cmds.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")

    def polyline(self, pts: list[tuple[float, float]]):
        if len(pts) < 2:
            return
        s = [f"{pts[0][0]:.2f} {pts[0][1]:.2f} m"]
        for x, y in pts[1:]:
            s.append(f"{x:.2f} {y:.2f} l")
        s.append("S")
        self.cmds.append(" ".join(s))

    def polygon(self, pts: list[tuple[float, float]], stroke=False, fill=True):
        if len(pts) < 3:
            return
        s = [f"{pts[0][0]:.2f} {pts[0][1]:.2f} m"]
        for x, y in pts[1:]:
            s.append(f"{x:.2f} {y:.2f} l")
        op = "b" if (stroke and fill) else ("f" if fill else "s")
        s.append(op)
        self.cmds.append(" ".join(s))

    def circle(self, cx: float, cy: float, r: float, stroke=True, fill=True):
        k = 0.55228475 * r
        op = "B" if (stroke and fill) else ("f" if fill else "S")
        self.cmds.append(
            f"{cx+r:.2f} {cy:.2f} m "
            f"{cx+r:.2f} {cy+k:.2f} {cx+k:.2f} {cy+r:.2f} {cx:.2f} {cy+r:.2f} c "
            f"{cx-k:.2f} {cy+r:.2f} {cx-r:.2f} {cy+k:.2f} {cx-r:.2f} {cy:.2f} c "
            f"{cx-r:.2f} {cy-k:.2f} {cx-k:.2f} {cy-r:.2f} {cx:.2f} {cy-r:.2f} c "
            f"{cx+k:.2f} {cy-r:.2f} {cx+r:.2f} {cy-k:.2f} {cx+r:.2f} {cy:.2f} c {op}"
        )

    def diamond(self, cx: float, cy: float, r: float, stroke=True, fill=True):
        self.polygon([(cx, cy + r), (cx + r, cy), (cx, cy - r), (cx - r, cy)], stroke=stroke, fill=fill)

    def square(self, cx: float, cy: float, r: float, stroke=True, fill=True):
        self.rect(cx - r, cy - r, 2 * r, 2 * r, stroke=stroke, fill=fill)

    def clip_rect(self, x: float, y: float, w: float, h: float):
        self.cmds.append(f"q {x:.2f} {y:.2f} {w:.2f} {h:.2f} re W n")

    def unclip(self):
        self.cmds.append("Q")

    def text(self, x: float, y: float, s: str, size: float = 8.0, bold: bool = False, align: str = "left", rotate: float = 0.0):
        esc = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        w_est = sum(0.28 if c in " .,:;iIl1|!()" else (0.72 if c in "MWmw" else 0.54) for c in s) * size
        font = "/F2" if bold else "/F1"
        if rotate == 0.0:
            tx = x - (0.5 * w_est if align == "center" else (w_est if align == "right" else 0.0))
            self.cmds.append(f"BT {font} {size:.1f} Tf 1 0 0 1 {tx:.2f} {y:.2f} Tm ({esc}) Tj ET")
        else:
            rad = math.radians(rotate)
            ca, sa = math.cos(rad), math.sin(rad)
            dx = -(0.5 * w_est if align == "center" else (w_est if align == "right" else 0.0))
            tx = x + dx * ca
            ty = y + dx * sa
            self.cmds.append(f"BT {font} {size:.1f} Tf {ca:.4f} {sa:.4f} {-sa:.4f} {ca:.4f} {tx:.2f} {ty:.2f} Tm ({esc}) Tj ET")

    def save(self, path: Path):
        stream = ("\n".join(self.cmds) + "\n").encode("latin-1")
        objs = [
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
            f"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.1f} {self.h:.1f}] "
            f"/Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>\nendobj\n".encode("ascii"),
            b"4 0 obj\n<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"endstream\nendobj\n",
            b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>\nendobj\n",
            b"6 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>\nendobj\n",
        ]
        out = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for o in objs:
            offsets.append(len(out))
            out.extend(o)
        xref_pos = len(out)
        out.extend(f"xref\n0 {len(objs)+1}\n".encode("ascii"))
        out.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        out.extend(f"trailer\n<< /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(out))


C_NAVY = (0.10, 0.24, 0.56)
C_BLUE = (0.15, 0.44, 0.78)
C_TEAL = (0.06, 0.55, 0.50)
C_RED = (0.78, 0.16, 0.15)
C_ORANGE = (0.85, 0.45, 0.06)
C_PURPLE = (0.48, 0.20, 0.62)
C_GRAY = (0.45, 0.48, 0.52)
C_LGRAY = (0.88, 0.90, 0.92)
C_DARK = (0.12, 0.13, 0.15)


def make_fig1() -> None:
    d1 = json.loads((RESULTS / "01_ca_yb_experimental_king_plot_audit.json").read_text(encoding="utf-8"))
    d4 = json.loads((RESULTS / "04_relativistic_king_plot_scaling_laws.json").read_text(encoding="utf-8"))

    W, H = 504.0, 224.0
    pdf = VectorPDF(W, H)
    pdf.rgb_fill(1, 1, 1)
    pdf.rect(0, 0, W, H, stroke=False, fill=True)

    # ---------------- Panel (a): Yb+ Counts 2020 King-Plot Residuals ----------------
    ax, ay, aw, ah = 46.0, 38.0, 192.0, 160.0
    pdf.rgb_fill(*C_DARK)
    pdf.text(ax, ay + ah + 10.0, "(a) Yb+ King-Plot Nonlinearity (Counts 2020)", size=8.0, bold=True)

    ymin, ymax = -1.95, 2.15
    def ym(v): return ay + (v - ymin) / (ymax - ymin) * ah
    def xm(i): return ax + (i + 0.6) / 4.2 * aw

    # Horizontal grid + zero line
    pdf.lw(0.45)
    for yv in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0):
        yy = ym(yv)
        pdf.rgb_stroke(*(C_GRAY if yv == 0.0 else C_LGRAY))
        pdf.dash([3.0, 2.0] if yv == 0.0 else None)
        pdf.line(ax, yy, ax + aw, yy)
        pdf.dash(None)
        pdf.rgb_fill(*C_DARK)
        pdf.text(ax - 5.0, yy - 2.5, f"{yv:+.1f}", size=6.8, align="right")

    yb = d1["Yb_plus_Counts2020"]
    pairs = yb["pairs"]
    resids = yb["residuals_411_kHz"]
    sigs = yb["sigma_eff_411_kHz"]

    # Zig-zag connector
    pts = [(xm(i), ym(resids[i])) for i in range(4)]
    pdf.rgb_stroke(*C_BLUE)
    pdf.lw(1.1)
    pdf.dash([3.0, 2.0])
    pdf.polyline(pts)
    pdf.dash(None)

    # Points + error bars
    for i in range(4):
        px, py = xm(i), ym(resids[i])
        y_lo, y_hi = ym(resids[i] - sigs[i]), ym(resids[i] + sigs[i])
        pdf.rgb_stroke(*C_NAVY)
        pdf.lw(1.2)
        pdf.line(px, y_lo, px, y_hi)
        pdf.line(px - 3.0, y_lo, px + 3.0, y_lo)
        pdf.line(px - 3.0, y_hi, px + 3.0, y_hi)
        pdf.rgb_fill(*C_RED)
        pdf.circle(px, py, 3.2, stroke=True, fill=True)
        # X-axis pair label
        pdf.rgb_fill(*C_DARK)
        pdf.text(px, ay - 11.0, f"({pairs[i]})", size=6.8, align="center")

    # Annotation boxes inside Panel (a)
    pdf.rgb_fill(0.96, 0.97, 0.99)
    pdf.rgb_stroke(*C_NAVY)
    pdf.lw(0.6)
    pdf.rect(ax + 6.0, ay + ah - 35.0, 134.0, 31.0, stroke=True, fill=True)
    pdf.rgb_fill(*C_DARK)
    pdf.text(ax + 10.0, ay + ah - 12.5, "Linear ODR: chi2 = 8.49 (dof=2)", size=6.3, bold=True)
    pdf.text(ax + 10.0, ay + ah - 21.5, "zeta+ = +2.48 +/- 0.88 kHz (2.8s)", size=6.1)
    pdf.text(ax + 10.0, ay + ah - 30.5, "|cos(QFS)|=0.949, |cos(Yuk)|=0.998", size=6.1)

    pdf.rgb_fill(0.95, 0.99, 0.97)
    pdf.rgb_stroke(*C_TEAL)
    pdf.rect(ax + 6.0, ay + 4.0, 136.0, 21.0, stroke=True, fill=True)
    pdf.rgb_fill(*C_TEAL)
    pdf.text(ax + 10.0, ay + 16.5, "Ca+ Null (Solaro 2020): chi2=1.47", size=6.1, bold=True)
    pdf.rgb_fill(*C_DARK)
    pdf.text(ax + 10.0, ay + 7.5, "Linear to 24 Hz (SM QFS ~ 2.0 Hz)", size=5.9)

    # Panel (a) frame + labels
    pdf.rgb_stroke(*C_DARK)
    pdf.lw(0.8)
    pdf.rect(ax, ay, aw, ah, stroke=True, fill=False)
    pdf.rgb_fill(*C_DARK)
    pdf.text(ax + aw / 2.0, ay - 24.0, "Yb+ Even-Even Isotope Pair (A, A')", size=7.5, align="center")
    pdf.text(14.0, ay + ah / 2.0, "411 nm Linear Residual (kHz)", size=7.5, align="center", rotate=90.0)

    # ---------------- Panel (b): Universal Seltzer & QFS Scaling Laws ----------------
    bx, by, bw, bh = 294.0, 38.0, 198.0, 160.0
    pdf.rgb_fill(*C_DARK)
    pdf.text(bx, by + bh + 10.0, "(b) Universal Dirac Scaling: C_Seltzer & C_QFS", size=8.0, bold=True)

    # Log-log plot: x = (Z*alpha)^2 from 0.015 to 1.0; y = |C| from 8e-4 to 0.35
    lx_min, lx_max = math.log10(0.015), math.log10(1.0)
    ly_min, ly_max = math.log10(8e-4), math.log10(0.35)
    def xmb(v): return bx + (math.log10(v) - lx_min) / (lx_max - lx_min) * bw
    def ymb(v): return by + (math.log10(v) - ly_min) / (ly_max - ly_min) * bh

    pdf.lw(0.45)
    for xv, lbl in [(0.02, "0.02"), (0.05, "0.05"), (0.1, "0.1"), (0.2, "0.2"), (0.5, "0.5"), (1.0, "1.0")]:
        xx = xmb(xv)
        pdf.rgb_stroke(*C_LGRAY)
        pdf.line(xx, by, xx, by + bh)
        pdf.rgb_fill(*C_DARK)
        pdf.text(xx, by - 10.0, lbl, size=6.6, align="center")
    for yv, lbl in [(1e-3, "1e-3"), (3e-3, "3e-3"), (1e-2, "0.01"), (3e-2, "0.03"), (1e-1, "0.10"), (3e-1, "0.30")]:
        yy = ymb(yv)
        pdf.rgb_stroke(*C_LGRAY)
        pdf.line(bx, yy, bx + bw, yy)
        pdf.rgb_fill(*C_DARK)
        pdf.text(bx - 4.0, yy - 2.3, lbl, size=6.6, align="right")

    # Analytic curves
    pdf.clip_rect(bx, by, bw, bh)
    xs_grid = [10 ** (lx_min + i * (lx_max - lx_min) / 80.0) for i in range(81)]
    pts_s = [(xmb(u), ymb((9.0 / 200.0) * u)) for u in xs_grid]
    pts_q = [(xmb(u), ymb((2.0 / 9.0) * u * (1.0 + u / 3.0))) for u in xs_grid]
    pdf.rgb_stroke(*C_TEAL)
    pdf.lw(1.35)
    pdf.polyline(pts_s)
    pdf.rgb_stroke(*C_NAVY)
    pdf.lw(1.35)
    pdf.polyline(pts_q)

    # DKS data points (9 ions)
    ions_sc = d4["universal_scaling_laws"]["ions"]
    label_ions = {"Ca+", "Sr+", "Ba+", "Yb+", "Ra+", "E120+"}
    for row in ions_sc:
        u = row["Za_sq"]
        cs = abs(row["C_Seltzer_DKS"])
        cq = abs(row["C_QFS_DKS"])
        px = xmb(u)
        pdf.rgb_stroke(*C_DARK)
        pdf.lw(0.6)
        pdf.rgb_fill(*C_TEAL)
        pdf.circle(px, ymb(cs), 2.8, stroke=True, fill=True)
        pdf.rgb_fill(*C_RED)
        pdf.diamond(px, ymb(cq), 3.2, stroke=True, fill=True)
        if row["ion"] in label_ions:
            pdf.rgb_fill(*C_DARK)
            dy_off = 5.5 if row["ion"] != "Ra+" else -9.5
            pdf.text(px, ymb(cq) + dy_off, row["ion"], size=6.0, align="center")
    pdf.unclip()

    # Legend in Panel (b) (bottom-right open area)
    lx, ly = bx + 66.0, by + 6.0
    pdf.rgb_fill(1, 1, 1)
    pdf.rgb_stroke(*C_GRAY)
    pdf.lw(0.55)
    pdf.rect(lx, ly, 126.0, 32.0, stroke=True, fill=True)
    pdf.rgb_stroke(*C_NAVY)
    pdf.lw(1.3)
    pdf.line(lx + 6.0, ly + 23.0, lx + 20.0, ly + 23.0)
    pdf.rgb_fill(*C_RED)
    pdf.rgb_stroke(*C_DARK)
    pdf.lw(0.5)
    pdf.diamond(lx + 13.0, ly + 23.0, 2.6, stroke=True, fill=True)
    pdf.rgb_fill(*C_DARK)
    pdf.text(lx + 24.0, ly + 20.5, "|C_QFS|: (2/9)(Za)^2[1+(Za)^2/3]", size=5.9)
    pdf.rgb_stroke(*C_TEAL)
    pdf.lw(1.3)
    pdf.line(lx + 6.0, ly + 10.0, lx + 20.0, ly + 10.0)
    pdf.rgb_fill(*C_TEAL)
    pdf.rgb_stroke(*C_DARK)
    pdf.lw(0.5)
    pdf.circle(lx + 13.0, ly + 10.0, 2.3, stroke=True, fill=True)
    pdf.rgb_fill(*C_DARK)
    pdf.text(lx + 24.0, ly + 7.5, "|C_Seltz|: (9/200)(Za)^2 (6% RMS)", size=5.9)

    pdf.rgb_stroke(*C_DARK)
    pdf.lw(0.8)
    pdf.rect(bx, by, bw, bh, stroke=True, fill=False)
    pdf.rgb_fill(*C_DARK)
    pdf.text(bx + bw / 2.0, by - 24.0, "Relativistic Nuclear Coupling (Z alpha)^2", size=7.5, align="center")
    pdf.text(258.0, by + bh / 2.0, "Dimensionless Ratio |R_rms^2 (C/F_2)|", size=7.5, align="center", rotate=90.0)

    pdf.save(PAPER / "fig1_king_plot_and_scaling.pdf")


def make_fig2() -> None:
    d2 = json.loads((RESULTS / "02_dks_king_plot_moments_and_fifth_force.json").read_text(encoding="utf-8"))
    d4 = json.loads((RESULTS / "04_relativistic_king_plot_scaling_laws.json").read_text(encoding="utf-8"))

    W, H = 504.0, 224.0
    pdf = VectorPDF(W, H)
    pdf.rgb_fill(1, 1, 1)
    pdf.rect(0, 0, W, H, stroke=False, fill=True)

    # ---------------- Panel (a): Yukawa 95% CL Bounds & 1 Hz Clock Reach ----------------
    ax, ay, aw, ah = 46.0, 38.0, 198.0, 160.0
    pdf.rgb_fill(*C_DARK)
    pdf.text(ax, ay + ah + 10.0, "(a) Yukawa Bounds & 1 Hz Optical-Clock Reach", size=8.0, bold=True)

    lx_min, lx_max = 2.0, 8.0      # log10(m_phi / eV): 100 eV -> 100 MeV
    ly_min, ly_max = -17.5, -6.5   # log10(|y_e y_n| / 4*pi)
    def xm(lm): return ax + (lm - lx_min) / (lx_max - lx_min) * aw
    def ym(lv): return ay + (lv - ly_min) / (ly_max - ly_min) * ah

    pdf.lw(0.45)
    for lm, lbl in [(2, "100eV"), (3, "1keV"), (4, "10keV"), (5, "100keV"), (6, "1MeV"), (7, "10MeV"), (8, "100MeV")]:
        xx = xm(lm)
        pdf.rgb_stroke(*C_LGRAY)
        pdf.line(xx, ay, xx, ay + ah)
        pdf.rgb_fill(*C_DARK)
        pdf.text(xx, ay - 10.0, lbl, size=6.0, align="center")
    for lv in (-17, -15, -13, -11, -9, -7):
        yy = ym(lv)
        pdf.rgb_stroke(*C_LGRAY)
        pdf.line(ax, yy, ax + aw, yy)
        pdf.rgb_fill(*C_DARK)
        pdf.text(ax - 4.0, yy - 2.3, f"1e{lv}", size=6.4, align="right")

    mkeys = ["1e+02_eV", "1e+03_eV", "1e+04_eV", "1e+05_eV", "1e+06_eV", "1e+07_eV", "1e+08_eV"]
    lms = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]

    # Collect curves
    ca_exp = [math.log10(d2["Ca_plus_Solaro2020_95CL_bounds_yeyn_4pi"][mk]) for mk in mkeys]
    pair_map = {}
    for kp in d2["king_plot_pairs"]:
        if kp["ion"] == "Yb+" and "369nm" in kp["pair"]:
            pair_map["Yb+"] = [math.log10(kp["Reach_1Hz_yeyn_4pi"][mk]) for mk in mkeys]
        elif kp["ion"] == "Th3+" and "7p1/2" in kp["pair"]:
            pair_map["Th3+"] = [math.log10(kp["Reach_1Hz_yeyn_4pi"][mk]) for mk in mkeys]
        elif kp["ion"] == "E120+" and "8p1/2" in kp["pair"]:
            pair_map["E120+"] = [math.log10(kp["Reach_1Hz_yeyn_4pi"][mk]) for mk in mkeys]
        elif kp["ion"] == "Fl":
            pair_map["Fl"] = [math.log10(kp["Reach_1Hz_yeyn_4pi"][mk]) for mk in mkeys]

    pdf.clip_rect(ax, ay, aw, ah)
    # Shaded excluded region above Ca+ experimental curve
    poly_ca = [(xm(lms[0]), ay + ah)] + [(xm(lms[i]), ym(ca_exp[i])) for i in range(7)] + [(xm(lms[-1]), ay + ah)]
    pdf.rgb_fill(0.97, 0.90, 0.90)
    pdf.polygon(poly_ca, stroke=False, fill=True)

    curves = [
        (ca_exp, C_RED, 1.6, None, "Ca+ Exp (24 Hz)"),
        (pair_map["Yb+"], C_ORANGE, 1.25, [4.0, 2.0], "Yb+ 1 Hz (369/436)"),
        (pair_map["Th3+"], C_TEAL, 1.25, [3.0, 1.5], "Th3+ 1 Hz (5f/7p)"),
        (pair_map["E120+"], C_BLUE, 1.25, [2.0, 1.5], "E120+ 1 Hz (7d/8p)"),
        (pair_map["Fl"], C_NAVY, 1.4, None, "Fl 1 Hz (7s/7p)"),
    ]
    for vals, col, lw_v, dsh, _ in curves:
        pts = [(xm(lms[i]), ym(vals[i])) for i in range(7)]
        pdf.rgb_stroke(*col)
        pdf.lw(lw_v)
        pdf.dash(dsh)
        pdf.polyline(pts)
        pdf.dash(None)
        for px, py in pts:
            pdf.rgb_fill(*col)
            pdf.circle(px, py, 2.0, stroke=False, fill=True)
    pdf.unclip()

    # Legend box in Panel (a) (top-left inside excluded space -> clean white box)
    lx, ly = ax + 5.0, ay + ah - 58.0
    pdf.rgb_fill(1, 1, 1)
    pdf.rgb_stroke(*C_GRAY)
    pdf.lw(0.55)
    pdf.rect(lx, ly, 98.0, 54.0, stroke=True, fill=True)
    for idx, (_, col, lw_v, dsh, lbl) in enumerate(curves):
        cy = ly + 46.5 - idx * 10.0
        pdf.rgb_stroke(*col)
        pdf.lw(lw_v)
        pdf.dash(dsh)
        pdf.line(lx + 5.0, cy, lx + 19.0, cy)
        pdf.dash(None)
        pdf.rgb_fill(*C_DARK)
        pdf.text(lx + 23.0, cy - 2.3, lbl, size=5.9)

    pdf.rgb_stroke(*C_DARK)
    pdf.lw(0.8)
    pdf.rect(ax, ay, aw, ah, stroke=True, fill=False)
    pdf.rgb_fill(*C_DARK)
    pdf.text(ax + aw / 2.0, ay - 24.0, "Scalar Mediator Mass m_phi", size=7.5, align="center")
    pdf.text(13.0, ay + ah / 2.0, "Coupling Bound |y_e y_n| / (4 pi)", size=7.5, align="center", rotate=90.0)

    # ---------------- Panel (b): High-Z Boost vs Separation Ratio S_5 ----------------
    bx, by, bw, bh = 294.0, 38.0, 198.0, 160.0
    pdf.rgb_fill(*C_DARK)
    pdf.text(bx, by + bh + 10.0, "(b) High-Z Boost vs. Nuclear Separation S_5", size=8.0, bold=True)

    # x = Z (15 to 126); y = log10(Factor relative to Ca+) from -2.2 to +6.1
    zmin, zmax = 15.0, 126.0
    lf_min, lf_max = -2.2, 6.1
    def xmb(z): return bx + (z - zmin) / (zmax - zmin) * bw
    def ymb(lf): return by + (lf - lf_min) / (lf_max - lf_min) * bh

    pdf.lw(0.45)
    for zv in (20, 40, 60, 80, 100, 120):
        xx = xmb(zv)
        pdf.rgb_stroke(*C_LGRAY)
        pdf.line(xx, by, xx, by + bh)
        pdf.rgb_fill(*C_DARK)
        pdf.text(xx, by - 10.0, str(zv), size=6.6, align="center")
    for lv, lbl in [(-2, "0.01x"), (-1, "0.1x"), (0, "1x"), (1, "10x"), (2, "10^2x"), (3, "10^3x"), (4, "10^4x"), (5, "10^5x")]:
        yy = ymb(lv)
        pdf.rgb_stroke(*(C_GRAY if lv == 0 else C_LGRAY))
        pdf.dash([2.5, 2.0] if lv == 0 else None)
        pdf.line(bx, yy, bx + bw, yy)
        pdf.dash(None)
        pdf.rgb_fill(*C_DARK)
        pdf.text(bx - 4.0, yy - 2.3, lbl, size=6.3, align="right")

    ladder = d4["s_to_p12_dirac_tradeoff_ladder"]
    pts_boost = [(xmb(r["Z"]), ymb(math.log10(r["Boost_10MeV_vs_Ca"]))) for r in ladder]
    pts_s5 = [(xmb(r["Z"]), ymb(math.log10(r["S5_ratio_vs_Ca"]))) for r in ladder]

    pdf.clip_rect(bx, by, bw, bh)
    pdf.rgb_stroke(*C_RED)
    pdf.lw(1.5)
    pdf.polyline(pts_boost)
    pdf.rgb_stroke(*C_TEAL)
    pdf.lw(1.5)
    pdf.dash([4.0, 2.0])
    pdf.polyline(pts_s5)
    pdf.dash(None)

    for r in ladder:
        px = xmb(r["Z"])
        py_b = ymb(math.log10(r["Boost_10MeV_vs_Ca"]))
        py_s = ymb(math.log10(r["S5_ratio_vs_Ca"]))
        pdf.rgb_stroke(*C_DARK)
        pdf.lw(0.55)
        pdf.rgb_fill(*C_RED)
        pdf.circle(px, py_b, 2.7, stroke=True, fill=True)
        pdf.rgb_fill(*C_TEAL)
        pdf.square(px, py_s, 2.5, stroke=True, fill=True)
        if r["ion"] in ("Ca+", "Yb+", "Th3+", "Fl", "E120+"):
            pdf.rgb_fill(*C_DARK)
            offsets = {
                "Ca+": (2.0, 5.5),
                "Yb+": (0.0, 6.0),
                "Th3+": (11.0, -7.5),
                "Fl": (-10.0, -2.0),
                "E120+": (-2.0, -10.5),
            }
            dx, dy = offsets[r["ion"]]
            pdf.text(px + dx, py_b + dy, r["ion"], size=6.0, align="center")
    # Highlight Yb+ local optimum on S_5 curve
    yb_row = [r for r in ladder if r["ion"] == "Yb+"][0]
    pdf.rgb_fill(*C_TEAL)
    pdf.text(xmb(70), ymb(math.log10(yb_row["S5_ratio_vs_Ca"])) + 5.5, "Yb+ (0.47x)", size=5.9, bold=True, align="center")
    pdf.unclip()

    # Legend in Panel (b) (top-left)
    lx, ly = bx + 5.0, by + bh - 33.0
    pdf.rgb_fill(1, 1, 1)
    pdf.rgb_stroke(*C_GRAY)
    pdf.lw(0.55)
    pdf.rect(lx, ly, 128.0, 29.0, stroke=True, fill=True)
    pdf.rgb_stroke(*C_RED)
    pdf.lw(1.4)
    pdf.line(lx + 5.0, ly + 21.0, lx + 19.0, ly + 21.0)
    pdf.rgb_fill(*C_DARK)
    pdf.text(lx + 23.0, ly + 18.5, "Raw Boost |dD(10MeV)| / Ca+", size=5.9)
    pdf.rgb_stroke(*C_TEAL)
    pdf.lw(1.4)
    pdf.dash([4.0, 2.0])
    pdf.line(lx + 5.0, ly + 9.0, lx + 19.0, ly + 9.0)
    pdf.dash(None)
    pdf.rgb_fill(*C_DARK)
    pdf.text(lx + 23.0, ly + 6.5, "Separation S_5 = |dD|/|dF_4|", size=5.9)

    pdf.rgb_stroke(*C_DARK)
    pdf.lw(0.8)
    pdf.rect(bx, by, bw, bh, stroke=True, fill=False)
    pdf.rgb_fill(*C_DARK)
    pdf.text(bx + bw / 2.0, by - 24.0, "Atomic Number Z", size=7.5, align="center")
    pdf.text(258.0, by + bh / 2.0, "Factor Relative to Ca+ (log scale)", size=7.5, align="center", rotate=90.0)

    pdf.save(PAPER / "fig2_fifth_force_bounds_and_tradeoff.pdf")


def make_fig3() -> None:
    d3 = json.loads((RESULTS / "03_finite_nucleus_casimir_spin_orbit_and_bulk.json").read_text(encoding="utf-8"))

    W, H = 504.0, 224.0
    pdf = VectorPDF(W, H)
    pdf.rgb_fill(1, 1, 1)
    pdf.rect(0, 0, W, H, stroke=False, fill=True)

    # ---------------- Panel (a): Casimir Spin-Orbit Pole Regularization ----------------
    ax, ay, aw, ah = 46.0, 38.0, 198.0, 160.0
    pdf.rgb_fill(*C_DARK)
    pdf.text(ax, ay + ah + 10.0, "(a) Finite-Nucleus Casimir Pole Regularization", size=8.0, bold=True)

    zmin, zmax = 8.0, 175.0
    ly_min, ly_max = math.log10(0.9), math.log10(300.0)
    def xm(z): return ax + (z - zmin) / (zmax - zmin) * aw
    def ym(v): return ay + (math.log10(v) - ly_min) / (ly_max - ly_min) * ah

    pdf.lw(0.45)
    for zv in (20, 50, 80, 118, 137, 172):
        xx = xm(zv)
        pdf.rgb_stroke(*C_LGRAY)
        pdf.line(xx, ay, xx, ay + ah)
        pdf.rgb_fill(*C_DARK)
        pdf.text(xx, ay - 10.0, str(zv), size=6.2, align="center")
    for yv in (1, 3, 10, 30, 100, 300):
        yy = ym(yv)
        pdf.rgb_stroke(*C_LGRAY)
        pdf.line(ax, yy, ax + aw, yy)
        pdf.rgb_fill(*C_DARK)
        pdf.text(ax - 4.0, yy - 2.3, str(yv), size=6.5, align="right")

    pdf.clip_rect(ax, ay, aw, ah)
    # Vertical asymptote at Z = 118.68
    x_pole = xm(118.68)
    pdf.rgb_stroke(*C_RED)
    pdf.lw(0.9)
    pdf.dash([2.5, 2.0])
    pdf.line(x_pole, ay, x_pole, ay + ah)
    pdf.dash(None)

    # Point-nucleus Casimir curve (fine Z up to 118.2)
    pts_pt = []
    for zi in range(10, 119):
        x = zi * ALPHA
        g = math.sqrt(1.0 - x * x)
        val = 3.0 / (g * (4.0 * g * g - 1.0))
        if val <= 350.0:
            pts_pt.append((xm(zi), ym(val)))
    pdf.rgb_stroke(*C_RED)
    pdf.lw(1.4)
    pdf.polyline(pts_pt)

    # Squared-pole [1 + (Za)^2]^2 (Z = 10 -> 172)
    pts_sq = [(xm(zi), ym((1.0 + (zi * ALPHA) ** 2) ** 2)) for zi in range(10, 173, 2)]
    pdf.rgb_stroke(*C_TEAL)
    pdf.lw(1.4)
    pdf.dash([4.0, 2.0])
    pdf.polyline(pts_sq)
    pdf.dash(None)

    # Exact finite-nucleus Dirac H_r^FN(2p) points from Exp 03
    curve_p = d3["finite_nucleus_casimir_curves"]["p_shell_l1"]
    pts_fn = [(xm(r["Z"]), ym(r["H_r_FN_2p"])) for r in curve_p]
    pdf.rgb_stroke(*C_NAVY)
    pdf.lw(1.5)
    pdf.polyline(pts_fn)
    for r in curve_p:
        pdf.rgb_fill(*C_NAVY)
        pdf.circle(xm(r["Z"]), ym(r["H_r_FN_2p"]), 2.0, stroke=False, fill=True)

    # Pole label
    pdf.rgb_fill(*C_RED)
    pdf.text(x_pole + 3.0, ay + ah - 18.0, "Casimir Pole", size=6.2, bold=True)
    pdf.text(x_pole + 3.0, ay + ah - 27.0, "Z = 118.68", size=6.2, bold=True)
    pdf.unclip()

    # Legend Panel (a) (top-left)
    lx, ly = ax + 5.0, ay + ah - 43.0
    pdf.rgb_fill(1, 1, 1)
    pdf.rgb_stroke(*C_GRAY)
    pdf.lw(0.55)
    pdf.rect(lx, ly, 102.0, 39.0, stroke=True, fill=True)
    items_a = [
        (C_RED, None, "Point Casimir (411% RMS)"),
        (C_NAVY, None, "Exact FN-Dirac (13.5%)"),
        (C_TEAL, [4.0, 2.0], "[1+(Za)^2]^2 (14.2%)"),
    ]
    for idx, (col, dsh, lbl) in enumerate(items_a):
        cy = ly + 31.0 - idx * 11.0
        pdf.rgb_stroke(*col)
        pdf.lw(1.4)
        pdf.dash(dsh)
        pdf.line(lx + 5.0, cy, lx + 18.0, cy)
        pdf.dash(None)
        pdf.rgb_fill(*C_DARK)
        pdf.text(lx + 21.0, cy - 2.3, lbl, size=5.8)

    pdf.rgb_stroke(*C_DARK)
    pdf.lw(0.8)
    pdf.rect(ax, ay, aw, ah, stroke=True, fill=False)
    pdf.rgb_fill(*C_DARK)
    pdf.text(ax + aw / 2.0, ay - 24.0, "Atomic Number Z", size=7.5, align="center")
    pdf.text(14.0, ay + ah / 2.0, "Relativistic Spin-Orbit Factor H_r(Z)", size=7.5, align="center", rotate=90.0)

    # ---------------- Panel (b): 172-Element Zero-Param Total Energy Residuals ----------------
    bx, by, bw, bh = 294.0, 38.0, 198.0, 160.0
    pdf.rgb_fill(*C_DARK)
    pdf.text(bx, by + bh + 10.0, "(b) 172-Element Zero-Parameter Energy Law", size=8.0, bold=True)

    ymin_b, ymax_b = -58.0, 12.0
    def xmb(z): return bx + (z - 8.0) / (175.0 - 8.0) * bw
    def ymb(v): return by + (v - ymin_b) / (ymax_b - ymin_b) * bh

    pdf.lw(0.45)
    for zv in (20, 50, 80, 92, 118, 137, 172):
        xx = xmb(zv)
        pdf.rgb_stroke(*C_LGRAY)
        pdf.line(xx, by, xx, by + bh)
        pdf.rgb_fill(*C_DARK)
        pdf.text(xx, by - 10.0, str(zv), size=6.0, align="center")
    for yv in (-50, -40, -30, -20, -10, 0, 10):
        yy = ymb(yv)
        pdf.rgb_stroke(*(C_GRAY if yv == 0 else C_LGRAY))
        pdf.dash([2.5, 2.0] if yv == 0 else None)
        pdf.line(bx, yy, bx + bw, yy)
        pdf.dash(None)
        pdf.rgb_fill(*C_DARK)
        pdf.text(bx - 4.0, yy - 2.3, f"{yv:+d}%", size=6.4, align="right")

    atlas = [a for a in d3["bulk_172_element_dks_audit"]["atlas_compact"] if a["Z"] >= 10]
    pts_nr = []
    pts_rel = []
    for a in atlas:
        z = float(a["Z"])
        e_dks = -float(a["E_tot_ha"])
        e_nr = 0.768745 * (z ** (7.0 / 3.0)) - 0.5 * (z ** 2) + 0.2699 * (z ** (5.0 / 3.0))
        e_rel = e_nr + (1.0 / 3.0) * (z ** 4) * (ALPHA ** 2) * ((1.0 + (z * ALPHA) ** 2) ** 2)
        err_nr = 100.0 * (e_nr - e_dks) / e_dks
        err_rel = 100.0 * (e_rel - e_dks) / e_dks
        pts_nr.append((xmb(z), ymb(err_nr)))
        pts_rel.append((xmb(z), ymb(err_rel)))

    pdf.clip_rect(bx, by, bw, bh)
    # Shaded +/- 5% target band
    pdf.rgb_fill(0.92, 0.97, 0.95)
    pdf.rect(bx, ymb(-5.0), bw, ymb(5.0) - ymb(-5.0), stroke=False, fill=True)
    # Vertical separator Z = 92 (natural vs superheavy)
    pdf.rgb_stroke(*C_GRAY)
    pdf.lw(0.7)
    pdf.dash([2.0, 2.0])
    pdf.line(xmb(92.0), by, xmb(92.0), by + bh)
    pdf.dash(None)

    pdf.rgb_stroke(*C_RED)
    pdf.lw(1.4)
    pdf.dash([4.0, 2.0])
    pdf.polyline(pts_nr)
    pdf.dash(None)

    pdf.rgb_stroke(*C_NAVY)
    pdf.lw(1.6)
    pdf.polyline(pts_rel)
    pdf.unclip()

    # Legend in Panel (b) (bottom-left open area)
    lx, ly = bx + 6.0, by + 6.0
    pdf.rgb_fill(1, 1, 1)
    pdf.rgb_stroke(*C_GRAY)
    pdf.lw(0.55)
    pdf.rect(lx, ly, 126.0, 40.0, stroke=True, fill=True)
    pdf.rgb_stroke(*C_NAVY)
    pdf.lw(1.5)
    pdf.line(lx + 5.0, ly + 31.0, lx + 18.0, ly + 31.0)
    pdf.rgb_fill(*C_DARK)
    pdf.text(lx + 21.0, ly + 28.5, "Zero-Param Rel (2.89% RMS)", size=5.9, bold=True)
    pdf.rgb_stroke(*C_RED)
    pdf.lw(1.4)
    pdf.dash([4.0, 2.0])
    pdf.line(lx + 5.0, ly + 19.0, lx + 18.0, ly + 19.0)
    pdf.dash(None)
    pdf.rgb_fill(*C_DARK)
    pdf.text(lx + 21.0, ly + 16.5, "Non-Rel LSSS (19.45% RMS)", size=5.9)
    pdf.rgb_fill(*C_TEAL)
    pdf.text(lx + 6.0, ly + 5.5, "I_S = 5.31 +/- 0.16 nats | 8p SO = 111 eV", size=5.5)

    pdf.rgb_stroke(*C_DARK)
    pdf.lw(0.8)
    pdf.rect(bx, by, bw, bh, stroke=True, fill=False)
    pdf.rgb_fill(*C_DARK)
    pdf.text(bx + bw / 2.0, by - 24.0, "Atomic Number Z (Z = 10 -> 172)", size=7.5, align="center")
    pdf.text(258.0, by + bh / 2.0, "Binding Energy Residual (%)", size=7.5, align="center", rotate=90.0)

    pdf.save(PAPER / "fig3_casimir_pole_and_bulk_172.pdf")


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated all 3 vector PDF figures in paper/ successfully!")


if __name__ == "__main__":
    main()
