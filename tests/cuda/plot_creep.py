# Plots creep_uniaxial.csv written by zener_reference (run it first).
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("creep_uniaxial.csv")))
t = [0.0] + [float(r["t"]) for r in rows]
s = [0.0] + [100 * float(r["eps_sim"]) for r in rows]
a = [0.0] + [100 * float(r["eps_analytic"]) for r in rows]
e = [0.0] + [100 * float(r["eps_elastic_only"]) for r in rows]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, ax = plt.subplots(figsize=(8, 4.6), dpi=160)
ax.plot(t, e, color="#f47230", lw=2, drawstyle="steps-post")
ax.plot(t, s, color="#257de0", lw=2)
ax.plot(t[::3], a[::3], ls="none", marker="o", ms=4.5, mfc="#ffffff", mec="#191919", mew=1)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
for sp in ["left", "bottom"]:
    ax.spines[sp].set_color("#cccccc")
ax.tick_params(colors="#666666")
ax.grid(axis="y", color="#ececec", lw=0.8)
ax.set_axisbelow(True)
ax.set_xlabel("tiempo (s)", color="#666666")
ax.set_ylabel("deformación axial (%)", color="#666666")
ax.set_xlim(0, t[-1] * 1.36)
ax.set_ylim(0, max(s) * 1.15)
ax.text(t[-1] + 0.5, s[-1] + 0.05, "Zener + flujo\n(este componente)", color="#191919", va="bottom", fontsize=10)
ax.text(t[-1] + 0.5, e[-1], "elástico, mismo E∞\n(TetrahedronFEM)", color="#191919", va="center", fontsize=10)
ax.text(t[-1] + 0.5, s[-1] - 0.12, "○ solución analítica", color="#666666", va="top", fontsize=9.5)
ax.set_title("Fluencia bajo carga constante, ooplasma: E∞ 0.45 kPa, E_M 0.35 kPa, τ_M 4 s, τ_F 90 s",
             fontsize=10.5, color="#191919", loc="left")
fig.text(0.01, 0.01, "Cubo de 48 tetraedros, carga uniaxial, Δt = τ_M/50, Newton con la tangente algorítmica. "
         "Error máximo frente a la analítica: 0.25 %.", fontsize=8.5, color="#666666")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("creep_validation.png")
