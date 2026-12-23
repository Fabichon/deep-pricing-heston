"""Graphiques de l'étude. Une couleur fixe par méthode, le noir pour la référence Monte Carlo."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

COLORS = {"valeur": "#257de0", "diff": "#00b894", "bound": "#6a4ce2", "euler": "#f47230"}
LABELS = {"valeur": "Prix seul", "diff": "Différentiel (prix + dérivées)"}
CONTROL_LABELS = {"conditional": "contrôle gratuit", "exact": "contrôle exact (Fourier)"}
INK, MUTED = "#191919", "#666666"

plt.rcParams.update(
    {
        "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
        "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "legend.frameon": False, "lines.linewidth": 2.0,
    }
)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _french(value: float, _: Any = None) -> str:
    return f"{value:.4g}".replace(".", ",")


def _thousands(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


def plot_study(grid: List[Dict[str, Any]], budgets: Sequence[float], paths: Sequence[int], path: Path) -> None:
    """Erreur sur le test selon le nombre de chemins par option, à temps de simulation fixé."""
    panels = (
        ("Prix (€)", lambda m: m["price"]), ("Delta", lambda m: m["delta"]),
        ("Dérivée en v0 (relative)", lambda m: m["dy_rel"][3]),
        ("Dérivées en κ, θ, ξ, ρ (relative)", lambda m: float(np.mean(m["dy_rel"][4:]))),
    )
    fig, axes = plt.subplots(
        len(budgets), 4, figsize=(17, 4.0 * len(budgets) + 0.6), layout="constrained", squeeze=False, sharex=True, sharey="col"
    )
    for row, budget in zip(axes, budgets):
        for ax, (title, value) in zip(row, panels):
            for kind in ("valeur", "diff"):
                for control, style in (("conditional", "o:"), ("exact", "s-")):
                    cells = [
                        [value(g["metrics"]["all"]) for g in grid
                         if (g["kind"], g["control"], g["n_paths"], g["budget_s"]) == (kind, control, m, budget)]
                        for m in paths
                    ]
                    mean = [float(np.mean(c)) for c in cells]
                    ax.fill_between(paths, [min(c) for c in cells], [max(c) for c in cells], color=COLORS[kind], alpha=0.15, linewidth=0)
                    ax.plot(paths, mean, style, color=COLORS[kind], markersize=6, label=f"{LABELS[kind]}, {CONTROL_LABELS[control]}")
            ax.set(xscale="log", yscale="log")
            ax.set_title(f"{title}, {_french(budget)} s")
            ax.set_xticks(list(paths), [_thousands(m) for m in paths])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(FuncFormatter(_french))
            ax.yaxis.set_minor_formatter(NullFormatter())
        row[0].set_ylabel("Erreur sur le test (log)")
    for ax in axes[-1]:
        ax.set_xlabel("Chemins par option")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=4)
    _save(fig, path)


def plot_sensitivities(spot: np.ndarray, reference: Dict[str, np.ndarray], curves: Dict[str, Dict[str, np.ndarray]], note: str, path: Path) -> None:
    """Sensibilités selon le spot (haut) et écart avec la référence (bas)."""
    panels = (("delta", "Delta"), ("gamma", "Gamma (jamais appris)"), ("v0", "Dérivée en v0"), ("rho", "Dérivée en ρ"))
    fig, axes = plt.subplots(2, 4, figsize=(18, 7.6), sharex=True, layout="constrained")
    for col, (key, title) in enumerate(panels):
        top, bottom = axes[0, col], axes[1, col]
        top.plot(spot, reference[key], color=INK, linewidth=3.2, alpha=0.85, label="Monte Carlo")
        bottom.axhline(0.0, color=INK, linewidth=1.0)
        for kind, curve in curves.items():
            top.plot(spot, curve[key], color=COLORS[kind], linewidth=1.6, label=LABELS[kind])
            bottom.plot(spot, curve[key] - reference[key], color=COLORS[kind], linewidth=1.6)
        top.set_title(title)
        bottom.set_title("Erreur")
        bottom.set_xlabel("Spot S (€)")
    axes[0, 0].set_ylabel("Valeur")
    axes[1, 0].set_ylabel("Réseau − Monte Carlo")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3)
    fig.supxlabel(note, fontsize=9.5, color=MUTED)
    _save(fig, path)


def plot_schemes(schemes: Dict[str, Any], path: Path) -> None:
    """Estimations de la dérivée en v0 par lots indépendants, avec Euler et avec QE."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    for ax, key, title in ((axes[0], "v0", "Dérivée en v0"), (axes[1], "price", "Prix (€)")):
        for name, label, color in (("euler", "Euler tronqué", COLORS["euler"]), ("qe", "QE d'Andersen", COLORS["diff"])):
            values = np.array(schemes[name][key])
            ax.plot(np.arange(1, len(values) + 1), values, "o", color=color, markersize=6, label=label)
        ax.set_xlabel(f"Lot de {_thousands(schemes['n_paths'])} chemins")
        ax.set_title(title)
    axes[0].axhline(schemes["reference_v0"], color=INK, linewidth=1.2, label="Différences finies")
    spread = max(abs(v - schemes["reference_v0"]) for v in schemes["euler"]["v0"])
    if spread > 200:  # quelques lots d'Euler peuvent être très loin : échelle log au-delà de ±100
        axes[0].set_yscale("symlog", linthresh=100)
    low, high = min(schemes["qe"]["price"]), max(schemes["qe"]["price"])
    axes[1].set_ylim(low - 2 * (high - low), high + 2 * (high - low))
    for ax in axes:
        ax.yaxis.set_major_formatter(FuncFormatter(_french))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3)
    _save(fig, path)


def plot_benchmark(bench: Dict[str, Any], path: Path) -> None:
    """Précision du Monte Carlo selon le nombre de chemins, puis temps par option de chaque méthode."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), layout="constrained")
    price, color = bench["comparisons"]["price"], COLORS[bench["kind"]]
    axes[0].plot([c["n_paths"] for c in price["curve"]], [c["price"] for c in price["curve"]], "o-", color=INK, label="Monte Carlo + contrôle exact")
    axes[0].axhline(bench["rmse"]["nn"]["price"], color=color, label=f"Réseau, {LABELS[bench['kind']].lower()}")
    axes[0].axhline(bench["rmse"]["bound"]["price"], color=COLORS["bound"], linestyle="--", label="Borne inférieure (Fourier)")
    axes[0].set(xscale="log", yscale="log", xlabel="Chemins par option", ylabel="RMSE du prix (€, log)")
    axes[0].yaxis.set_major_formatter(FuncFormatter(_french))
    axes[0].set_title("Précision du prix")
    axes[0].legend(loc="upper right")
    rows = []
    for key, name in (("price", "Prix seul"), ("price_and_derivatives", "Prix + 8 dérivées")):
        entry = bench["comparisons"][key]
        rows.append((f"{name}\nréseau", entry["nn_us"], color, ""))
        if key == "price":
            rows.append((f"{name}\nborne Fourier", bench["bound_us"], COLORS["bound"], ""))
        if entry["mc_us"] is not None:
            rows.append((f"{name}\nMonte Carlo", entry["mc_us"], INK, f"  (×{_thousands(entry['speedup'])})"))
    values = [row[1] for row in rows]
    axes[1].barh(range(len(rows)), values, color=[row[2] for row in rows], height=0.6)
    for y, (_, value, _, note) in enumerate(rows):
        axes[1].text(value * 1.2, y, (f"{_thousands(value)} µs" if value >= 100 else f"{value:.2g} µs".replace(".", ",")) + note, va="center")
    axes[1].set_yticks(range(len(rows)), [row[0] for row in rows])
    axes[1].invert_yaxis()
    axes[1].set_xscale("log")
    axes[1].set_xlim(min(values) / 3, max(values) * 1_000)
    axes[1].grid(axis="y", visible=False)
    axes[1].set_xlabel("Temps par option (µs, log)")
    axes[1].set_title("Vitesse (Monte Carlo : à la précision du réseau)")
    _save(fig, path)
