"""
Étude complète : à temps de calcul égal, vaut-il mieux peu d'options bien pricées, ou beaucoup d'options à un seul
chemin avec leurs dérivées ?

Chaque budget de simulation est réparti entre nombre d'options et chemins par option. Les deux réseaux disposent du
même temps, en simulation comme en entraînement : celui qui n'apprend que les prix voit donc plus de chemins et fait
plus de mises à jour.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

import plots
from benchmark import PATH_GRID, median_seconds, rmse, run_benchmark
from heston import NAMES, feller_ok, sample_parameters, simulate, simulate_euler
from model import KINDS, Job, predict, run_job, run_jobs
from monte_carlo import monte_carlo, path_labels

QUICK_DIR = Path("quick_results")
MAX_LABEL_VALUES = 2_000_000_000  # 8 Go par jeu de données : 9 valeurs par option, ou 17 avec les dérivées
HARD_CASE = {"T": 1.0, "r": 0.03, "v0": 0.0625, "kappa": 2.0, "theta": 0.0625, "xi": 0.8, "rho": -0.8}


@dataclass(frozen=True)
class Config:
    budgets_s: Tuple[float, ...] = (1.0, 10.0)
    paths: Tuple[int, ...] = (1, 10, 100, 1_000, 10_000)
    seeds: Tuple[int, ...] = (42, 43, 44)
    n_updates: int = 20_000  # réseau différentiel ; l'autre en fait plus, à temps égal
    batch_size: int = 4_096
    final_budget_s: float = 100.0
    final_updates: int = 100_000
    n_val: int = 1_000
    val_paths: int = 100_000
    n_test: int = 2_000
    test_paths: int = 500_000
    n_timed: int = 1_000_000
    n_timed_mc: int = 1_000
    path_grid: Tuple[int, ...] = PATH_GRID
    scheme_batches: int = 30
    scheme_paths: int = 100_000


FULL = Config()
QUICK = Config(
    budgets_s=(1.0,), paths=(1, 100), seeds=(42,), n_updates=2_000, final_budget_s=5.0,
    final_updates=5_000, n_val=300, val_paths=20_000, n_test=500, test_paths=40_000, n_timed=200_000, n_timed_mc=200,
    path_grid=(100, 500, 2_000), scheme_batches=10, scheme_paths=20_000,
)
TINY = Config(  # tests automatiques, sans GPU
    budgets_s=(0.2,), paths=(1, 50), seeds=(42,), n_updates=30, batch_size=256, final_budget_s=0.3,
    final_updates=40, n_val=30, val_paths=300, n_test=40, test_paths=500, n_timed=2_000, n_timed_mc=10,
    path_grid=(50, 200), scheme_batches=3, scheme_paths=1_000,
)
TUNING = {
    "valeur": [{"beta": beta, "lr": lr} for beta in (1.0, 5.0) for lr in (2e-3, 5e-3)],
    "diff": [{"beta": beta, "lam": lam} for beta in (1.0, 5.0) for lam in (0.1, 1.0)],
}


def metrics(out: Dict[str, torch.Tensor], reference: Dict[str, torch.Tensor], mask: torch.Tensor) -> Dict[str, Any]:
    """RMSE du prix, de Delta et de Gamma, et RMSE de chaque dérivée rapportée à son amplitude."""
    truth = reference["dy"][mask]
    relative = (out["dy"][mask].double() - truth).pow(2).mean(0).sqrt() / truth.pow(2).mean(0).sqrt()
    result: Dict[str, Any] = {key: rmse(out[key][mask], reference[key][mask]) for key in ("price", "delta", "gamma")}
    gamma = reference["gamma"][mask]
    result["gamma_r2"] = 1.0 - result["gamma"] ** 2 / float(gamma.var())
    result["dy_rel"] = relative.tolist()
    return result


def evaluate(model: torch.nn.Module, p: torch.Tensor, reference: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """Erreurs sur tout le test, puis selon que la condition de Feller est respectée ou non."""
    out, ok = predict(model, p, gamma=True), feller_ok(p)
    masks = {"all": torch.ones_like(ok), "feller_ok": ok, "feller_violated": ~ok}
    return {name: metrics(out, reference, mask) for name, mask in masks.items()}


def label_cost(kind: str, control: str, n_paths: int, device: torch.device) -> float:
    """Temps mesuré de génération d'un label, en secondes par option."""
    on_gpu = device.type == "cuda"
    n = max(20, (2_000_000 if on_gpu else 20_000) // n_paths)
    if control == "exact":
        n = min(n, 20_000 if on_gpu else 200)
    p = sample_parameters(n, torch.Generator(device).manual_seed(5), device)
    return median_seconds(lambda: path_labels(p, n_paths, 5, kind == "diff", control), device, 3) / n


def update_cost(kind: str, cfg: Config, validation: Dict[str, torch.Tensor], device: torch.device) -> float:
    """Temps mesuré d'une mise à jour du réseau, en secondes."""
    n = 1_500 if device.type == "cuda" else 20
    job = Job(kind, "conditional", 5, 10_000, 1, n, batch_size=cfg.batch_size)
    run_job(job, validation, device, n_evals=1)
    return run_job(job, validation, device, n_evals=1)[1]["train_time_s"] / n


def scheme_comparison(cfg: Config, device: torch.device) -> Dict[str, Any]:
    """Prix et dérivée en v0 par lots indépendants, avec Euler (4 sous-pas) et avec QE, quand Feller est violée."""
    base = torch.tensor([0.0, *HARD_CASE.values()], device=device)
    n, j = cfg.scheme_paths, NAMES.index("v0")
    result: Dict[str, Any] = {"n_paths": n, "euler": {"price": [], "v0": []}, "qe": {"price": [], "v0": []}}
    differences = []
    for batch in range(cfg.scheme_batches):
        generator = torch.Generator(device).manual_seed(900 + batch)
        for name, steps, scheme in (("euler", 200, simulate_euler), ("qe", 50, lambda p, z: simulate(p, z)[0])):
            z = torch.randn(steps, 2, n, device=device, generator=generator)
            leaf = base.expand(n, 8).clone().requires_grad_(True)
            payoff = scheme(leaf, z)
            grad = torch.autograd.grad(payoff.sum(), leaf)[0]
            result[name]["price"].append(float(payoff.detach().double().mean()))
            result[name]["v0"].append(float(grad[:, j].double().mean()))
            if name == "qe":
                h = 0.02 * float(base[j])
                shift = torch.zeros(8, device=device)
                shift[j] = h
                with torch.no_grad():
                    up, down = scheme((base + shift).expand(n, 8), z), scheme((base - shift).expand(n, 8), z)
                differences.append(float((up.double() - down.double()).mean()) / (2 * h))
    result["reference_v0"] = float(np.mean(differences))
    return result


def sensitivity_curves(models: Dict[str, torch.nn.Module], n_paths: int, device: torch.device) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """Sensibilités le long du spot pour le cas difficile, référence et réseaux."""
    spot = np.linspace(65.0, 155.0, 61)
    p = torch.tensor([[float(np.log(s / 100.0)), *HARD_CASE.values()] for s in spot], dtype=torch.float32, device=device)

    def pick(out: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
        columns = {"delta": out["delta"], "gamma": out["gamma"], "v0": out["dy"][:, 3], "rho": out["dy"][:, 7]}
        return {key: value.double().cpu().numpy() for key, value in columns.items()}

    reference = pick(monte_carlo(p, n_paths, 31, gamma=True))
    return spot, reference, {kind: pick(predict(model, p, gamma=True)) for kind, model in models.items()}


def run_study(save_dir: Path | None = None, quick: bool = False) -> Dict[str, Any]:
    """
    Exécute toute l'étude, écrit les quatre graphiques et `results_summary.json`, et renvoie le résumé.
    Par défaut, le mode réduit écrit dans `quick_results/` pour ne pas écraser les résultats publiés.
    """
    cfg = QUICK if quick else FULL
    save_dir = Path(save_dir or (QUICK_DIR if quick else "."))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hardware = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    started = time.perf_counter()
    print(f"PyTorch {torch.__version__} sur {hardware}, mode {'réduit' if quick else 'complet'}", flush=True)

    # 1. Références précises, jamais comptées dans les budgets : validation pour les choix, test pour les résultats
    p_val = sample_parameters(cfg.n_val, torch.Generator(device).manual_seed(1), device)
    p_test = sample_parameters(cfg.n_test, torch.Generator(device).manual_seed(2), device)
    val_mc = monte_carlo(p_val, cfg.val_paths, 11, derivatives=True)
    validation = {"p": p_val, "price": val_mc["price"].float(), "dy": val_mc["dy"].float()}
    reference = monte_carlo(p_test, cfg.test_paths, 12, gamma=True)
    print(f"Références : erreur standard moyenne {float(reference['price_se'].mean()):.4f} € sur le test", flush=True)

    # 2. Étalonnage : temps par label et par mise à jour, mesurés sur ce GPU
    cells = [(c, m) for c in ("conditional", "exact") for m in cfg.paths] + [("none", 1)]
    costs = {(k, c, m): label_cost(k, c, m, device) for k in KINDS for c, m in cells}
    update_s = {kind: update_cost(kind, cfg, validation, device) for kind in KINDS}
    ratio = max(1.0, round(update_s["diff"] / update_s["valeur"], 1))
    print(f"Une mise à jour différentielle coûte {ratio} fois plus : l'autre réseau en fait {ratio} fois plus", flush=True)

    def make_job(kind: str, control: str, m: int, budget: float, seed: int, updates: int, **settings: float) -> Job:
        n_updates = updates if kind == "diff" else int(ratio * updates)
        affordable = int(budget / costs[(kind, control, m)])
        useful = n_updates * cfg.batch_size  # inutile de générer ce qui ne sera pas vu
        storable = MAX_LABEL_VALUES // (17 if kind == "diff" else 9)
        n_options = max(20, min(affordable, useful, storable))
        return Job(kind, control, seed, n_options, m, n_updates, batch_size=cfg.batch_size, **settings)

    done: Dict[Job, Tuple[torch.nn.Module, Dict[str, Any]]] = {}

    def train_all(jobs: Sequence[Job]) -> List[Tuple[torch.nn.Module, Dict[str, Any]]]:
        """Entraîne les jobs, sans refaire ceux qui l'ont déjà été."""
        missing = [job for job in dict.fromkeys(jobs) if job not in done]
        if missing:
            done.update(zip(missing, run_jobs(missing, validation)))
        return [done[job] for job in jobs]

    # 3. Réglage sur la validation : quatre essais par réseau et par répartition, car le meilleur poids des dérivées
    #    dépend du bruit des labels
    print("\nRéglage", flush=True)
    splits = [(c, m) for c in ("conditional", "exact") for m in cfg.paths]
    trials = [(kind, split, s) for kind in KINDS for split in splits for s in TUNING[kind]]
    top_budget = max(cfg.budgets_s)
    outcomes = train_all([make_job(kind, *split, top_budget, cfg.seeds[0], cfg.n_updates, **s) for kind, split, s in trials])
    tuning = [
        {"kind": kind, "control": split[0], "n_paths": split[1], **s,
         "val_price_rmse": history["val_price_rmse"], "early_stopped": history["early_stopped"]}
        for (kind, split, s), (_, history) in zip(trials, outcomes)
    ]
    chosen: Dict[Tuple[str, str, int], Dict[str, float]] = {}
    for kind in KINDS:
        for split in splits:
            rows = [t for t in tuning if (t["kind"], t["control"], t["n_paths"]) == (kind, *split)]
            best = min(rows, key=lambda t: t["val_price_rmse"])
            chosen[(kind, *split)] = {key: best[key] for key in ("beta", "lr", "lam") if key in best}
        chosen[(kind, "none", 1)] = chosen[(kind, "conditional", 1)]

    # 4. Grille : budget x chemins par option x contrôle x réseau x graine
    print("\nGrille", flush=True)
    keys = [
        (kind, control, m, budget, seed)
        for budget in cfg.budgets_s for control in ("conditional", "exact") for m in cfg.paths for kind in KINDS for seed in cfg.seeds
    ]
    keys += [(kind, "none", 1, top_budget, seed) for kind in KINDS for seed in cfg.seeds]
    jobs = [make_job(k, c, m, b, seed, cfg.n_updates, **chosen[(k, c, m)]) for k, c, m, b, seed in keys]
    grid = []
    for (kind, control, m, budget, seed), job, (model, history) in zip(keys, jobs, train_all(jobs)):
        grid.append(
            {
                "kind": kind, "control": control, "n_paths": m, "budget_s": budget, "seed": seed,
                "n_options": job.n_options, "n_updates": job.n_updates, "val_price_rmse": history["val_price_rmse"],
                "early_stopped": history["early_stopped"], "metrics": evaluate(model, p_test, reference),
            }
        )

    # 5. Réseaux finaux : meilleure répartition de chacun sur la validation, budget plus grand
    print("\nRéseaux finaux", flush=True)
    split, scores = {}, {}
    for kind in KINDS:
        by_split = {
            c: float(np.mean([
                g["val_price_rmse"] for g in grid
                if (g["kind"], g["control"], g["n_paths"], g["budget_s"]) == (kind, *c, top_budget)
            ]))
            for c in splits
        }
        split[kind] = min(by_split, key=by_split.get)
        scores[kind] = by_split[split[kind]]
    champion = min(scores, key=scores.get)  # celui qui affrontera le Monte Carlo, choisi sur la validation
    search_cost = sum(h["label_time_s"] + h["train_time_s"] for (k, _, _), (_, h) in zip(trials, outcomes) if k == champion)
    main_job = make_job(
        champion, *split[champion], cfg.final_budget_s, cfg.seeds[0], cfg.final_updates, **chosen[(champion, *split[champion])]
    )
    main_model, main_history = run_job(main_job, validation, device)  # seul sur le GPU : son temps sert au seuil de rentabilité
    final_keys = [(kind, seed) for kind in KINDS for seed in cfg.seeds if (kind, seed) != (champion, cfg.seeds[0])]
    final_jobs = [make_job(k, *split[k], cfg.final_budget_s, seed, cfg.final_updates, **chosen[(k, *split[k])]) for k, seed in final_keys]
    trained = {(champion, cfg.seeds[0]): (main_job, main_model, main_history)}
    trained.update({key: (job, *result) for key, job, result in zip(final_keys, final_jobs, run_jobs(final_jobs, validation, workers_per_gpu=1))})
    final = {}
    for kind in KINDS:
        job = trained[(kind, cfg.seeds[0])][0]
        final[kind] = {
            "control": job.control, "n_paths": job.n_paths, "n_options": job.n_options, "n_updates": job.n_updates,
            "early_stopped": [trained[(kind, seed)][2]["early_stopped"] for seed in cfg.seeds],
            "runs": [evaluate(trained[(kind, seed)][1], p_test, reference) for seed in cfg.seeds],
        }

    # 6. Benchmark
    print("\nBenchmark", flush=True)
    fixed_cost = main_history["label_time_s"] + main_history["train_time_s"]
    bench = run_benchmark(
        main_model, p_test, reference, fixed_cost, search_cost, cfg.n_timed, cfg.n_timed_mc, cfg.path_grid
    )

    bench["kind"] = champion

    # 7. Graphiques et résumé
    save_dir.mkdir(parents=True, exist_ok=True)
    schemes = scheme_comparison(cfg, device)
    models = {kind: trained[(kind, cfg.seeds[0])][1] for kind in KINDS}
    spot, truth, curves = sensitivity_curves(models, cfg.test_paths, device)
    note = "K = 100, T = 1 an, r = 3 %, v0 = θ = 0,0625, κ = 2, ξ = 0,8, ρ = −0,8 : la condition de Feller est violée."
    plots.plot_study(grid, cfg.budgets_s, cfg.paths, save_dir / "study.png")
    plots.plot_sensitivities(spot, truth, curves, note, save_dir / "sensitivities.png")
    plots.plot_schemes(schemes, save_dir / "schemes.png")
    plots.plot_benchmark(bench, save_dir / "benchmark.png")
    summary: Dict[str, Any] = {
        "hardware": {"device": hardware, "torch_version": torch.__version__},
        "config": {"quick": quick, **asdict(cfg)},
        "test": {
            "mean_price": float(reference["price"].mean()), "mean_price_se": float(reference["price_se"].mean()),
            "feller_violated_share": float((~feller_ok(p_test)).float().mean()),
            "dy_se_rel": (reference["dy_se"].pow(2).mean(0).sqrt() / reference["dy"].pow(2).mean(0).sqrt()).tolist(),
        },
        "label_cost_us": [{"kind": k, "control": c, "n_paths": m, "us": v * 1e6} for (k, c, m), v in costs.items()],
        "update_ms": {kind: value * 1e3 for kind, value in update_s.items()},
        "update_ratio": ratio,
        "tuning": tuning,
        "chosen": [{"kind": k, "control": c, "n_paths": m, **settings} for (k, c, m), settings in chosen.items()],
        "grid": grid, "final": final, "benchmark": bench, "schemes": schemes,
        "curves": {
            name: {key: value.tolist() for key, value in curve.items()}
            for name, curve in {"spot": {"spot": spot}, "reference": truth, **curves}.items()
        },
        "n_params": sum(q.numel() for q in main_model.parameters()),
        "total_time_s": time.perf_counter() - started,
    }
    (save_dir / "results_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    print_summary(summary)
    return summary


def print_summary(summary: Dict[str, Any]) -> None:
    """Affiche les résultats principaux."""
    print(f"\n{'Réseau final':<14}{'répartition':<26}{'prix (€)':>10}{'Delta':>10}{'R² Gamma':>10}{'v0':>8}{'ξ':>8}{'ρ':>8}")
    for kind, f in summary["final"].items():
        runs = [run["all"] for run in f["runs"]]
        mean = lambda pick: float(np.mean([pick(run) for run in runs]))
        print(
            f"{kind:<14}{f['control'] + ', ' + str(f['n_paths']) + ' chemins':<26}{mean(lambda r: r['price']):>10.4f}"
            f"{mean(lambda r: r['delta']):>10.5f}{mean(lambda r: r['gamma_r2']):>10.4f}"
            + "".join(f"{mean(lambda r, j=j: r['dy_rel'][j]):>8.3f}" for j in (3, 6, 7))
        )
    for name, c in summary["benchmark"]["comparisons"].items():
        if c["speedup"] is not None:
            print(f"{name} : ×{c['speedup']:,.0f} face au Monte Carlo à précision égale ({c['n_paths']:,} chemins)")
    runs = [*summary["tuning"], *summary["grid"]]
    early_stopped = sum(run["early_stopped"] for run in runs) + sum(sum(f["early_stopped"]) for f in summary["final"].values())
    print(f"Entraînements sauvés par l'arrêt précoce : {early_stopped}")
    print(f"Durée totale : {summary['total_time_s'] / 60:.0f} min")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Options asiatiques sous Heston par differential learning")
    parser.add_argument("--quick", action="store_true", help="version réduite, résultats dans quick_results/")
    run_study(quick=parser.parse_args().quick)
