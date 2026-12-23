"""
Call asiatique arithmétique (50 dates) sous le modèle de Heston : simulation GPU et dérivées par chemin.

    dS = r S dt + sqrt(v) S dW1,   dv = kappa (theta - v) dt + xi sqrt(v) dW2,   d<W1, W2> = rho dt

Le schéma est le QE d'Andersen (2008) avec correction de martingale. Un schéma d'Euler donne ici des dérivées par
chemin inutilisables : la dérivée de sqrt(v) explose quand la variance touche zéro.

Le prix est homogène en (S, K). On travaille donc avec x = ln(S / K) et un strike fixe de 100.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

NAMES = ("x", "T", "r", "v0", "kappa", "theta", "xi", "rho")
LOW = (-0.5, 0.1, 0.01, 0.01, 0.5, 0.01, 0.1, -0.9)
HIGH = (0.5, 2.0, 0.05, 0.25, 5.0, 0.25, 1.0, 0.0)
STRIKE = 100.0
N_DATES = 50
PSI_CRITICAL = 1.5


def sample_parameters(n: int, generator: torch.Generator, device: torch.device) -> torch.Tensor:
    """Tire n jeux de paramètres uniformes sur le domaine, dans l'ordre de `NAMES`."""
    low, high = torch.tensor(LOW, device=device), torch.tensor(HIGH, device=device)
    return low + (high - low) * torch.rand(n, 8, device=device, generator=generator)


def feller_ok(p: torch.Tensor) -> torch.Tensor:
    """Vrai si 2 kappa theta >= xi² : la variance ne touche alors jamais zéro."""
    return 2 * p[..., 4] * p[..., 5] >= p[..., 6] ** 2


def simulate(
    p: torch.Tensor, z: torch.Tensor, n_dates: int = N_DATES
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Simule un chemin par ligne de `p` (..., 8) avec les normales `z` (n_pas, 2, ...).

    Renvoie trois valeurs actualisées par chemin : le payoff arithmétique, le payoff géométrique, et l'espérance du
    payoff géométrique sachant le chemin de variance. Leur différence (2e moins 3e) est de moyenne nulle pour tout
    jeu de paramètres, donc ses dérivées aussi : elle sert de variable de contrôle au prix et aux sensibilités.
    """
    x, T, r, v0, kappa, theta, xi, rho = p.unbind(-1)
    n_steps = z.shape[0]
    substeps = n_steps // n_dates
    dt = T / n_steps

    decay = torch.exp(-kappa * dt)
    var_v = xi * xi * decay * (1 - decay) / kappa
    var_0 = theta * xi * xi * (1 - decay) ** 2 / (2 * kappa)
    drift = 0.5 * dt * (kappa * rho / xi - 0.5)
    k1, k2 = drift - rho / xi, drift + rho / xi
    k3 = 0.5 * dt * (1 - rho * rho)
    a = k2 + 0.5 * k3  # négatif ou nul car rho <= 0 : la correction de martingale existe toujours

    v = v0
    log_s = torch.zeros_like(x)
    total = torch.zeros_like(x)
    geo_known, geo_noise, geo_var = torch.zeros_like(x), torch.zeros_like(x), torch.zeros_like(x)
    for i in range(n_steps):
        z_v, z_s = z[i, 0], z[i, 1]
        mean = theta + (v - theta) * decay
        psi = (v * var_v + var_0) / (mean * mean)
        quadratic = psi <= PSI_CRITICAL

        # Branche quadratique : v' = scale * (b + Z)²
        inv = 2.0 / torch.where(quadratic, psi, 1.0)
        b2 = inv - 1.0 + torch.sqrt(inv * (inv - 1.0))
        scale = mean / (1.0 + b2)
        v_quad = scale * (torch.sqrt(b2) + z_v) ** 2
        denom = 1.0 - 2.0 * a * scale
        log_mgf_quad = a * b2 * scale / denom - 0.5 * torch.log(denom)

        # Branche exponentielle : masse en zéro, puis queue exponentielle
        psi_e = torch.where(quadratic, 2.0, psi)
        mass = (psi_e - 1.0) / (psi_e + 1.0)
        beta = (1.0 - mass) / mean
        v_exp = (torch.log1p(-mass) - torch.special.log_ndtr(-z_v)) / beta
        v_exp = torch.where(v_exp > 0.0, v_exp, 0.0)
        log_mgf_exp = torch.log(mass + beta * (1.0 - mass) / (beta - a))

        v_next = torch.where(quadratic, v_quad, v_exp)
        k0 = -torch.where(quadratic, log_mgf_quad, log_mgf_exp) - (k1 + 0.5 * k3) * v
        known = r * dt + k0 + k1 * v + k2 * v_next
        variance = k3 * (v + v_next) + 1e-12  # évite une dérivée infinie en zéro
        noise = torch.sqrt(variance) * z_s

        weight = (n_dates - i // substeps) / n_dates  # part des dates postérieures à ce pas
        geo_known = geo_known + weight * known
        geo_noise = geo_noise + weight * noise
        geo_var = geo_var + weight * weight * variance
        log_s = log_s + known + noise
        v = v_next
        if (i + 1) % substeps == 0:
            total = total + torch.exp(log_s)

    discount = STRIKE * torch.exp(-r * T)
    payoff = discount * torch.relu(torch.exp(x) * total / n_dates - 1.0)
    geo = discount * torch.relu(torch.exp(x + geo_known + geo_noise) - 1.0)
    std = torch.sqrt(geo_var)
    d2 = (x + geo_known) / std
    geo_given_vol = discount * (
        torch.exp(x + geo_known + 0.5 * geo_var) * torch.special.ndtr(d2 + std) - torch.special.ndtr(d2)
    )
    return payoff, geo, geo_given_vol


def path_labels(
    p: torch.Tensor,
    n_paths: int,
    seed: int,
    derivatives: bool,
    control: bool = True,
    substeps: int = 1,
    chunk_paths: int = 500_000,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Labels d'entraînement : moyenne de `n_paths` chemins par option, et ses 8 dérivées si demandé.

    Le contrôle conditionnel est appliqué avec beta = 1, sans rien estimer : il marche donc même avec un seul chemin.
    """
    generator = torch.Generator(p.device).manual_seed(seed)
    y = torch.empty(len(p), device=p.device)
    dy = torch.empty(len(p), 8, device=p.device) if derivatives else None
    n_chunk = max(1, chunk_paths // n_paths)
    for start in range(0, len(p), n_chunk):
        q = p[start : start + n_chunk].detach().requires_grad_(derivatives)
        total: torch.Tensor = torch.zeros(len(q), device=p.device)
        remaining = n_paths
        while remaining > 0:  # plus de chemins que la mémoire n'en permet : on cumule
            m = min(remaining, chunk_paths)
            z = torch.randn(N_DATES * substeps, 2, len(q), m, device=p.device, generator=generator)
            with torch.set_grad_enabled(derivatives):
                payoff, geo, geo_given_vol = simulate(q[:, None, :], z)
                value = (payoff - (geo - geo_given_vol) if control else payoff).sum(1) / n_paths
            if dy is not None:
                grad = torch.autograd.grad(value.sum(), q)[0]
                block = dy[start : start + n_chunk]
                block.copy_(grad) if remaining == n_paths else block.add_(grad)
            total += value.detach()
            remaining -= m
        y[start : start + n_chunk] = total
    return y, dy
