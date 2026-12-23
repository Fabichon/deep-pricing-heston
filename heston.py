"""
Call asiatique arithmétique (50 dates) sous le modèle de Heston : simulation GPU et dérivées par chemin.

    dS = r S dt + sqrt(v) S dW1,   dv = kappa (theta - v) dt + xi sqrt(v) dW2,   d<W1, W2> = rho dt

Le schéma est le QE d'Andersen (2008) avec correction de martingale. Un schéma d'Euler donne ici des dérivées par
chemin inutilisables : la dérivée de sqrt(v) explose quand la variance touche zéro.

Le prix est homogène en (S, K). On travaille donc avec x = ln(S / K) et un strike fixe de 100.
"""

from __future__ import annotations

from typing import Tuple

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
    return torch.rand(n, 8, device=device, generator=generator).mul_(high - low).add_(low)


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



def simulate_euler(p: torch.Tensor, z: torch.Tensor, n_dates: int = N_DATES) -> torch.Tensor:
    """
    Payoff avec le schéma d'Euler tronqué. Sert seulement à montrer pourquoi il ne convient pas ici : son prix est
    correct, mais la dérivée de sqrt(v) n'est pas bornée près de zéro.
    """
    x, T, r, v0, kappa, theta, xi, rho = p.unbind(-1)
    substeps = z.shape[0] // n_dates
    dt = T / z.shape[0]
    v, log_s, total = v0, torch.zeros_like(x), torch.zeros_like(x)
    for i in range(z.shape[0]):
        v_plus = v.clamp_min(0.0)
        vol = torch.sqrt(v_plus * dt + 1e-12)
        log_s = log_s + (r - 0.5 * v_plus) * dt + vol * (rho * z[i, 0] + torch.sqrt(1 - rho * rho) * z[i, 1])
        v = v + kappa * (theta - v_plus) * dt + xi * vol * z[i, 0]
        if (i + 1) % substeps == 0:
            total = total + torch.exp(log_s)
    return STRIKE * torch.exp(-r * T) * torch.relu(torch.exp(x) * total / n_dates - 1.0)
