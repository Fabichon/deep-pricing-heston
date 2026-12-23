"""Tests des formules par Fourier."""

from __future__ import annotations

import math

import pytest
import torch

from fourier import geometric_asian_call
from heston import NAMES, sample_parameters, simulate

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def params(*rows):
    return torch.tensor(rows, dtype=torch.float64, device=DEVICE)


def domain_sample(n, seed=0):
    return sample_parameters(n, torch.Generator(DEVICE).manual_seed(seed), DEVICE).double()


def kemna_vorst(x, T, r, sigma, n_dates=50):
    """Prix géométrique sous Black-Scholes, strike 100."""
    std = sigma * math.sqrt(T * (n_dates + 1) * (2 * n_dates + 1) / (6 * n_dates**2))
    mean = x + (r - sigma**2 / 2) * T * (n_dates + 1) / (2 * n_dates)
    cdf = lambda d: 0.5 * math.erfc(-d / math.sqrt(2))
    return 100 * math.exp(-r * T) * (math.exp(mean + std**2 / 2) * cdf(mean / std + std) - cdf(mean / std))


def test_single_date_matches_published_european_price():
    """Cas de référence de la littérature (Fang & Oosterlee, 2008) : 5,785155."""
    p = params([0.0, 1.0, 0.0, 0.0175, 1.5768, 0.0398, 0.5751, -0.5711])
    assert float(geometric_asian_call(p, n_dates=1)) == pytest.approx(5.785155, abs=2e-6)


@pytest.mark.parametrize("x, T, sigma", [(0.0, 1.0, 0.25), (0.4, 0.1, 0.1), (-0.5, 2.0, 0.5), (-0.4, 0.1, 0.1)])
def test_tiny_vol_of_vol_matches_kemna_vorst(x, T, sigma):
    p = params([x, T, 0.03, sigma**2, 2.0, sigma**2, 1e-4, -0.5])
    assert float(geometric_asian_call(p)) == pytest.approx(kemna_vorst(x, T, 0.03, sigma), abs=2e-4)


def test_matches_simulation():
    p = params(
        [0.0, 1.0, 0.03, 0.0625, 2.0, 0.0625, 0.3, -0.5],
        [0.0, 1.0, 0.03, 0.0625, 2.0, 0.0625, 0.8, -0.8],
        [0.1, 2.0, 0.05, 0.20, 0.5, 0.04, 1.0, 0.0],
    ).float()
    n, substeps = 1_000_000, 4
    exact = geometric_asian_call(p)
    for row, value in zip(p, exact):
        z = torch.randn(50 * substeps, 2, n, device=DEVICE, generator=torch.Generator(DEVICE).manual_seed(1))
        smooth = simulate(row.expand(n, 8), z)[2].double()
        assert abs(float(smooth.mean() - value)) < 4 * float(smooth.std()) / math.sqrt(n) + 0.005


def test_quadrature_has_converged_on_the_whole_domain():
    p = domain_sample(3_000)
    coarse, fine = geometric_asian_call(p), geometric_asian_call(p, n_nodes=1_024, y_max=120.0)
    assert float((coarse - fine).abs().max()) < 1e-3
    assert float(coarse.min()) > -1e-3


def test_derivatives_match_finite_differences():
    p = domain_sample(200, seed=4)
    q = p.clone().requires_grad_(True)
    grad = torch.autograd.grad(geometric_asian_call(q).sum(), q)[0]
    for j, name in enumerate(NAMES):
        h = 1e-4 * max(1e-1, float(p[:, j].abs().mean()))
        shift = torch.zeros(8, dtype=torch.float64, device=DEVICE)
        shift[j] = h
        diff = (geometric_asian_call(p + shift) - geometric_asian_call(p - shift)) / (2 * h)
        torch.testing.assert_close(grad[:, j], diff, rtol=1e-3, atol=1e-2, msg=name)
