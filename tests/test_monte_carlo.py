"""Tests du Monte Carlo avec variables de contrôle."""

from __future__ import annotations

import math

import pytest
import torch

from fourier import geometric_asian_call
from heston import sample_parameters
from monte_carlo import monte_carlo, path_labels

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MILD = [0.0, 1.0, 0.03, 0.0625, 2.0, 0.0625, 0.3, -0.5]


def domain_sample(n, seed=0):
    return sample_parameters(n, torch.Generator(DEVICE).manual_seed(seed), DEVICE)


def test_single_date_matches_fourier():
    """À une date, l'arithmétique et le géométrique coïncident : le contrôle doit annuler toute la variance."""
    p = domain_sample(50)
    out = monte_carlo(p, 2_000, seed=1, n_dates=1, substeps=50)
    torch.testing.assert_close(out["price"], geometric_asian_call(p, n_dates=1), atol=1e-3, rtol=0)


def test_estimates_are_unbiased_and_standard_errors_are_honest():
    p = domain_sample(400, seed=2)
    small = monte_carlo(p, 4_000, seed=3, derivatives=True)
    large = monte_carlo(p, 200_000, seed=4, derivatives=True)
    z = (small["price"] - large["price"]) / torch.hypot(small["price_se"], large["price_se"]).clamp_min(1e-9)
    active = small["price"] > 0.05
    assert float(z[active].abs().median()) < 1.1 and abs(float(z[active].mean())) < 0.3
    dz = ((small["dy"] - large["dy"]) / torch.hypot(small["dy_se"], large["dy_se"]).clamp_min(1e-9))[active]
    assert (dz.mean(0).abs() < 0.4).all() and (dz.abs().median(0).values < 1.2).all()


def test_exact_control_beats_conditional_control():
    p = domain_sample(100, seed=5)
    out = monte_carlo(p, 20_000, seed=6)
    conditional = torch.stack([path_labels(p, 1_000, seed=s, derivatives=False, control="conditional")[0] for s in range(20)])
    se_conditional = conditional.std(0) / math.sqrt(20)
    assert float(out["price_se"].mean()) < 0.5 * float(se_conditional.mean())


def test_chunking_does_not_change_the_result():
    p = domain_sample(6, seed=7)
    one = monte_carlo(p, 8_000, seed=8, derivatives=True)
    many = monte_carlo(p, 8_000, seed=8, derivatives=True, chunk_paths=9_000)
    assert float((one["price"] - many["price"]).abs().max()) < 6 * float(one["price_se"].max())


def test_gamma_matches_finite_difference_of_exact_price_for_one_date():
    p = domain_sample(30, seed=9)
    out = monte_carlo(p, 20_000, seed=10, gamma=True, n_dates=1, substeps=50)
    q, h = p.double(), 0.01
    up, down = q.clone(), q.clone()
    up[:, 0] += h
    down[:, 0] -= h
    f = lambda s: geometric_asian_call(s, n_dates=1)
    spot = 100 * torch.exp(q[:, 0])
    first, second = (f(up) - f(down)) / (2 * h), (f(up) - 2 * f(q) + f(down)) / h**2
    torch.testing.assert_close(out["gamma"], (second - first) / spot**2, atol=1e-3, rtol=0.05)
    torch.testing.assert_close(out["delta"], first / spot, atol=2e-3, rtol=0)


@pytest.mark.parametrize("n_paths", [2, 10])
def test_very_few_paths_give_finite_numbers(n_paths):
    out = monte_carlo(domain_sample(200, seed=11), n_paths, seed=1, derivatives=True)
    assert all(torch.isfinite(v).all() for v in out.values())


def test_labels_average_paths_and_control_reduces_noise():
    p = torch.tensor(MILD, device=DEVICE).expand(20_000, 8)
    noisy, noisy_d = path_labels(p, 1, seed=1, derivatives=True, control="none")
    clean, clean_d = path_labels(p, 1, seed=1, derivatives=True, control="conditional")
    exact, exact_d = path_labels(p, 1, seed=1, derivatives=True, control="exact")
    averaged, _ = path_labels(p, 16, seed=2, derivatives=False, control="conditional")
    assert noisy_d.shape == clean_d.shape == (20_000, 8)
    assert float(clean.std()) < 0.5 * float(noisy.std())
    assert (clean_d.std(0) < noisy_d.std(0)).all()
    assert float(exact.std()) < 0.4 * float(clean.std())
    assert (exact_d.std(0) < clean_d.std(0)).all()
    assert abs(float(exact.mean() - noisy.mean())) < 4 * float(noisy.std()) / math.sqrt(20_000)
    assert float(averaged.std()) == pytest.approx(float(clean.std()) / 4, rel=0.1)
    assert abs(float(clean.mean() - noisy.mean())) < 4 * float(noisy.std()) / math.sqrt(20_000)


@pytest.mark.parametrize("control", ["none", "conditional", "exact"])
def test_labels_are_reproducible_and_do_not_depend_on_requesting_derivatives(control):
    p = sample_parameters(500, torch.Generator(DEVICE).manual_seed(3), DEVICE)
    with_d, _ = path_labels(p, 10, seed=5, derivatives=True, control=control)
    without, none = path_labels(p, 10, seed=5, derivatives=False, control=control)
    assert none is None
    torch.testing.assert_close(with_d, without)
