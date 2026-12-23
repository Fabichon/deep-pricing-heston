"""Tests du réseau, de ses dérivées et de l'entraînement."""

from __future__ import annotations

import pytest
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook

from heston import NAMES, sample_parameters
import model as model_module
from model import Job, PricingNet, build_labels, predict, run_job
from monte_carlo import monte_carlo

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def domain_sample(n, seed=0):
    return sample_parameters(n, torch.Generator(DEVICE).manual_seed(seed), DEVICE)


def test_network_derivatives_match_finite_differences():
    torch.manual_seed(0)
    net = PricingNet(18.0, 12.0).to(DEVICE).double()
    p = domain_sample(50).double()
    out = predict(net, p, gamma=True)
    for j, name in enumerate(NAMES):
        shift = torch.zeros(8, dtype=torch.float64, device=DEVICE)
        shift[j] = 1e-5
        diff = (predict(net, p + shift)["price"] - predict(net, p - shift)["price"]) / 2e-5
        torch.testing.assert_close(out["dy"][:, j], diff, rtol=1e-4, atol=1e-5, msg=name)
    # Delta et Gamma par rapport au spot, à strike fixe
    spot, h = 100 * torch.exp(p[:, 0]), 1e-2
    moved = lambda s: predict(net, torch.cat([torch.log(s / 100)[:, None], p[:, 1:]], 1))["price"]
    torch.testing.assert_close(out["delta"], (moved(spot + h) - moved(spot - h)) / (2 * h), rtol=1e-4, atol=1e-6)
    second = (moved(spot + h) - 2 * moved(spot) + moved(spot - h)) / h**2
    torch.testing.assert_close(out["gamma"], second, rtol=1e-3, atol=1e-6)


def test_price_is_positive():
    torch.manual_seed(1)
    net = PricingNet(0.0, 50.0).to(DEVICE)
    assert float(predict(net, domain_sample(2_000))["price"].min()) >= 0.0


def test_differential_training_learns_better_deltas_from_single_paths():
    val = domain_sample(300, seed=99)
    reference = monte_carlo(val, 20_000, seed=1, derivatives=True)
    validation = {"p": val, "price": reference["price"].float(), "dy": reference["dy"].float()}
    errors = {}
    for kind in ("valeur", "diff"):
        job = Job(kind, "conditional", seed=42, n_options=100_000, n_paths=1, n_updates=1_500, lam=1.0, batch_size=1_024)
        model, history = run_job(job, validation, DEVICE)
        errors[kind] = float((predict(model, val)["dy"][:, 0] - reference["dy"][:, 0]).pow(2).mean().sqrt())
        assert history["val_price_rmse"] < 5.0
    assert errors["diff"] < 0.8 * errors["valeur"]


def test_training_is_reproducible():
    val = domain_sample(50, seed=9)
    validation = {"p": val, "price": torch.ones(50, device=DEVICE), "dy": torch.ones(50, 8, device=DEVICE)}
    job = Job("diff", "conditional", seed=3, n_options=2_000, n_paths=2, n_updates=30, batch_size=256)
    a, b = (predict(run_job(job, validation, DEVICE)[0], val)["price"] for _ in range(2))
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-3)


def test_labels_never_reuse_the_same_randomness_across_seeds():
    job = Job("diff", "conditional", seed=1, n_options=100, n_paths=1, n_updates=1)
    p1, _, _ = build_labels(job, DEVICE)
    p2, _, _ = build_labels(Job("diff", "conditional", seed=2, n_options=100, n_paths=1, n_updates=1), DEVICE)
    assert not torch.equal(p1, p2)


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError):
        build_labels(Job("autre", "conditional", seed=1, n_options=10, n_paths=1, n_updates=1), DEVICE)


@pytest.mark.parametrize("kind", ["valeur", "diff"])
def test_gradient_norm_is_bounded(kind, monkeypatch):
    """Sans borne, un seul pic de gradient suffit à bloquer la sortie du réseau à zéro."""
    norms = []

    def record(optimizer, args, kwargs):
        grads = [q.grad for group in optimizer.param_groups for q in group["params"]]
        norms.append(float(torch.stack([g.norm() for g in grads]).norm()))

    labels = model_module.build_labels

    def with_outlier(job, device):
        p, y, dy = labels(job, device)
        y = y.clone()
        y[0] = 1e6
        return p, y, dy

    monkeypatch.setattr(model_module, "build_labels", with_outlier)
    p = sample_parameters(50, torch.Generator(DEVICE).manual_seed(0), DEVICE)
    validation = {"p": p, "price": torch.ones(50, device=DEVICE), "dy": torch.ones(50, 8, device=DEVICE)}
    hook = register_optimizer_step_pre_hook(record)
    try:
        run_job(Job(kind, "conditional", 1, 200, 1, 30, batch_size=200), validation, DEVICE)
    finally:
        hook.remove()
    assert len(norms) == 30
    assert max(norms) <= 1.0 + 1e-4
