"""decs.ecs_core.krylov on small dense matrices (no Dedalus needed)."""
import numpy as np
import pytest
from decs.ecs_core import krylov

rng = np.random.default_rng(0)
n = 8
A = np.eye(n) + 0.3*rng.standard_normal((n, n))
b = rng.standard_normal(n)
matvec = lambda v: A @ v


def test_gmres_solves_linear_system_with_large_radius():
    # gmres_hookstep solves A dx = b (newton.py passes A = DG - I and b = x - G(x))
    Q, H, k, beta, w, res_sq = krylov.gmres_hookstep(matvec, b, kmax=n, radius=1e6)
    dx = Q[:, :k] @ w
    assert np.linalg.norm(A @ dx - b) < 1e-6*np.linalg.norm(b)


def test_residual_updated_from_vector_to_vector(caplog):
    """The residual in the log is the one of the full least-squares problem. Waves (imaginary
    eigenvalues) make GMRES slow, so the residual stays large for many vectors."""
    m = 120
    rates = np.linspace(-1, 1, m//2)
    waves = np.block([[0.05*np.eye(m//2), -np.diag(rates)], [np.diag(rates), 0.05*np.eye(m//2)]])
    with caplog.at_level('INFO', logger='decs.ecs_core.krylov'):
        Q, H, k, beta, w, res_sq = krylov.gmres_hookstep(lambda v: waves @ v, rng.standard_normal(m), kmax=m,
                                                         radius=1e6, rel_tol=1e-6)
    logged = [float(r.getMessage().split()[-1]) for r in caplog.records if 'relative residual' in r.getMessage()]
    full = [krylov.linear_residual(H, beta, j) for j in range(1, k+1)]
    assert 30 < k < m
    assert np.allclose(logged, full, rtol=1e-4)
    assert full[-1] < 1e-6 <= full[-2]


def test_gmres_does_not_stop_too_early_with_a_neutral_direction():
    """With a singular A, no vector can remove the part of b along the left null vector. Round-off makes the
    quick residual fall below this limit; GMRES must not take that for a solution."""
    A = slow_and_fast_modes(last=0.6)
    right = np.random.default_rng(3).standard_normal(200)
    left_null = np.linalg.svd(A)[0][:, -1]
    limit = abs(left_null @ right)/np.linalg.norm(right)
    Q, H, k, beta, w, res_sq = krylov.gmres_hookstep(lambda v: A @ v, right, kmax=60, radius=1e6, rel_tol=0.5*limit)
    assert k == 60


def test_hookstep_respects_radius():
    Q, H, k, beta, w, res_sq = krylov.gmres_hookstep(matvec, b, kmax=n, radius=1e-2)
    assert np.linalg.norm(w) <= 1e-2*(1 + 1e-6)


@pytest.mark.parametrize('last', [0.55, 0.6])      # 0.6: A has a neutral direction
@pytest.mark.parametrize('radius', [0.1, 5.0, 1e6])   # 1e6: the full step fits
def test_hookstep_is_the_best_step_inside_the_radius(last, radius):
    """Compared with a general optimiser."""
    from scipy.optimize import minimize
    A, right = slow_and_fast_modes(last=last), np.random.default_rng(3).standard_normal(200)
    Q, H, k, beta, w, res_sq = krylov.gmres_hookstep(lambda v: A @ v, right, kmax=30, radius=radius)
    F, beta_e1 = H[:k+1, :k], beta*np.eye(k+1)[0]
    best = minimize(lambda w: np.sum((F @ w + beta_e1)**2), np.full(k, 1e-3), method='SLSQP',
                    jac=lambda w: 2*F.T @ (F @ w + beta_e1), options={'ftol': 1e-34, 'maxiter': 10000},
                    constraints={'type': 'ineq', 'fun': lambda w: radius**2 - w @ w, 'jac': lambda w: -2*w})
    assert np.linalg.norm(w) <= radius*(1 + 1e-9)
    assert np.isclose(res_sq, np.sum((F @ w + beta_e1)**2), rtol=1e-9, atol=1e-20*beta**2)
    assert np.isclose(res_sq, best.fun, rtol=1e-6, atol=1e-20*beta**2)
    assert np.linalg.norm(w - best.x) < 1e-4*np.linalg.norm(best.x)


def test_hookstep_survives_a_flow_that_blows_up():
    H = np.full((4, 3), np.nan)
    w, res_sq = krylov.hookstep(H, 1.0, 3, radius=1.0)
    assert w.shape == (3,) and np.isnan(res_sq)


def test_trust_region_grows_radius_after_good_limited_step():
    radius = 1.0   # full GMRES step has ||w|| ~ 15: limited, but reduces the residual > 1 %
    Q, H, k, beta, w, res_sq = krylov.gmres_hookstep(matvec, b, kmax=n, radius=radius)
    evaluate = lambda dx: (np.linalg.norm(b - A @ dx), None)   # exactly linear problem
    dx, error, radius_next, _ = krylov.trust_region_step(
        Q, H, k, beta, w, res_sq, radius, np.linalg.norm(b), evaluate,
        radius_min=1e-4, radius_max=4.0)
    assert np.linalg.norm(b - A @ dx) < np.linalg.norm(b)
    assert radius_next == 2*radius


def slow_and_fast_modes(m=200, slow=15, last=0.55, change=0.0):
    """DG - I of a flow with `slow` modes near multiplier 1 and the rest decayed, non-normal.
    last=0.6: one multiplier is exactly 1 (a neutral direction, such as a shift of the solution)."""
    gen = np.random.default_rng(1)
    V = np.eye(m) + 0.3*gen.standard_normal((m, m))/np.sqrt(m)
    mu = np.concatenate([np.linspace(1.4, last, slow), 0.05*gen.random(m - slow)])
    return V @ np.diag(mu) @ np.linalg.inv(V) - np.eye(m) + change*gen.standard_normal((m, m))/np.sqrt(m)


def test_reuse_needs_fewer_vectors_for_the_next_system():
    gen = np.random.default_rng(2)
    b1, b2 = gen.standard_normal(200), gen.standard_normal(200)
    B1, B2 = slow_and_fast_modes(), slow_and_fast_modes(change=1e-3)    # Jacobians of two Newton steps
    solve = lambda B, b, reuse: krylov.gmres_hookstep(lambda v: B @ v, b, kmax=60, radius=1e6, rel_tol=1e-6, reuse=reuse)
    reuse = krylov.KrylovRecycle(60)
    solve(B1, b1, reuse)
    _, _, k_plain, *_ = solve(B2, b2, None)
    Q, H, k, beta, w, res_sq = solve(B2, b2, reuse)
    dx = Q[:, :k] @ w
    assert k <= k_plain - 5
    assert np.linalg.norm(B2 @ dx - b2) < 2e-6*np.linalg.norm(b2)       # the true system is solved


@pytest.mark.parametrize('last', [0.55, 0.6])
@pytest.mark.parametrize('radius', [0.5, 1e6])
def test_reuse_keeps_the_trust_region_model_exact(last, radius):
    # after a stored solve the returned basis is orthonormal and H is A on it: ||dx|| = ||w|| and
    # the predicted residual is the true one, also for a step limited by the radius
    gen = np.random.default_rng(3)
    B, b = slow_and_fast_modes(last=last), gen.standard_normal(200)
    reuse = krylov.KrylovRecycle(40)
    krylov.gmres_hookstep(lambda v: B @ v, gen.standard_normal(200), kmax=25, radius=1e6, reuse=reuse)
    Q, H, k, beta, w, res_sq = krylov.gmres_hookstep(lambda v: B @ v, b, kmax=25, radius=radius, reuse=reuse)
    dx = Q[:, :k] @ w
    assert np.allclose(Q[:, :k].T @ Q[:, :k], np.eye(k))
    assert np.linalg.norm(dx) <= radius*(1 + 1e-6)
    assert abs(np.linalg.norm(B @ dx - b) - np.sqrt(abs(res_sq))) < 1e-6*np.linalg.norm(b)
    assert reuse.Z.shape == reuse.W.shape == (200, 40)                  # never more than nmax pairs
    assert np.allclose(B @ reuse.Z, reuse.W)
