"""Neutral directions removed in stability (decs/ecs_core/stability.neutral_basis): a shift is
removed only where it is a symmetry of the model. ThermohalineShear has a background shear
sin(2 pi z), so its z shift is no symmetry and d/dz must stay in the perturbation space.
Run: python -m pytest tests"""
from types import SimpleNamespace
import numpy as np
import pytest

from decs.ecs_core.stability import neutral_basis

PARAMS = {'Pe': 10.0, 'Pr': 10.0, 'tau': 0.01, 'Ri': 10.0, 'Lambda': 2.0,
          'Ra': 1e5, 'Rrho': 40.0, 'init_dt': 1e-3, 'ext': '.nc'}


def directions(Model):
    """(basis, d/dx, d/dz) at a random state of a 16^2 model."""
    model = Model(PARAMS, sizes=(16, 16), bounds=(1.0, 1.0), build=False)
    x = np.random.default_rng(0).standard_normal(model.get_state().size)
    basis = neutral_basis(SimpleNamespace(model=model, Tsearch=False), x)
    return basis, model.x_derivative(x), model.z_derivative(x)


def removed(basis, v):
    """Fraction of v inside span(basis)."""
    return np.linalg.norm([np.vdot(b, v) for b in basis])/np.linalg.norm(v)


def test_z_shift_removed_where_it_is_a_symmetry():
    pytest.importorskip("dedalus.public")
    from decs.physics import SaltFinger
    basis, dx, dz = directions(SaltFinger)
    assert len(basis) == 2
    assert removed(basis, dx) == pytest.approx(1.0)
    assert removed(basis, dz) == pytest.approx(1.0)


def test_z_shift_kept_with_background_shear():
    pytest.importorskip("dedalus.public")
    from decs.physics import ThermohalineShear
    basis, dx, dz = directions(ThermohalineShear)
    assert len(basis) == 1
    assert removed(basis, dx) == pytest.approx(1.0)
    assert removed(basis, dz) < 0.5
