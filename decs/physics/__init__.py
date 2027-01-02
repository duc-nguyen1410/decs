"""
The flows that DECS can study. Each flow is a class (a model) with its equations, built on Dedalus.

    from decs.physics import SaltFinger, Symmetry, SymmetryGroup

    base.py                    FluidModel: what all models share (time integration, state vector, ...)
    symmetry.py, rotation.py   shifts, reflections and rotations of a flow
    state_io.py                saving and loading states
    all other files            the models; docs/models.md describes them

To add a flow of your own, see docs/new_problem.md.
"""
# Base classes and tools
from .base import FluidModel
from .symmetry import Symmetry, SymmetryGroup
from .double_diffusion_base import DoubleDiffusion

# Models
from .salt_finger import SaltFinger
from .salt_finger_fraser import SaltFingerFraser
from .thermohaline_shear import ThermohalineShear
from .magneto import BoundedQuasiStaticMagnetoConvection
from .plane_couette import PlaneCouette
from .taylor_couette import TaylorCouette
from .pipe_flow import PipeFlow
from .sphere_flow import SphereFlow
from .rotating_convection import BallConvection, ShellConvection

__all__ = [
    'FluidModel', 'Symmetry', 'SymmetryGroup', 'DoubleDiffusion',
    'SaltFinger', 'SaltFingerFraser', 'ThermohalineShear',
    'BoundedQuasiStaticMagnetoConvection', 'PlaneCouette', 'TaylorCouette',
    'PipeFlow', 'SphereFlow', 'ShellConvection', 'BallConvection',
]
