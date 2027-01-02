"""
Lets scripts from before version 0.3.0 run unchanged. They write "from physics import ..." where new scripts
write "from decs.physics import ..."; the same holds for ecs_core and tools.

The files physics.py, ecs_core.py and tools.py next to this package call use_old_name.
"""
import importlib
import pkgutil
import sys


def use_old_name(old):
    """Make the name old, e.g. 'physics', stand for decs.physics, and physics.base for decs.physics.base, ...
    Both names give the same module, not a second copy. A copy would have its own classes, and
    isinstance would then fail between objects made under the two names."""
    package = importlib.import_module(f'decs.{old}')
    sys.modules[old] = package
    for module in pkgutil.iter_modules(package.__path__):
        sys.modules[f'{old}.{module.name}'] = importlib.import_module(f'decs.{old}.{module.name}')
