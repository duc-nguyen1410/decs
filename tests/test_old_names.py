"""Scripts from before version 0.3.0 import physics, ecs_core and tools without "decs." in front. They must still run,
and both names must give the same classes: otherwise isinstance fails between objects made under the two names."""
import subprocess
import sys
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parent.parent


def run(code, folder=FOLDER):
    """Run code in a new Python, so that the imports of other tests do not count."""
    done = subprocess.run([sys.executable, '-c', code], cwd=folder, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.mark.parametrize('first', ['old', 'new'])
def test_old_and_new_names_are_the_same_modules(first):
    old = "import physics, ecs_core, tools, physics.base, ecs_core.newton, tools.change_grid\n" \
          "from physics.symmetry import Symmetry as OldSymmetry\n"
    new = "import decs, decs.physics, decs.tools, decs.physics.base\nfrom decs.physics import Symmetry\n"
    run((old + new if first == 'old' else new + old) +
        "assert physics is decs.physics and tools is decs.tools and ecs_core is decs.ecs_core\n"
        "assert physics.base is decs.physics.base and OldSymmetry is Symmetry\n"
        "assert ecs_core.newton.ECSSolver is decs.ECSSolver\n")


def test_a_users_own_folder_named_physics_does_no_harm(tmp_path):
    (tmp_path/'physics').mkdir()
    (tmp_path/'physics'/'__init__.py').write_text('MINE = 1\n')
    run(f"import sys; sys.path.append({str(FOLDER)!r})\n"
        "import physics\nfrom decs import ECSSolver\nfrom decs.physics import PlaneCouette\nassert physics.MINE == 1\n", tmp_path)
