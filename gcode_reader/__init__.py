"""Deprecated compatibility shim: ``gcode_reader`` is now ``gcode_emulator``.

Importing this package re-exports :mod:`gcode_emulator` under the old name so
existing ``import gcode_reader`` code keeps working. Every submodule is
aliased to the *same* module object, so classes keep their identity and
``isinstance`` checks remain valid across old and new import paths.

This shim will be removed in a future major release; update imports to
``gcode_emulator``.
"""

import importlib
import pkgutil
import sys
import warnings

warnings.warn(
    "The 'gcode_reader' package has been renamed to 'gcode_emulator'. "
    "The 'gcode_reader' import name is a deprecated compatibility shim and "
    "will be removed in a future major release; update your imports.",
    DeprecationWarning,
    stacklevel=2,
)

_OLD = __name__
_NEW = "gcode_emulator"

_package = importlib.import_module(_NEW)

# Import every submodule of the real package so each one can be aliased
# below. Modules whose optional dependencies are missing (e.g. the viz
# extras) are skipped rather than breaking the shim.
for _info in pkgutil.walk_packages(_package.__path__, prefix=_NEW + "."):
    try:
        importlib.import_module(_info.name)
    except ImportError:
        pass

for _name, _module in list(sys.modules.items()):
    if _name == _NEW or _name.startswith(_NEW + "."):
        sys.modules[_OLD + _name[len(_NEW) :]] = _module

# Replace this shim with the real package so `import gcode_reader` yields
# the very same module object as `import gcode_emulator`.
sys.modules[_OLD] = _package
