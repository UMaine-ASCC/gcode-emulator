"""Reading machine configuration out of slicer exports and G-code headers.

One entry point, :func:`read_config_file`, which dispatches on file extension
and returns a plain dict. It validates nothing: slicers record hundreds of keys
a machine model has no use for, so narrowing is
:meth:`~gcode_emulator.emulate.settings.MachineSettings.from_mapping`'s job.

Per-flavor header patterns live in :data:`HEADER_PATTERNS`. A flavor whose
G-code header uses ``key: value`` rather than ``key = value`` adds an entry
there; it does not need a class.
"""

import json
import logging
import os
import re
import shutil
import tempfile

from ..syntax import floating_point_regex, resolve_flavor

GCODE_FILES = (".nc", ".mpf", ".gcode")
CONFIG_FILES = (".ini", ".config")
JSON_FILES = (".json", ".s2c")
ZIP_FILES = (".3mf",)

# A slicer stops describing the machine and starts dumping its own state at
# these markers, so header scanning stops there.
_FOOTER_MARKERS = ("settings footer", "prusaslicer_config = begin")

_OFFSET_PATTERNS = [
    rf"XYZ Translation Data: ({floating_point_regex})",
    rf"XYZ Translation Data: {floating_point_regex}, ({floating_point_regex})",
    rf"XYZ Translation Data: {floating_point_regex}, {floating_point_regex}, "
    rf"({floating_point_regex})",
]
_EXTRUSION_TYPE_PATTERN = r"Extruder type:\s*([a-zA-Z]+)"

# "key = value units" -- RepRap/Marlin style.
_EQUALS_PATTERN = (
    rf"((?:[a-zA-Z]+ )*[a-zA-Z]+)\s*=\s*({floating_point_regex})\s?([a-zA-Z*/]*)$"
)
# "key: value units" -- every large-format flavor writes its header this way.
_COLON_PATTERN = (
    rf"((?:[a-zA-Z]+ )*[a-zA-Z]+):\s*({floating_point_regex})\s?([a-zA-Z*/]*)$"
)

#: How each flavor writes its G-code header, and which keys are per-layer
#: bookkeeping rather than machine configuration.
HEADER_PATTERNS = {
    "default": {"pattern": _EQUALS_PATTERN, "exclude": ()},
    "cead": {"pattern": _COLON_PATTERN, "exclude": ("Layer time",)},
    "cincinnati": {"pattern": _COLON_PATTERN, "exclude": ("BEGINNING LAYER",)},
    "ingersoll": {"pattern": _COLON_PATTERN, "exclude": ()},
    "juggerbot": {"pattern": _COLON_PATTERN, "exclude": ("BEGINNING LAYER",)},
    "hendrick": {"pattern": _EQUALS_PATTERN, "exclude": ()},
    "electroimpact": {"pattern": _EQUALS_PATTERN, "exclude": ()},
}


def _header_patterns(flavor) -> dict:
    """Returns the header patterns for *flavor*, falling back to the default."""
    name = flavor if isinstance(flavor, str) else flavor.get("name", "default")
    return HEADER_PATTERNS.get(name, HEADER_PATTERNS["default"])


def read_gcode_header(filepath: str, flavor: str = "default", encoding=None) -> dict:
    """Reads the machine settings a slicer wrote into a G-code header.

    Scanning stops at the settings footer: what follows describes the slice, not
    the machine.

    Args:
        filepath (str): Path to a ``.nc``, ``.mpf``, or ``.gcode`` file.
        flavor (str, optional): G-code dialect, which decides the comment syntax
            and header style. Defaults to "default".
        encoding (str, optional): Forced file encoding. Defaults to None, which
            uses the reader's fallback chain.

    Returns:
        dict: Every ``key: value`` pair found, plus ``offset``, ``units``, and
        ``extrusion_type`` when the header states them.
    """
    from ..read import read_gcode_text

    resolved = resolve_flavor(flavor)
    patterns = _header_patterns(flavor)

    offset = [0.0, 0.0, 0.0]
    units = []
    extrusion_type = None
    found = {}

    for line in read_gcode_text(filepath, encoding):
        comment = "".join(re.findall(resolved["comment_re"], line)).strip()
        if comment.lower() in _FOOTER_MARKERS:
            break
        if not comment:
            continue

        for axis, pattern in enumerate(_OFFSET_PATTERNS):
            match = re.match(pattern, comment)
            if match:
                offset[axis] = float(match.group(1))

        extruder = re.match(_EXTRUSION_TYPE_PATTERN, comment)
        if extruder:
            extrusion_type = extruder.group(1).lower()

        entry = re.match(patterns["pattern"], comment)
        if entry:
            if entry.group(3) and entry.group(3) not in units:
                units.append(entry.group(3))
            if entry.group(1) not in patterns["exclude"]:
                found[entry.group(1)] = float(entry.group(2))

    found["offset"] = offset
    found["units"] = units
    found["extrusion_type"] = extrusion_type
    return found


def read_ini(filepath: str) -> dict:
    """Reads a ``key = value`` slicer config.

    Args:
        filepath (str): Path to a ``.ini`` or ``.config`` file. A ``.config``
            comments each line out with ``;``.

    Returns:
        dict: Every key/value pair, values left as strings.
    """
    _, extension = os.path.splitext(filepath)
    pattern = r"; (.+) = (.+)" if extension == ".config" else r"(.+) = (.+)"

    found = {}
    with open(filepath, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = re.match(pattern, line)
            if match:
                found[match.group(1)] = match.group(2)
    return found


def read_json(filepath: str) -> dict:
    """Reads a JSON slicer config, unwrapping a ``settings`` envelope.

    Args:
        filepath (str): Path to a ``.json`` or ``.s2c`` file.

    Returns:
        dict: The settings object.
    """
    with open(filepath, "r", encoding="utf-8") as handle:
        document = json.load(handle)

    settings = document.get("settings", document)
    if isinstance(settings, list):
        settings = settings[0] if settings else {}
    return settings


def read_3mf(filepath: str) -> dict:
    """Reads the slicer config embedded in a 3MF archive.

    Args:
        filepath (str): Path to a ``.3mf`` file.

    Returns:
        dict: The config found under ``Metadata``, or an empty dict.
    """
    with tempfile.TemporaryDirectory() as directory:
        # A 3mf is a zip; shutil needs telling because of the extension.
        shutil.unpack_archive(filepath, directory, format="zip")
        metadata = os.path.join(directory, "Metadata")
        if not os.path.isdir(metadata):
            return {}

        for name in sorted(os.listdir(metadata)):
            path = os.path.join(metadata, name)
            if os.path.splitext(name)[1] != ".config":
                continue
            # The model config sits beside the slicer config; only the latter
            # is commented out.
            with open(path, "r", encoding="utf-8", errors="replace") as handle:
                if handle.readline().startswith(";"):
                    return read_ini(path)
    return {}


def read_config_file(
    filepath: str, flavor: str = "default", file_type: str = "", encoding=None
) -> dict:
    """Reads machine configuration from a slicer export or a G-code header.

    Nothing is validated: a slicer records far more than a machine model
    accepts. Pass the result to
    :meth:`~gcode_emulator.emulate.settings.MachineSettings.from_mapping`.

    Args:
        filepath (str): Path to a ``.gcode``/``.nc``/``.mpf`` file, or a
            ``.ini``, ``.config``, ``.json``, ``.s2c``, or ``.3mf`` config.
        flavor (str, optional): G-code dialect, used only when reading a header.
            Defaults to "default".
        file_type (str, optional): Forces a format instead of inferring it from
            the extension. Accepts "gcode", "config", "json", "3mf".
            Defaults to "", meaning infer.
        encoding (str, optional): Forced encoding for a G-code header.
            Defaults to None.

    Returns:
        dict: Every key/value pair found, none of them validated.

    Raises:
        ValueError: If the extension is not one of the supported formats.
    """
    _, extension = os.path.splitext(filepath)

    if file_type == "gcode" or (not file_type and extension in GCODE_FILES):
        return read_gcode_header(filepath, flavor, encoding)
    if file_type == "config" or (not file_type and extension in CONFIG_FILES):
        return read_ini(filepath)
    if file_type == "json" or (not file_type and extension in JSON_FILES):
        return read_json(filepath)
    if file_type == "3mf" or (not file_type and extension in ZIP_FILES):
        return read_3mf(filepath)

    supported = GCODE_FILES + CONFIG_FILES + JSON_FILES + ZIP_FILES
    raise ValueError(
        f"Cannot read configuration from {filepath!r}: extension {extension!r} "
        f"is not one of {sorted(supported)}"
    )
