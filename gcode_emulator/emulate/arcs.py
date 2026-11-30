"""Circular-arc geometry for G2/G3 moves in the XY plane.

Supports the center-offset form, where ``I`` and ``J`` give the center relative
to the start point. The radius form (``R``), arcs outside the XY plane, and
absolute center offsets are not supported; ``arc_spec`` names the reason.
"""

import dataclasses
import math

import numpy as np

from ..constants import ZERO_TOLERANCE

#: G-code for a clockwise arc. G3 is counterclockwise.
CLOCKWISE_CODE = 2
COUNTERCLOCKWISE_CODE = 3

#: Largest angle one chord may span, in radians. Keeps a large tolerance on a
#: small arc from collapsing a semicircle into one straight line.
_MAX_CHORD_ANGLE = math.pi / 2.0


@dataclasses.dataclass(frozen=True)
class ArcSpec:
    """The parts of an arc command that the endpoints do not carry.

    Attributes:
        center_offset (tuple[float, float]): ``(I, J)``, the center relative to
            the start point, in length units.
        clockwise (bool): True for G2, False for G3, viewed from +Z.
    """

    center_offset: tuple
    clockwise: bool


@dataclasses.dataclass(frozen=True)
class ArcPath:
    """A circular arc in XY, with any Z change spread evenly along it (helical).

    Attributes:
        start (np.ndarray): Start point, shape (3,).
        end (np.ndarray): End point, shape (3,).
        center (tuple[float, float]): Arc center in XY.
        radius (float): Radius measured from the start point.
        sweep (float): Signed swept angle in radians; negative is clockwise.
    """

    start: np.ndarray
    end: np.ndarray
    center: tuple
    radius: float
    sweep: float

    @property
    def length(self) -> float:
        """float: Path length, including any helical Z travel."""
        return math.hypot(self.radius * abs(self.sweep), self.end[2] - self.start[2])

    def chord_points(self, tolerance: float) -> np.ndarray:
        """Splits the arc into chords whose sagitta does not exceed a tolerance.

        Args:
            tolerance (float): Largest allowed gap between a chord and the arc,
                in length units. A value that is not positive leaves only the
                ``_MAX_CHORD_ANGLE`` limit.

        Returns:
            np.ndarray: Shape (n, 3) chord end points after ``start``. The last
                row is exactly ``end``.
        """
        max_angle = _MAX_CHORD_ANGLE
        if tolerance is not None and 0.0 < tolerance < self.radius:
            max_angle = min(max_angle, 2.0 * math.acos(1.0 - tolerance / self.radius))
        count = max(1, math.ceil(abs(self.sweep) / max_angle - ZERO_TOLERANCE))

        fractions = np.arange(1, count + 1) / count
        start_angle = math.atan2(
            self.start[1] - self.center[1], self.start[0] - self.center[0]
        )
        angles = start_angle + self.sweep * fractions
        points = np.empty((count, 3), dtype=np.float64)
        points[:, 0] = self.center[0] + self.radius * np.cos(angles)
        points[:, 1] = self.center[1] + self.radius * np.sin(angles)
        points[:, 2] = self.start[2] + (self.end[2] - self.start[2]) * fractions
        # NOTE: the start radius defines the circle, and a rounded end word can sit
        # slightly off it. Pinning the last point keeps the next move's start exact.
        points[-1] = self.end
        return points


def arc_spec(command):
    """Reads the center offset and direction from an arc command.

    Args:
        command (Arc): A parsed G2/G3 command.

    Returns:
        tuple[ArcSpec | None, str | None]: The spec, or None and the reason the
            command cannot be modeled as an arc.
    """
    code = getattr(command, "G", None)
    if code not in (CLOCKWISE_CODE, COUNTERCLOCKWISE_CODE):
        return None, f"it has no G2 or G3 on its line (G={code!r})"

    center = tuple(getattr(command, "arc_center", None) or ())
    i_offset = center[0] if len(center) > 0 else None
    j_offset = center[1] if len(center) > 1 else None
    if i_offset is None and j_offset is None:
        # pylint: disable-next=protected-access
        if "R" in getattr(command, "_words", {}):
            return None, "it states a radius (R), which is not supported"
        return None, (
            "it has no I or J center offset; arcs outside the XY plane "
            "(G18/G19) are not supported"
        )

    return (
        ArcSpec(
            center_offset=(float(i_offset or 0.0), float(j_offset or 0.0)),
            clockwise=code == CLOCKWISE_CODE,
        ),
        None,
    )


def arc_path(start, end, spec: ArcSpec):
    """Builds the arc from its endpoints and spec.

    Args:
        start (Sequence[float]): Start point (x, y, z).
        end (Sequence[float]): End point (x, y, z).
        spec (ArcSpec): Center offset and direction.

    Returns:
        ArcPath | None: The arc, or None when the radius is zero.
    """
    start = np.asarray(start, dtype=np.float64)[:3]
    end = np.asarray(end, dtype=np.float64)[:3]
    center = (start[0] + spec.center_offset[0], start[1] + spec.center_offset[1])
    radius = math.hypot(start[0] - center[0], start[1] - center[1])
    if radius < ZERO_TOLERANCE:
        return None
    sweep = float(_sweep(start, end, np.asarray(center), spec.clockwise))
    return ArcPath(start=start, end=end, center=center, radius=radius, sweep=sweep)


def arc_lengths(starts, ends, center_offsets, clockwise) -> np.ndarray:
    """Computes many arc lengths at once, for tabular G-code.

    Args:
        starts (np.ndarray): Shape (n, 3) start points.
        ends (np.ndarray): Shape (n, 3) end points.
        center_offsets (np.ndarray): Shape (n, 2) ``(I, J)`` offsets from the
            start points.
        clockwise (np.ndarray): Shape (n,) booleans, True for G2.

    Returns:
        np.ndarray: Shape (n,) path lengths, including helical Z travel. NaN
            where the radius is zero or a point is unknown.
    """
    starts = np.asarray(starts, dtype=np.float64)
    ends = np.asarray(ends, dtype=np.float64)
    centers = starts[:, :2] + np.asarray(center_offsets, dtype=np.float64)
    radii = np.hypot(starts[:, 0] - centers[:, 0], starts[:, 1] - centers[:, 1])
    sweeps = _sweep(starts, ends, centers, np.asarray(clockwise, dtype=bool))
    lengths = np.hypot(radii * np.abs(sweeps), ends[:, 2] - starts[:, 2])
    return np.where(radii < ZERO_TOLERANCE, np.nan, lengths)


def _sweep(start, end, center, clockwise):
    """Signed swept angle from start to end about center; negative is clockwise.

    Takes single points or stacked rows; only the X and Y columns are read.
    """
    start_angle = np.arctan2(
        start[..., 1] - center[..., 1], start[..., 0] - center[..., 0]
    )
    end_angle = np.arctan2(end[..., 1] - center[..., 1], end[..., 0] - center[..., 0])
    sweep = np.where(
        clockwise,
        np.mod(start_angle - end_angle, 2.0 * math.pi),
        np.mod(end_angle - start_angle, 2.0 * math.pi),
    )
    # Coincident XY endpoints command a full circle, not a zero-length move.
    coincident = (
        np.hypot(end[..., 0] - start[..., 0], end[..., 1] - start[..., 1])
        < ZERO_TOLERANCE
    )
    sweep = np.where(coincident, 2.0 * math.pi, sweep)
    return np.where(clockwise, -sweep, sweep)
