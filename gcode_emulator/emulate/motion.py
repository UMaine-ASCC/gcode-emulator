import logging

import numpy as np
import pandas as pd

from ..constants import ZERO_TOLERANCE
from .operations import Operation, ProcessDataArrays
from .commands import Arc
from . import arcs

_AXES = ("x", "y", "z")


def _axis_limited(path_limit, axis_limits, deltas):
    """Reduces per-axis limits to one path limit per segment.

    A straight segment scales every axis by its direction cosine, so axis k
    stays within ``L_k`` exactly when the path value stays within
    ``L_k / |u_k|``.

    Args:
        path_limit (float | None): Limit on the path value. None is unlimited.
        axis_limits (tuple): One limit per axis, ordered (x, y, z). None is
            unlimited.
        deltas (np.ndarray): Shape (N, 3) displacements. Length is irrelevant;
            a zero row is left unconstrained by the axes.

    Returns:
        float | np.ndarray | None: *path_limit* unchanged when no axis limit is
        set, otherwise a shape (N,) array holding ``inf`` where nothing binds.
    """
    if all(limit is None for limit in axis_limits):
        return path_limit

    limits = np.array(
        [np.inf if limit is None else limit for limit in axis_limits], dtype=float
    )
    lengths = np.linalg.norm(deltas, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        cosines = np.abs(np.where(lengths > ZERO_TOLERANCE, deltas / lengths, 0.0))
        per_axis = np.where(cosines > ZERO_TOLERANCE, limits / cosines, np.inf)

    reduced = per_axis.min(axis=1)
    if path_limit is not None:
        reduced = np.minimum(reduced, path_limit)
    return reduced


def _per_segment(limit, count: int) -> np.ndarray:
    """Broadcasts a scalar or per-segment limit to shape (count,), None as inf."""
    return np.broadcast_to(
        np.asarray(np.inf if limit is None else limit, dtype=float), (count,)
    )


class MotionProfile:
    """Plans a timed trajectory from programmed moves under machine kinematic limits.

    Assigns each move a `MotionSegment` (Trapezoid by default). See
    :doc:`/motion_profiles` for the planning algorithm and unit conventions.

    A per-axis limit caps each segment by that axis's direction cosine, together
    with the matching path limit. An unset axis imposes nothing.

    Args:
        max_jerk (float, optional): Maximum allowed jerk (units/s³). Used only
            by SCurve segments. Defaults to None.
        max_acceleration (float, optional): Maximum allowed path acceleration
            (units/s²). Defaults to None.
        max_velocity (float, optional): Ceiling on the path speed of every
            segment (units/s). Defaults to None.
        junction_deviation (float, optional): Junction-deviation parameter
            (same length units as positions). Larger values permit higher
            corner velocities. Also the largest gap between a G2/G3 arc and
            the chords it is planned as. Defaults to 0.05.
        traverse_feed_rate (float, optional): Rapid (G0) feed rate
            (units/minute). None leaves a rapid on the modal feed rate.
            Defaults to None.
        max_velocity_x (float, optional): X-axis velocity limit (units/s).
            Defaults to None.
        max_velocity_y (float, optional): Y-axis velocity limit (units/s).
            Defaults to None.
        max_velocity_z (float, optional): Z-axis velocity limit (units/s).
            Defaults to None.
        max_acceleration_x (float, optional): X-axis acceleration limit
            (units/s²). Defaults to None.
        max_acceleration_y (float, optional): Y-axis acceleration limit
            (units/s²). Defaults to None.
        max_acceleration_z (float, optional): Z-axis acceleration limit
            (units/s²). Defaults to None.

    Attributes:
        feed_rate_time_base_s (float): Divisor applied to feed-rate values to
            convert them from units/minute to units/second. Defaults to 60.0.
    """

    def __init__(
        self,
        max_jerk: float = None,
        max_acceleration: float = None,
        max_velocity: float = None,
        junction_deviation: float = 0.05,
        traverse_feed_rate: float = None,
        max_velocity_x: float = None,
        max_velocity_y: float = None,
        max_velocity_z: float = None,
        max_acceleration_x: float = None,
        max_acceleration_y: float = None,
        max_acceleration_z: float = None,
    ):
        self.max_jerk = max_jerk
        self.max_acceleration = max_acceleration
        self.max_velocity = max_velocity
        self.junction_deviation = junction_deviation
        self.traverse_feed_rate = traverse_feed_rate
        self.max_velocity_x = max_velocity_x
        self.max_velocity_y = max_velocity_y
        self.max_velocity_z = max_velocity_z
        self.max_acceleration_x = max_acceleration_x
        self.max_acceleration_y = max_acceleration_y
        self.max_acceleration_z = max_acceleration_z
        self._profile_type = Trapezoid

        self.feed_rate_time_base_s = 60.0

    def _axis_limits(self, quantity: str) -> tuple:
        """Returns the (x, y, z) limits for ``"max_velocity"`` or ``"max_acceleration"``."""
        return tuple(getattr(self, f"{quantity}_{axis}") for axis in _AXES)

    @property
    def profile_type(self):
        return self._profile_type

    @profile_type.setter
    def profile_type(self, t: type):
        if not issubclass(t, MotionSegment):
            raise ValueError(
                f"MotionProfile.profile_type: Must be subclass of MotionSegment. Received {t}"
            )
        self._profile_type = t

    def _compute_junction_velocities(
        self,
        initial_positions: np.ndarray,
        final_positions: np.ndarray,
        max_acceleration: float,
        junction_deviation: float,
        axis_accelerations: tuple = (None, None, None),
    ) -> np.ndarray:
        """
        Compute the maximum allowable speed at each segment boundary using the
        junction-deviation (centripetal-acceleration) model.

        The result at index ``i`` is the speed limit at the junction between
        segment ``i`` and segment ``i+1``.  The last element is always 0
        because the machine must stop at the end of a move sequence.

        The model derives from: if the tool were to follow a circular arc of
        radius R through the corner, the centripetal acceleration is v²/R.
        Setting that equal to ``max_acceleration`` and using the geometric
        relation between R, ``junction_deviation`` (the max arc-chord deviation
        δ), and the half-corner angle α gives:

            v_junction² = a_max · δ · sin(α) / (1 − sin(α))

        where α = (π − θ) / 2 and θ is the angle between the incoming and
        outgoing direction vectors.  Straight-through corners (θ≈0) yield a
        very large (effectively unconstrained) junction velocity; reversals
        (θ=π) yield zero.

        Args:
            initial_positions: Shape (N, 3) array of segment start positions.
            final_positions: Shape (N, 3) array of segment end positions.
            max_acceleration: Machine acceleration limit (units/s²).
            junction_deviation: Maximum allowed arc-chord deviation δ (same
                length units as positions).
            axis_accelerations: Per-axis acceleration limits (x, y, z) in
                units/s², applied along the change in direction at each corner.
                None is unlimited. Defaults to no axis limits.

        Returns:
            Shape (N,) array of junction velocity limits (units/s).
        """
        incoming_directions = final_positions - initial_positions
        outgoing_start_positions = np.roll(final_positions, -1, axis=0)
        outgoing_directions = outgoing_start_positions - final_positions

        incoming_norms = np.linalg.norm(incoming_directions, axis=1)
        outgoing_norms = np.linalg.norm(outgoing_directions, axis=1)

        dot_products = np.einsum("ij,ij->i", incoming_directions, outgoing_directions)
        norm_products = incoming_norms * outgoing_norms

        # Zero-length segments produce a zero denominator; treat them as straight-through.
        with np.errstate(divide="ignore", invalid="ignore"):
            cosine_angle = np.where(
                norm_products > ZERO_TOLERANCE,
                dot_products / norm_products,
                1.0,
            )
        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
        corner_angle = np.arccos(cosine_angle)  # 0 = straight, π = reversal

        # Half-corner angle α = (π − θ) / 2:
        #   θ=0 (straight)  -> α=π/2 -> sin(α)=1 -> v_junction -> ∞ (clamped by target_velocity)
        #   θ=π (reversal)  -> α=0   -> sin(α)=0 -> v_junction  = 0
        half_corner_angle = (np.pi - corner_angle) / 2.0
        sin_half_corner = np.sin(half_corner_angle)

        corner_acceleration = max_acceleration
        if any(limit is not None for limit in axis_accelerations):
            # NOTE: corner acceleration acts along the change in direction, so
            # axis limits apply along u_out - u_in rather than along either segment.
            with np.errstate(divide="ignore", invalid="ignore"):
                unit_in = np.where(
                    incoming_norms[:, None] > ZERO_TOLERANCE,
                    incoming_directions / incoming_norms[:, None],
                    0.0,
                )
                unit_out = np.where(
                    outgoing_norms[:, None] > ZERO_TOLERANCE,
                    outgoing_directions / outgoing_norms[:, None],
                    0.0,
                )
            corner_acceleration = _axis_limited(
                max_acceleration, axis_accelerations, unit_out - unit_in
            )

        if corner_acceleration is None:
            # No acceleration limit -> no corner speed constraint; machine stops at the end.
            junction_velocities = np.full(len(final_positions), np.inf)
            junction_velocities[-1] = 0.0
            return junction_velocities

        junction_denom = np.maximum(1.0 - sin_half_corner, ZERO_TOLERANCE)
        with np.errstate(invalid="ignore"):
            junction_velocity_squared = (
                corner_acceleration
                * junction_deviation
                * sin_half_corner
                / junction_denom
            )
        junction_velocities = np.sqrt(np.maximum(junction_velocity_squared, 0.0))
        # An unlimited corner acceleration leaves that corner unconstrained, as an
        # unset max_acceleration does. A reversal would otherwise compute inf * 0.
        junction_velocities = np.where(
            np.isinf(corner_acceleration), np.inf, junction_velocities
        )

        junction_velocities[-1] = 0.0  # machine stops after the last segment

        return junction_velocities

    def _forward_pass(
        self,
        distances: np.ndarray,
        target_velocities: np.ndarray,
        junction_velocities: np.ndarray,
        max_acceleration: float,
        entry_velocity: float = 0.0,
        max_jerk: float = None,
    ) -> tuple:
        """
        Forward kinematic pass: propagate achievable exit velocities from the
        first segment to the last.

        For each segment the exit velocity is the minimum of:
        - the segment's cruise target velocity,
        - the junction velocity limit at the end of the segment, and
        - the physically reachable exit speed given the entry speed and distance,
          from ``profile_type._reachable_velocity`` (``sqrt(v_entry² + 2 · a_max
          · distance)`` for constant-acceleration profiles).

        The exit of segment ``i`` becomes the entry of segment ``i+1``.

        Args:
            distances: Shape (N,) segment lengths.
            target_velocities: Shape (N,) cruise velocity ceilings (units/s).
            junction_velocities: Shape (N,) corner velocity limits (units/s).
                Index ``i`` is the limit at the boundary after segment ``i``.
            max_acceleration: Machine acceleration limit (units/s²), one value
                or a shape (N,) array with one per segment. None or ``inf`` is
                unlimited.
            entry_velocity: Speed at the very start of the sequence. Defaults
                to 0.0 (machine starts from rest).
            max_jerk: Jerk limit (units/s³) for jerk-limited profiles. Defaults
                to None.

        Returns:
            Tuple ``(segment_entry_velocities, segment_exit_velocities)``, each
            a shape (N,) array.
        """
        num_segments = len(distances)
        segment_entry_velocities = np.zeros(num_segments)
        segment_exit_velocities = np.zeros(num_segments)
        accelerations = _per_segment(max_acceleration, num_segments)
        is_limited = np.isfinite(accelerations)

        segment_entry_velocities[0] = entry_velocity
        for i in range(num_segments):
            exit_velocity_reachable = self.profile_type._reachable_velocity(
                segment_entry_velocities[i],
                distances[i],
                accelerations[i] if is_limited[i] else None,
                max_jerk,
            )
            segment_exit_velocities[i] = min(
                target_velocities[i],
                junction_velocities[i],
                exit_velocity_reachable,
            )
            if i + 1 < num_segments:
                segment_entry_velocities[i + 1] = segment_exit_velocities[i]

        return segment_entry_velocities, segment_exit_velocities

    def _backward_pass(
        self,
        distances: np.ndarray,
        segment_entry_velocities: np.ndarray,
        segment_exit_velocities: np.ndarray,
        max_acceleration: float,
        terminal_velocity: float = 0.0,
        max_jerk: float = None,
    ) -> tuple:
        """
        Backward kinematic pass: tighten entry velocities so every segment
        can decelerate to its already-constrained exit velocity.

        For each segment (walking from last to first) the entry velocity is
        capped by what still allows slowing to the exit within the segment,
        from ``profile_type._reachable_velocity`` (``sqrt(v_exit² + 2 · a_max ·
        distance)`` for constant-acceleration profiles).

        The tightened entry of segment ``i`` is propagated back as the exit
        limit of segment ``i−1``.

        After both passes the invariant ``entry[i] == exit[i-1]`` holds for
        all interior boundaries, and ``exit[-1] ≤ terminal_velocity``.

        Args:
            distances: Shape (N,) segment lengths.
            segment_entry_velocities: Shape (N,) entry velocities from the
                forward pass (mutated in place).
            segment_exit_velocities: Shape (N,) exit velocities from the
                forward pass (mutated in place).
            max_acceleration: Machine acceleration limit (units/s²), one value
                or a shape (N,) array with one per segment. None or ``inf`` is
                unlimited.
            terminal_velocity: Required speed at the very end of the sequence.
                Defaults to 0.0 (machine stops).
            max_jerk: Jerk limit (units/s³) for jerk-limited profiles. Defaults
                to None.

        Returns:
            Tuple ``(segment_entry_velocities, segment_exit_velocities)`` —
            the same arrays passed in, now tightened.
        """
        num_segments = len(distances)
        accelerations = _per_segment(max_acceleration, num_segments)
        is_limited = np.isfinite(accelerations)

        segment_exit_velocities[-1] = min(
            segment_exit_velocities[-1], terminal_velocity
        )

        for i in range(num_segments - 1, -1, -1):
            # NOTE: Reachability must match the profile's own ramps. With v² + 2ad,
            # a jerk-limited SCurve received decelerations it could not fit and
            # ran its position backward past the segment start.
            max_entry_velocity = self.profile_type._reachable_velocity(
                segment_exit_velocities[i],
                distances[i],
                accelerations[i] if is_limited[i] else None,
                max_jerk,
            )
            segment_entry_velocities[i] = min(
                segment_entry_velocities[i], max_entry_velocity
            )
            if i - 1 >= 0:
                segment_exit_velocities[i - 1] = min(
                    segment_exit_velocities[i - 1], segment_entry_velocities[i]
                )

        return segment_entry_velocities, segment_exit_velocities

    def _apply_machine_constraints(
        self,
        initial_positions: np.ndarray,
        final_positions: np.ndarray,
        target_velocities: np.ndarray,
        junction_velocities: np.ndarray,
    ) -> tuple:
        """Hook for subclasses to inject machine-specific velocity constraints.

        Called after junction velocities are computed but before the forward and
        backward passes run, so any forced stops or speed caps are automatically
        propagated through the full toolpath by the planner.

        The default implementation is a no-op.  Subclasses override this to
        enforce machine-specific rules (e.g. stop before layer changes).

        Args:
            initial_positions: Shape (N, 3) segment start positions.
            final_positions: Shape (N, 3) segment end positions.
            target_velocities: Shape (N,) cruise velocity ceilings (units/s),
                already capped by ``max_velocity`` and the per-axis limits.
            junction_velocities: Shape (N,) corner velocity limits (units/s).

        Returns:
            Tuple of (target_velocities, junction_velocities), each shape (N,).
            Return copies if you need to modify — do not mutate the inputs.
        """
        return target_velocities, junction_velocities

    def from_process_data(self, process_data, home=(0, 0, 0), _arc_specs=None):
        """
        Convert process data into a timed motion profile.

        Accepts either a ``List[ProcessData]`` or a ``ProcessDataArrays``.
        Zero-length moves (duplicate waypoints) yield ``None``.

        Example::

            planner = MotionProfile(max_acceleration=500.0, max_velocity=50.0)

            segments = list(planner.from_process_data(operation.process_data))
            segments = [s for s in segments if s is not None]
            total_time = sum(s.elapsed_time for s in segments)

        Args:
            process_data: Move data as a list of ``ProcessData`` objects or a
                pre-built ``ProcessDataArrays``.
            home: Machine position before the first move. Defaults to (0, 0, 0).
            _arc_specs: Private. Per-entry ``ArcSpec`` or None, aligned with
                ``process_data``. ``from_operation`` builds it from the commands.

        Yields:
            A ``MotionSegment`` for each move, or ``None`` for zero-length moves.
            An arc yields one ``ArcSegment`` holding its planned chords.
        """

        #
        # 1. Extract final_positions, feed_rate, and any preset elapsed_time
        #    as numpy arrays.
        #
        if isinstance(process_data, ProcessDataArrays):
            final_positions = process_data.location  # (n, 3), already numpy
            feed_rate = process_data.feed_rate  # (n,), already numpy
            preset_elapsed_time = process_data.elapsed_time  # (n,), already numpy
        else:
            n = len(process_data)
            final_positions = np.empty((n, 3), dtype=np.float64)
            feed_rate = np.empty(n, dtype=np.float64)
            preset_elapsed_time = np.empty(n, dtype=np.float64)
            for i, data in enumerate(process_data):
                final_positions[i] = data.location
                feed_rate[i] = data.feed_rate
                preset_elapsed_time[i] = data.elapsed_time or 0.0

        n = len(final_positions)
        initial_positions = np.empty_like(final_positions)
        initial_positions[0] = home
        initial_positions[1:] = final_positions[:-1]

        # Each arc becomes chords planned as ordinary segments, then regrouped.
        entry_bounds = None
        chord_scale = None
        if _arc_specs is not None:
            expanded = self._expand_arcs(
                initial_positions,
                final_positions,
                feed_rate,
                preset_elapsed_time,
                _arc_specs,
            )
            if expanded is not None:
                (
                    final_positions,
                    feed_rate,
                    preset_elapsed_time,
                    chord_scale,
                    entry_bounds,
                ) = expanded
                n = len(final_positions)
                initial_positions = np.empty_like(final_positions)
                initial_positions[0] = home
                initial_positions[1:] = final_positions[:-1]

        displacements = final_positions - initial_positions

        #
        # 2. Compute target (cruise) velocity for each segment.
        #
        # ffill propagates the last explicit feed-rate; the machine always
        # specifies a feed-rate before it begins moving, so filling with 0
        # only affects any leading stationary points.
        target_velocities = pd.Series(feed_rate).ffill().fillna(0.0).to_numpy()
        target_velocities = target_velocities / self.feed_rate_time_base_s
        velocity_limits = _axis_limited(
            self.max_velocity, self._axis_limits("max_velocity"), displacements
        )
        if velocity_limits is not None:
            target_velocities = np.minimum(target_velocities, velocity_limits)

        #
        # 3. Two-pass velocity planning.
        #
        distances = np.linalg.norm(displacements, axis=1)
        if chord_scale is not None:
            distances = distances * chord_scale
        segment_accelerations = _axis_limited(
            self.max_acceleration, self._axis_limits("max_acceleration"), displacements
        )

        junction_velocities = self._compute_junction_velocities(
            initial_positions,
            final_positions,
            self.max_acceleration,
            self.junction_deviation,
            axis_accelerations=self._axis_limits("max_acceleration"),
        )

        # A dwell forces a real stop: the machine is stationary for its whole
        # duration, so the junction immediately before it must be zero, not
        # the "straight-through" treatment _compute_junction_velocities gives
        # generic zero-length segments (duplicate waypoints, E-only primes).
        # A dwell is the only zero-distance command with elapsed_time preset
        # before planning runs (Machine._dwell sets it directly from the
        # command), so that combination is a clean, sufficient signal.
        is_dwell = (distances < ZERO_TOLERANCE) & (preset_elapsed_time > ZERO_TOLERANCE)
        dwell_indices = np.nonzero(is_dwell)[0]
        dwell_indices = dwell_indices[dwell_indices > 0]
        junction_velocities[dwell_indices - 1] = 0.0

        # Allow subclasses to inject machine-specific constraints (e.g. forced
        # stops before layer changes) before the passes lock in final velocities.
        target_velocities, junction_velocities = self._apply_machine_constraints(
            initial_positions, final_positions, target_velocities, junction_velocities
        )

        # NOTE: a junction may not exceed the next segment's ceiling. Without this
        # a feed drop leaves no deceleration, and the next segment silently clamps
        # its entry velocity.
        junction_velocities[:-1] = np.minimum(
            junction_velocities[:-1], target_velocities[1:]
        )

        segment_entry_velocities, segment_exit_velocities = self._forward_pass(
            distances,
            target_velocities,
            junction_velocities,
            segment_accelerations,
            max_jerk=self.max_jerk,
        )
        segment_entry_velocities, segment_exit_velocities = self._backward_pass(
            distances,
            segment_entry_velocities,
            segment_exit_velocities,
            segment_accelerations,
            max_jerk=self.max_jerk,
        )
        if isinstance(segment_accelerations, np.ndarray):
            segment_accelerations = [
                None if np.isinf(a) else float(a) for a in segment_accelerations
            ]
        else:
            segment_accelerations = [segment_accelerations] * n

        #
        # 4. Yield segments.
        #
        # A profile may reduce its own final_velocity below what the
        # corner-velocity/reachability passes assigned it -- e.g. SCurve
        # capping to what's achievable within its own distance under the
        # jerk limit (Trapezoid's constant-acceleration reachability model
        # matches _forward_pass/_backward_pass exactly, so this never
        # triggers for it). Carry each real segment's *actual* final_velocity
        # forward as the next real segment's entry velocity so the
        # trajectory stays velocity-continuous even when a profile had to
        # deviate from the planner's nominal assignment. Reset across a
        # zero-distance gap (dwell, duplicate point): nothing was actually
        # built there to have deviated, so the planner's own value is
        # trusted again. ConstantVelocity has no entry/exit velocity concept
        # at all (getattr default), so it never carries anything forward.
        segments = self._build_segments(
            initial_positions,
            final_positions,
            distances,
            target_velocities,
            segment_entry_velocities,
            segment_exit_velocities,
            segment_accelerations,
        )
        if entry_bounds is None:
            yield from segments
            return
        segments = list(segments)
        for start, stop in entry_bounds:
            chords = [s for s in segments[start:stop] if s is not None]
            if stop - start == 1 or not chords:
                yield segments[start] if stop - start == 1 else None
            else:
                yield ArcSegment(chords)

    def _build_segments(
        self,
        initial_positions,
        final_positions,
        distances,
        target_velocities,
        segment_entry_velocities,
        segment_exit_velocities,
        segment_accelerations,
    ):
        """Yields one ``profile_type`` segment per planned move, None if zero-length."""
        carried_entry_velocity = None
        for i in range(len(distances)):
            if distances[i] == 0.0:
                carried_entry_velocity = None
                yield None
                continue

            entry_velocity = (
                segment_entry_velocities[i]
                if carried_entry_velocity is None
                else carried_entry_velocity
            )
            segment = self.profile_type(
                initial_position=initial_positions[i],
                final_position=final_positions[i],
                initial_velocity=entry_velocity,
                target_velocity=target_velocities[i],
                final_velocity=segment_exit_velocities[i],
                max_acceleration=segment_accelerations[i],
                max_jerk=self.max_jerk,
                _distance=float(distances[i]),
            )
            carried_entry_velocity = getattr(segment, "final_velocity", None)
            yield segment

    def _expand_arcs(
        self, initial_positions, final_positions, feed_rate, preset_time, specs
    ):
        """Replaces each arc entry with the chords that approximate it.

        The sagitta of each chord equals ``junction_deviation``, the deviation the
        corner model assumes, so junction speeds reduce to the centripetal limit.

        Returns:
            tuple | None: Expanded final positions, feed rates, preset times,
                per-chord length scale, and each entry's ``(start, stop)`` index
                range. None when no entry is a modelable arc.
        """
        chord_runs = {}
        for i, spec in enumerate(specs):
            if spec is None:
                continue
            path = arcs.arc_path(initial_positions[i], final_positions[i], spec)
            if path is None:
                continue
            points = path.chord_points(self.junction_deviation)
            polyline = np.linalg.norm(
                np.diff(np.vstack([initial_positions[i], points]), axis=0), axis=1
            ).sum()
            if polyline < ZERO_TOLERANCE:
                continue
            # NOTE: chords run shorter than the arc. Scaling them to the arc
            # length keeps planned time consistent with ProcessData.distance.
            chord_runs[i] = (points, path.length / polyline)
        if not chord_runs:
            return None

        counts = np.ones(len(final_positions), dtype=np.int64)
        for i, (points, _) in chord_runs.items():
            counts[i] = len(points)
        stops = np.cumsum(counts)
        starts = stops - counts

        expanded_positions = np.repeat(final_positions, counts, axis=0)
        chord_scale = np.ones(int(stops[-1]), dtype=np.float64)
        for i, (points, scale) in chord_runs.items():
            expanded_positions[starts[i] : stops[i]] = points
            chord_scale[starts[i] : stops[i]] = scale
        return (
            expanded_positions,
            np.repeat(feed_rate, counts),
            np.repeat(preset_time, counts),
            chord_scale,
            list(zip(starts.tolist(), stops.tolist())),
        )

    def from_operation(self, operation: Operation, home=(0, 0, 0)):
        """
        Convenience wrapper around ``from_process_data`` that attaches the
        resulting profile directly to an ``Operation``.

        Reads each G2/G3 center and direction from ``operation.commands``, so
        an arc is planned as chords and returned as one ``ArcSegment``.

        Mutates ``operation`` in place: sets ``operation.motion_profile`` to
        the list of segments and writes ``elapsed_time`` back onto each
        corresponding ``ProcessData`` entry.  Returns the same object so the
        call can be chained.

        Example::

            planner = MotionProfile(max_acceleration=500.0, max_velocity=50.0)
            operation = planner.from_operation(operation)

            total_time = sum(
                pd.elapsed_time for pd in operation.process_data
            )

        Args:
            operation: The ``Operation`` to profile. Mutated in place.
            home: Machine position before the first move. Defaults to (0, 0, 0).

        Returns:
            The same ``Operation``, with ``motion_profile`` and
            ``elapsed_time`` populated.
        """
        src = operation.arrays or operation.process_data
        arc_specs = None
        commands = operation.commands or ()
        if len(commands) == len(operation.process_data) and any(
            isinstance(c, Arc) for c in commands
        ):
            arc_specs = [
                arcs.arc_spec(c)[0] if isinstance(c, Arc) else None for c in commands
            ]
        profile = list(self.from_process_data(src, home, _arc_specs=arc_specs))
        operation.motion_profile = profile
        # Write elapsed_time back to both the object list AND the cached arrays so that
        # downstream consumers (e.g. AdditivePart) see correct values from either path.
        arr = (
            operation._arrays
        )  # None if not yet built (won't be if src was process_data)
        for i, segment in enumerate(profile):
            if segment is not None:
                et = segment.elapsed_time
                operation.process_data[i].elapsed_time = et
                if arr is not None:
                    arr.elapsed_time[i] = et
        return operation


class MotionSegment:
    """Base class for the velocity model of one planned move."""

    def __init__(
        self,
        initial_position: tuple,
        final_position: tuple,
        _distance: float = None,
        **_,
    ):
        """Base class for all motion profiles

        Args:
            initial_position (tuple): Initial position
            final_position (tuple): Final position
            _distance (float, optional): Precomputed distance to skip np.linalg.norm.
        """

        if not isinstance(initial_position, (tuple, list, np.ndarray)):
            raise TypeError(
                f"Initial position must be one of (tuple, list, np.ndarray). Received {type(initial_position)}"
            )
        if not isinstance(final_position, (tuple, list, np.ndarray)):
            raise TypeError(
                f"Final position must be one of (tuple, list, np.ndarray). Received {type(final_position)}"
            )

        self.initial_position = np.array(initial_position)
        self.final_position = np.array(final_position)
        self.distance = (
            _distance
            if _distance is not None
            else np.linalg.norm(np.subtract(final_position, initial_position))
        )

        if self.distance < ZERO_TOLERANCE:
            raise ValueError(
                f"MotionProfile distance is zero: ({self.initial_position}, {self.final_position})"
            )

        self.direction = np.subtract(final_position, initial_position) / self.distance

        self._dt = 0.0

    @classmethod
    def _reachable_velocity(cls, v_from, distance, max_acceleration, max_jerk):
        """Highest speed one ramp can reach from v_from within distance.

        The planner uses this both ways: forward for the fastest exit, backward
        for the fastest entry that can still slow to v_from.

        Args:
            v_from: Speed at the slow end of the ramp (units/s).
            distance: Distance available for the ramp (units).
            max_acceleration: Acceleration limit (units/s²), or None for no limit.
            max_jerk: Jerk limit (units/s³). Unused by constant-acceleration profiles.

        Returns:
            float: Reachable speed (units/s); ``np.inf`` when unconstrained.
        """
        if max_acceleration is None:
            return np.inf
        return np.sqrt(v_from**2 + 2.0 * max_acceleration * distance)

    def _validate_time(self, t: float):
        """Raises ValueError if t is outside the valid time range [0, _dt]."""
        if not (0 <= t <= self._dt):
            raise ValueError(
                f"Time {t} is outside the valid range [0, {self.elapsed_time}]"
            )

    def calculate(self):
        pass

    def jerk(self, t: float):
        """Instantaneous jerk (da/dt) at a time (t) on the line segment initial_position, final_position"""
        return None

    def acceleration(self, t: float):
        """Instantaneous acceleration at a time (t) on the line segment initial_position, final_position"""
        return None

    def velocity(self, t: float):
        """Instantaneous velocity at a time (t) on the line segment initial_position, final_position"""
        return None

    def position(self, t: float):
        """Instantaneous position at a time (t) on the line segment initial_position, final_position"""
        return None

    @property
    def elapsed_time(self):
        """Elapsed time required to travel the line segment initial_position, final_position"""
        return self._dt

    def _s_on_segment(self, s: tuple, tol=ZERO_TOLERANCE):
        """Determines if a position (s) falls on the line segment (final_position - initial_position)

        Args:
            s (tuple): position in space
            tol (float, optional): numerical tolerance. Defaults to ZERO_TOLERANCE.

        Returns:
            bool: If position s is on segment self.final_position - self.initial_position
        """

        if not isinstance(s, (tuple, list, np.ndarray)):
            raise TypeError(
                f"position s must be one of (tuple, list, np.ndarray). Received {type(s)}"
            )
        s = np.array(s)

        ac = s - self.initial_position
        ab = self.final_position - self.initial_position

        ab_cross_ac = np.cross(ab, ac)
        if all(np.isclose(ab_cross_ac, [0.0, 0.0, 0.0], rtol=tol)):
            k_ab = np.dot(ab, ab)
            k_ac = np.dot(ab, ac)
            if k_ac < 0.0:
                return False
            elif k_ac > k_ab:
                return False
            elif abs(k_ac) < tol:
                return True
            elif abs(k_ac - k_ab) < tol:
                return True
            elif 0.0 < k_ac < k_ab:
                return True
        return False


class ConstantVelocity(MotionSegment):
    """Holds the target velocity for the whole move."""

    def __init__(
        self,
        initial_position: tuple,
        final_position: tuple,
        target_velocity: float,
        _distance: float = None,
        **_,
    ):
        """Constant Velocity motion profile"""
        # NOTE: _distance is passed on, not dropped. An arc chord's planned length
        # exceeds its endpoint span, and dropping it shortened the planned time.
        super().__init__(initial_position, final_position, _distance=_distance)
        self.v = target_velocity

        if self.v == 0.0:
            raise ValueError(
                f"ConsantVelocity Motion Profile for Line ({self.initial_position.tolist()}, {self.final_position.tolist()}). Velocity is zero. Infinite elapsed time!"
            )
        self.calculate()

    def calculate(self):
        self._dt = self.distance / self.v

    def acceleration(self, t: float):
        self._validate_time(t)
        return 0.0

    def velocity(self, t: float):
        self._validate_time(t)
        return self.v

    def position(self, t):
        self._validate_time(t)
        return self.direction * self.v * t + self.initial_position

    @property
    def elapsed_time(self):
        return super().elapsed_time

    @elapsed_time.setter
    def elapsed_time(self, dt: float):
        self._dt = dt
        if dt == 0.0:
            raise ValueError(
                f"ConsantVelocity Motion Profile for Line ({self.initial_position.tolist()}, {self.final_position.tolist()}). Elapsed time is zero. Infinite velocity!"
            )

        self.v = self.distance / dt


class LinearRamp(MotionSegment):
    """Changes velocity at constant acceleration across the whole move."""

    def __init__(
        self,
        initial_position: tuple,
        final_position: tuple,
        initial_velocity: float,
        final_velocity: float,
        max_acceleration: float = None,
        _distance: float = None,
        **_,
    ):
        """Linear Velocity motion profile"""

        super().__init__(initial_position, final_position, _distance=_distance)

        self.initial_velocity = initial_velocity
        self.final_velocity = final_velocity
        self.max_acceleration = max_acceleration

        self.calculate()

    def calculate(self):
        # From ads = vdv
        # a_c*dist = (v_f**2 - v_i**2)/2.
        self._acceleration_const = (
            self.final_velocity**2.0 - self.initial_velocity**2.0
        ) / (2.0 * self.distance)

        if self.max_acceleration and abs(self._acceleration_const) > abs(
            self.max_acceleration
        ):
            self._acceleration_const = self.max_acceleration
            self.final_velocity = np.sqrt(
                2.0 * self.max_acceleration * self.distance + self.initial_velocity**2.0
            )
            logging.warning(
                f"LinearRamp Motion Profile for Line ({self.initial_position.tolist()}, {self.final_position.tolist()}). Acceleration exceeds maximum ({self.max_acceleration}). Modifying final velocity to meet maximum acceleration criteria: {self.final_velocity}"
            )

        self._dt = (
            self.final_velocity - self.initial_velocity
        ) / self._acceleration_const

    def acceleration(self, t: float):
        self._validate_time(t)
        return self._acceleration_const

    def velocity(self, t: float):
        self._validate_time(t)
        return self.initial_velocity + self._acceleration_const * t

    def position(self, t):
        self._validate_time(t)
        return (
            0.5 * self.direction * self._acceleration_const * t**2.0
            + self.direction * self.initial_velocity * t
            + self.initial_position
        )

    @property
    def elapsed_time(self):
        return super().elapsed_time

    @elapsed_time.setter
    def elapsed_time(self, dt):
        self._dt = dt
        self._acceleration_const = (self.final_velocity - self.initial_velocity) / dt
        if self.max_acceleration and abs(self._acceleration_const) > abs(
            self.max_acceleration
        ):
            self._acceleration_const = self.max_acceleration
            self.final_velocity = self.max_acceleration * dt + self.initial_velocity
            logging.warning(
                f"LinearRamp Motion Profile for Line ({self.initial_position.tolist()}, {self.final_position.tolist()}). Acceleration exceeds maximum ({self.max_acceleration}). Modifying final velocity to meet maximum acceleration criteria: {self.final_velocity}"
            )


class Trapezoid(MotionSegment):
    """Accelerates at a constant rate, cruises, and decelerates."""

    def __init__(
        self,
        initial_position: tuple,
        final_position: tuple,
        initial_velocity: float,
        target_velocity: float,
        final_velocity: float = None,
        max_acceleration: float = None,
        _distance: float = None,
        **_,
    ):
        """
        Models a trapezoidal motion profile for a linear segment.

        This profile consists of three phases:

        1. A constant acceleration phase to ramp up to a maximum velocity.
        2. A constant velocity phase.
        3. A constant deceleration phase to ramp down to a final velocity.

        The profile operates in one of two modes:
        - **Distance-Limited:** If `max_acceleration` is not provided, the profile shape
        is determined by assuming the ramp-up and ramp-down phases each occupy
        one-third of the total move distance.
        - **Acceleration-Limited:** If `max_acceleration` is provided, this limit is
        enforced. This may result in a "triangular" or "linear ramp" profile
        if the move is too short to reach the requested maximum velocity.

        Args:
            initial_position (tuple): The starting coordinate of the move.
            final_position (tuple): The ending coordinate of the move.
            initial_velocity (float): The velocity at the start of the move.
            target_velocity (float): The target cruising velocity for the move.
            final_velocity (float, optional): The velocity at the end of the move.
                If None, defaults to `initial_velocity`.
            max_acceleration (float, optional): The maximum allowed acceleration
                and deceleration. If None, the profile is distance-limited.
        """

        super().__init__(initial_position, final_position, _distance=_distance)

        self.initial_velocity = initial_velocity
        if final_velocity is None:
            final_velocity = initial_velocity
        self.final_velocity = final_velocity
        self.target_velocity = target_velocity

        # specifies ramp up and ramp down distances
        # This is the default, which is only applied to the case where no acceleration limit is provided
        self._ramp: tuple = (1 / 3.0 * self.distance, 1 / 3.0 * self.distance)

        # Check to make sure that the max velocity is greater than initial and final
        if self.initial_velocity > self.target_velocity:
            self.initial_velocity = self.target_velocity
        if self.final_velocity > self.target_velocity:
            self.final_velocity = self.target_velocity

        self.max_acceleration = max_acceleration
        if self.max_acceleration:
            self._acceleration_limited_profile()
        else:
            self._distance_limited_profile()

        self.s_space = ()
        self.t_space = ()
        self.calculate()

    def calculate(self):
        """Calculates the final position and time frames for the profile.

        This method uses the finalized ramp distances (`self._ramp`) and the
        calculated accelerations to determine the duration of each motion phase.
        It populates the `s_space` (position) and `t_space` (time) tuples
        that define the boundaries of the three motion phases.
        """
        self.s_space = (
            self.initial_position,
            self.direction * self._ramp[0] + self.initial_position,
            self.final_position - self.direction * self._ramp[1],
            self.final_position,
        )

        # Phase time = phase distance / average phase velocity. For a constant-
        # acceleration ramp this equals (v_target - v_entry) / a, but unlike that
        # form it stays correct when the velocity change is zero: a ramp phase
        # that was allocated distance but no speed change is a cruise over that
        # distance, not an instantaneous jump (issue #113 — the old Δv/a form
        # made steady-state moves take d/3 / v, tripling apparent speed).
        ramp_up_avg_velocity = 0.5 * (self.initial_velocity + self.target_velocity)
        t_ramp_up = (
            self._ramp[0] / ramp_up_avg_velocity
            if self._ramp[0] > 0.0 and ramp_up_avg_velocity > 0.0
            else 0.0
        )

        ramp_down_avg_velocity = 0.5 * (self.target_velocity + self.final_velocity)
        t_ramp_down = (
            self._ramp[1] / ramp_down_avg_velocity
            if self._ramp[1] > 0.0 and ramp_down_avg_velocity > 0.0
            else 0.0
        )

        t_const_velocity = (
            (self.distance - (self._ramp[0] + self._ramp[1])) / self.target_velocity
            if (self.target_velocity > 0)
            else 0.0
        )

        self._dt = t_ramp_up + t_const_velocity + t_ramp_down
        self.t_space = (0.0, t_ramp_up, t_ramp_up + t_const_velocity, self._dt)

    def _calculate_ramp_distances(self):
        """Calculates the theoretical distances for ramp-up and ramp-down phases.

        Uses the current instance attributes (`target_velocity`, `initial_velocity`,
        `final_velocity`, and ramp accelerations) to compute the distance required
        for acceleration and deceleration based on the standard kinematic equation:
        d = (v_f^2 - v_i^2) / 2a.

        Returns:
            tuple[float, float]: A tuple containing the (ramp_up_distance, ramp_down_distance).
        """
        ramp_up_distance = (
            self.target_velocity**2.0 - self.initial_velocity**2.0
        ) / (2.0 * self._ramp_up_acceleration)
        ramp_down_distance = (
            self.target_velocity**2.0 - self.final_velocity**2.0
        ) / (2.0 * self._ramp_down_acceleration)

        return ramp_up_distance, ramp_down_distance

    def _distance_limited_profile(self):
        """
        Calculates profile accelerations when no `max_acceleration` is given.

        This method handles the "distance-limited" case. It uses the default
        ramp distance assumption (that each ramp phase occupies 1/3 of the
        total move distance) to derive the necessary accelerations required
        to achieve the requested velocity profile.

        Side Effects:
            Sets the following instance attributes:
            - `self._ramp_up_acceleration`
            - `self._ramp_down_acceleration`
        """

        self._ramp_up_acceleration = (
            self.target_velocity**2.0 - self.initial_velocity**2.0
        ) / (2.0 * self._ramp[0])
        self._ramp_down_acceleration = (
            self.target_velocity**2.0 - self.final_velocity**2.0
        ) / (2.0 * self._ramp[1])

    def _acceleration_limited_profile(self):
        """Adjusts the profile parameters when an acceleration limit is provided.

        This helper method handles acceleration-limited scenarios by determining if
        the requested `target_velocity` is physically achievable given the move
        distance and `max_acceleration`.

        It handles three distinct cases:

        1.  **Full Trapezoid:** If the move is long enough, the profile remains a
            standard trapezoid, and no velocity parameters are changed.
        2.  **Triangular Profile:** If the move is too short to reach the requested
            `target_velocity` and then decelerate, the profile becomes triangular.
            The `target_velocity` is lowered to the true physical peak achievable for
            the given distance and constraints.
        3.  **Linear Ramp:** In the extreme case that the move is too short to even
            achieve the target `final_velocity`, the profile degenerates into a
            simple linear ramp. Both `target_velocity` and `final_velocity` are
            capped at the theoretical maximum, and the deceleration phase is removed.

        Side Effects:
            Modifies several instance attributes based on the calculated profile:
            - `self.target_velocity`: May be lowered to the physically achievable peak.
            - `self.final_velocity`: May be lowered if it's unachievable.
            - `self._ramp_up_acceleration`: Set to `self.max_acceleration`.
            - `self._ramp_down_acceleration`: Set to `self.max_acceleration` or 0.
            - `self._dt`, `self.t_space`, `self.s_space`: Set directly in the
            linear ramp case.
        """
        if self.max_acceleration is None:
            return

        self._ramp_up_acceleration = self.max_acceleration
        self._ramp_down_acceleration = self.max_acceleration

        # Case 3: Linear Ramp
        # We do not have enough distance to actually even achieve the specified final velocity
        # This is the absolute maximum velocity acheivable if the entire distance were a linear ramp
        theoretical_max = np.sqrt(
            2.0 * self.max_acceleration * self.distance + self.initial_velocity**2.0
        )
        if (
            theoretical_max < self.target_velocity
            and theoretical_max < self.final_velocity
        ):
            self.final_velocity = theoretical_max
            self.target_velocity = theoretical_max
            self._ramp_down_acceleration = 0.0
            self._ramp = (self.distance, 0.0)
            return

        # Determine if we have enough distance to achieve the max velocity
        # If we do not, then re-calculate the maximum velocity assuming that the ramp up/down uses 1/3 of the available distance
        ramp_up, ramp_down = self._calculate_ramp_distances()
        original_target_velocity = self.target_velocity
        if (ramp_up + ramp_down) >= self.distance:

            # Case 2: Triangular profile
            # from V_f**2. = V_i**2 + 2*a*d we can derive
            # 2*V_max**2 - V_i**2 - V_f**2 = 2*a*d
            # Assuming that ramp_up + ramp_down = distance AND a = a_max
            self.target_velocity = np.sqrt(
                self.max_acceleration * self.distance
                + 0.5 * (self.initial_velocity**2.0 + self.final_velocity**2.0)
            )
            self._ramp = self._calculate_ramp_distances()
            logging.warning(
                f"Trapezoid Profile for line {self.initial_position.tolist()} -> {self.final_position.tolist()}: "
                f"The requested max velocity ({original_target_velocity}) was unachievable with the "
                f"max acceleration limit ({self.max_acceleration}). "
                f"Max velocity has been reduced to {self.target_velocity}."
            )
        else:
            self._ramp = (ramp_up, ramp_down)

    def acceleration(self, t: float):
        self._validate_time(t)
        if t <= self.t_space[1]:
            return self._ramp_up_acceleration
        elif self.t_space[1] < t <= self.t_space[2]:
            return 0.0
        elif t <= self.t_space[3]:
            return -self._ramp_down_acceleration
        return None

    def velocity(self, t: float):
        self._validate_time(t)
        if t <= self.t_space[1]:
            return self.initial_velocity + self._ramp_up_acceleration * t
        elif self.t_space[1] < t <= self.t_space[2]:
            return self.target_velocity
        elif t <= self.t_space[3]:
            return self.target_velocity - self._ramp_down_acceleration * (
                t - self.t_space[2]
            )
        return None

    def position(self, t):
        self._validate_time(t)
        if t <= self.t_space[1]:
            return (
                0.5 * self._ramp_up_acceleration * self.direction * t**2.0
                + self.initial_velocity * t * self.direction
                + self.initial_position
            )
        elif self.t_space[1] < t <= self.t_space[2]:
            return self.s_space[1] + self.target_velocity * self.direction * (
                t - self.t_space[1]
            )
        elif t <= self.t_space[3]:
            return (
                -0.5
                * self._ramp_down_acceleration
                * self.direction
                * (t - self.t_space[2]) ** 2.0
                + self.target_velocity * self.direction * (t - self.t_space[2])
                + self.s_space[2]
            )
        return None


class SCurve(MotionSegment):
    """Runs a jerk-limited ramp, a cruise, and a jerk-limited ramp."""

    def __init__(
        self,
        initial_position: tuple,
        final_position: tuple,
        initial_velocity: float,
        target_velocity: float,
        final_velocity: float = None,
        max_acceleration: float = None,
        max_jerk: float = None,
        _distance: float = None,
        **_,
    ):
        """
        Models an S-curve motion profile for a linear segment.

        The acceleration profile is trapezoidal (rather than step-wise), giving
        continuous acceleration and bounded jerk. The profile has up to seven
        phases: three for ramp-up, a constant-velocity cruise, and three for
        ramp-down.

        The profile operates in one of two modes:

        - **Distance-Limited:** If `max_jerk` is not provided, ramp-up and
          ramp-down each occupy one-third of the total move distance, and the
          required accelerations are derived from that constraint.
        - **Jerk-Limited:** If `max_jerk` is provided, it governs the
          acceleration shape. If `max_acceleration` is also supplied it acts as
          a ceiling on the jerk-derived acceleration. The `target_velocity` is
          reduced automatically when the move is too short for the requested
          velocity (triangular case).

        Args:
            initial_position (tuple): The starting coordinate of the move.
            final_position (tuple): The ending coordinate of the move.
            initial_velocity (float): The velocity at the start of the move.
            target_velocity (float): The target cruising velocity.
            final_velocity (float, optional): The velocity at the end of the
                move. If None, defaults to `initial_velocity`.
            max_acceleration (float, optional): Acceleration ceiling used only
                in jerk-limited mode. Ignored in distance-limited mode.
            max_jerk (float, optional): Maximum jerk. If provided the profile
                is jerk-limited; if None it is distance-limited.
            _distance (float, optional): Planned path length. Defaults to the
                straight-line distance between the endpoints.
        """
        # NOTE: see ConstantVelocity; an arc chord's planned length is not its span.
        super().__init__(initial_position, final_position, _distance=_distance)

        self.initial_velocity = initial_velocity
        if final_velocity is None:
            final_velocity = initial_velocity
        self.final_velocity = final_velocity
        self.target_velocity = target_velocity

        if self.initial_velocity > self.target_velocity:
            self.initial_velocity = self.target_velocity
        if self.final_velocity > self.target_velocity:
            self.final_velocity = self.target_velocity

        self.max_acceleration = max_acceleration
        self.max_jerk = max_jerk

        self.t_space = ()
        self.s_space = ()

        if self.max_jerk:
            self._jerk_limited_profile()
        else:
            self._distance_limited_profile()

        self.calculate()

    @staticmethod
    def _scurve_ramp_distance(v_start, v_end, a_max):
        """Distance covered by one S-curve ramp segment.

        For an S-curve ramp the average velocity equals (v_start + v_end)/2 and
        the ramp duration is (3/2)*|dv|/a_max, so distance = t_ramp * v_avg.
        """
        if a_max <= 0 or abs(v_end - v_start) < ZERO_TOLERANCE:
            return 0.0
        t_ramp = (3.0 / 2.0) * abs(v_end - v_start) / a_max
        return t_ramp * (v_start + v_end) / 2.0

    @classmethod
    def _reachable_velocity(cls, v_from, distance, max_acceleration, max_jerk):
        """Inverts ``_scurve_ramp_distance`` for the jerk-limited ramp.

        Uncapped, a = sqrt(j·dv/2), so with x = sqrt(dv) the ramp distance gives
        the cubic x³ + 2·v_from·x − (4/3)·d·sqrt(j/2) = 0 with one real root.
        Past the acceleration cap the ramp distance is quadratic in dv.

        Args:
            v_from: Speed at the slow end of the ramp (units/s).
            distance: Distance available for the ramp (units).
            max_acceleration: Acceleration cap (units/s²), or None.
            max_jerk: Jerk limit (units/s³). Without it the profile is
                distance-limited and the base rule applies.

        Returns:
            float: Reachable speed (units/s).
        """
        if not max_jerk:
            return super()._reachable_velocity(
                v_from, distance, max_acceleration, max_jerk
            )
        p = 2.0 * v_from
        q = (4.0 / 3.0) * distance * np.sqrt(max_jerk / 2.0)
        root = np.sqrt(q**2 / 4.0 + p**3 / 27.0)
        dv = (np.cbrt(q / 2.0 + root) + np.cbrt(q / 2.0 - root)) ** 2
        if max_acceleration and np.sqrt(max_jerk * dv / 2.0) > max_acceleration:
            dv = -v_from + np.sqrt(
                v_from**2 + (4.0 / 3.0) * max_acceleration * distance
            )
        return v_from + dv

    def _scurve_max_reachable_velocity(self, v_start, distance):
        """Binary search for the velocity reachable via a single jerk-limited
        ramp from v_start covering exactly distance (no cruise, no separate
        ramp-down phase). `_scurve_ramp_distance` is monotonically increasing
        in the velocity delta, so this is well-posed.
        """
        lo = v_start
        hi = self.target_velocity
        for _ in range(64):
            mid = (lo + hi) / 2.0
            dv = mid - v_start
            a = np.sqrt(self.max_jerk * dv / 2.0) if dv > ZERO_TOLERANCE else 0.0
            if self.max_acceleration:
                a = min(a, self.max_acceleration)
            d = self._scurve_ramp_distance(v_start, mid, a)
            if d < distance:
                lo = mid
            else:
                hi = mid
            if (hi - lo) < ZERO_TOLERANCE:
                break
        return (lo + hi) / 2.0

    def _distance_limited_profile(self):
        """Derives ramp accelerations from the 1/3-distance assumption.

        Each ramp (up and down) occupies one-third of the total move distance.
        The required acceleration is back-calculated from the S-curve kinematics:
            a = (9/4) * (v_target^2 - v_end^2) / distance
        """
        d = self.distance
        dv_up = self.target_velocity - self.initial_velocity
        dv_down = self.target_velocity - self.final_velocity

        self._ramp_up_acceleration = (
            (9.0 / 4.0) * (self.target_velocity**2 - self.initial_velocity**2) / d
            if dv_up > ZERO_TOLERANCE
            else 0.0
        )
        self._ramp_down_acceleration = (
            (9.0 / 4.0) * (self.target_velocity**2 - self.final_velocity**2) / d
            if dv_down > ZERO_TOLERANCE
            else 0.0
        )

    def _jerk_limited_profile(self):
        """Derives ramp accelerations from max_jerk (with optional max_acceleration cap).

        Reduces target_velocity via binary search if the combined ramp distances
        exceed the move distance (triangular case).
        """
        dv_up = self.target_velocity - self.initial_velocity
        dv_down = self.target_velocity - self.final_velocity

        a_up = np.sqrt(self.max_jerk * dv_up / 2.0) if dv_up > ZERO_TOLERANCE else 0.0
        a_down = (
            np.sqrt(self.max_jerk * dv_down / 2.0) if dv_down > ZERO_TOLERANCE else 0.0
        )

        if self.max_acceleration:
            a_up = min(a_up, self.max_acceleration)
            a_down = min(a_down, self.max_acceleration)

        d_up = self._scurve_ramp_distance(
            self.initial_velocity, self.target_velocity, a_up
        )
        d_down = self._scurve_ramp_distance(
            self.final_velocity, self.target_velocity, a_down
        )

        if d_up + d_down >= self.distance:
            theoretical_max = self._scurve_max_reachable_velocity(
                self.initial_velocity, self.distance
            )
            if (
                theoretical_max < self.target_velocity
                and theoretical_max < self.final_velocity
            ):
                # Case 3: even a single ramp from initial_velocity can't reach
                # the required final_velocity within this segment's distance
                # (e.g. a short segment immediately after a big velocity
                # change). _solve_peak_velocity can't handle this -- its
                # search range collapses to a point when final_velocity ==
                # target_velocity, so it always "converges" back to the
                # original, infeasible target. Cap both target and final
                # velocity to what's achievable, mirroring Trapezoid's
                # linear-ramp case (_acceleration_limited_profile).
                original_target = self.target_velocity
                original_final = self.final_velocity
                self.target_velocity = theoretical_max
                self.final_velocity = theoretical_max
                dv_up = self.target_velocity - self.initial_velocity
                a_up = (
                    np.sqrt(self.max_jerk * dv_up / 2.0)
                    if dv_up > ZERO_TOLERANCE
                    else 0.0
                )
                if self.max_acceleration:
                    a_up = min(a_up, self.max_acceleration)
                a_down = 0.0
                logging.warning(
                    f"SCurve Profile for line {self.initial_position.tolist()} -> {self.final_position.tolist()}: "
                    f"The requested final velocity ({original_final}) was unreachable within the "
                    f"segment distance ({self.distance}) under the max jerk limit ({self.max_jerk}). "
                    f"Target ({original_target}) and final velocity have been reduced to {theoretical_max}."
                )
            else:
                original_target = self.target_velocity
                self.target_velocity = self._solve_peak_velocity()
                dv_up = self.target_velocity - self.initial_velocity
                dv_down = self.target_velocity - self.final_velocity
                a_up = (
                    np.sqrt(self.max_jerk * dv_up / 2.0)
                    if dv_up > ZERO_TOLERANCE
                    else 0.0
                )
                a_down = (
                    np.sqrt(self.max_jerk * dv_down / 2.0)
                    if dv_down > ZERO_TOLERANCE
                    else 0.0
                )
                if self.max_acceleration:
                    a_up = min(a_up, self.max_acceleration)
                    a_down = min(a_down, self.max_acceleration)
                logging.warning(
                    f"SCurve Profile for line {self.initial_position.tolist()} -> {self.final_position.tolist()}: "
                    f"The requested max velocity ({original_target}) was unachievable with the "
                    f"max jerk limit ({self.max_jerk}). "
                    f"Max velocity has been reduced to {self.target_velocity}."
                )

        self._ramp_up_acceleration = a_up
        self._ramp_down_acceleration = a_down

    def _solve_peak_velocity(self):
        """Binary search for the peak velocity when ramp distances exceed move distance."""
        lo = max(self.initial_velocity, self.final_velocity)
        hi = self.target_velocity
        for _ in range(64):
            mid = (lo + hi) / 2.0
            dv_up = mid - self.initial_velocity
            dv_down = mid - self.final_velocity
            a_up = (
                np.sqrt(self.max_jerk * dv_up / 2.0) if dv_up > ZERO_TOLERANCE else 0.0
            )
            a_down = (
                np.sqrt(self.max_jerk * dv_down / 2.0)
                if dv_down > ZERO_TOLERANCE
                else 0.0
            )
            if self.max_acceleration:
                a_up = min(a_up, self.max_acceleration)
                a_down = min(a_down, self.max_acceleration)
            d_up = self._scurve_ramp_distance(self.initial_velocity, mid, a_up)
            d_down = self._scurve_ramp_distance(self.final_velocity, mid, a_down)
            if d_up + d_down < self.distance:
                lo = mid
            else:
                hi = mid

            # early exit
            if (hi - lo) < ZERO_TOLERANCE:
                break

        return (lo + hi) / 2.0

    def calculate(self):
        """Builds s_space and t_space from the ramp accelerations."""
        a_up = self._ramp_up_acceleration
        a_down = self._ramp_down_acceleration

        dv_up = self.target_velocity - self.initial_velocity
        dv_down = self.target_velocity - self.final_velocity

        t_ramp_up = (3.0 / 2.0) * dv_up / a_up if a_up > ZERO_TOLERANCE else 0.0
        t_ramp_down = (3.0 / 2.0) * dv_down / a_down if a_down > ZERO_TOLERANCE else 0.0

        dt_up = t_ramp_up / 3.0
        dt_down = t_ramp_down / 3.0

        # Ramp-up positions (forward from initial_position)
        if t_ramp_up > ZERO_TOLERANCE:
            s1 = (
                (a_up / (2.0 * t_ramp_up)) * self.direction * dt_up**3
                + self.initial_velocity * self.direction * dt_up
                + self.initial_position
            )
            v1 = (3.0 * a_up / (2.0 * t_ramp_up)) * dt_up**2 + self.initial_velocity
            s2 = (
                (a_up / 2.0) * self.direction * dt_up**2
                + v1 * self.direction * dt_up
                + s1
            )
            v2 = v1 + a_up * dt_up
            s3 = (
                (a_up / 2.0) * self.direction * dt_up**2
                - (a_up / (2.0 * t_ramp_up)) * self.direction * dt_up**3
                + v2 * self.direction * dt_up
                + s2
            )
        else:
            s1 = s2 = s3 = self.initial_position.copy()

        ramp_up_distance = np.linalg.norm(s3 - self.initial_position)

        # Ramp-down total distance; s4 is placed so that ramp-down ends at final_position
        ramp_down_distance = (
            t_ramp_down * (self.target_velocity + self.final_velocity) / 2.0
        )
        s4 = self.final_position - ramp_down_distance * self.direction

        cruise_distance = self.distance - ramp_up_distance - ramp_down_distance
        if cruise_distance < -ZERO_TOLERANCE:
            logging.warning(
                f"SCurve Motion profile for Line ({self.initial_position.tolist()}, {self.final_position.tolist()}). "
                f"Ramp distances ({ramp_up_distance:.3f} + {ramp_down_distance:.3f}) exceed line distance {self.distance:.3f}"
            )
            cruise_distance = 0.0

        t_cruise = (
            cruise_distance / self.target_velocity
            if self.target_velocity > ZERO_TOLERANCE
            else 0.0
        )

        # Ramp-down positions (forward from s4 at v_target toward final_position)
        if t_ramp_down > ZERO_TOLERANCE:
            v5 = (
                self.target_velocity - (3.0 * a_down / (2.0 * t_ramp_down)) * dt_down**2
            )
            s5 = (
                self.target_velocity * self.direction * dt_down
                - (a_down / (2.0 * t_ramp_down)) * self.direction * dt_down**3
                + s4
            )
            s6 = (
                v5 * self.direction * dt_down
                - (a_down / 2.0) * self.direction * dt_down**2
                + s5
            )
        else:
            s5 = s6 = self.final_position.copy()

        self.s_space = [
            self.initial_position,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6,
            self.final_position,
        ]

        self._dt = t_ramp_up + t_cruise + t_ramp_down
        self.t_space = [
            0.0,
            dt_up,
            2.0 * dt_up,
            t_ramp_up,
            t_ramp_up + t_cruise,
            t_ramp_up + t_cruise + dt_down,
            t_ramp_up + t_cruise + 2.0 * dt_down,
            self._dt,
        ]

    # ------------------------------------------------------------------
    # Kinematic query functions
    # ------------------------------------------------------------------

    def jerk(self, t):
        super().jerk(t)
        t_ramp_up = self.t_space[3]
        t_ramp_down = self.t_space[7] - self.t_space[4]
        a_up = self._ramp_up_acceleration
        a_down = self._ramp_down_acceleration

        if t <= self.t_space[1]:
            return 3.0 * a_up / t_ramp_up if t_ramp_up > ZERO_TOLERANCE else 0.0
        elif self.t_space[1] < t <= self.t_space[2]:
            return 0.0
        elif self.t_space[2] < t <= self.t_space[3]:
            return -3.0 * a_up / t_ramp_up if t_ramp_up > ZERO_TOLERANCE else 0.0
        elif self.t_space[3] < t <= self.t_space[4]:
            return 0.0
        elif self.t_space[4] < t <= self.t_space[5]:
            return -3.0 * a_down / t_ramp_down if t_ramp_down > ZERO_TOLERANCE else 0.0
        elif self.t_space[5] < t <= self.t_space[6]:
            return 0.0
        elif self.t_space[6] < t <= self.t_space[7]:
            return 3.0 * a_down / t_ramp_down if t_ramp_down > ZERO_TOLERANCE else 0.0

    def acceleration(self, t):
        self._validate_time(t)
        t_ramp_up = self.t_space[3]
        t_ramp_down = self.t_space[7] - self.t_space[4]
        a_up = self._ramp_up_acceleration
        a_down = self._ramp_down_acceleration

        if t <= self.t_space[1]:
            return (3.0 * a_up / t_ramp_up) * t if t_ramp_up > ZERO_TOLERANCE else 0.0
        elif self.t_space[1] < t <= self.t_space[2]:
            return a_up
        elif self.t_space[2] < t <= self.t_space[3]:
            return a_up - (3.0 * a_up / t_ramp_up) * (t - self.t_space[2])
        elif self.t_space[3] < t <= self.t_space[4]:
            return 0.0
        elif self.t_space[4] < t <= self.t_space[5]:
            return (
                -(3.0 * a_down / t_ramp_down) * (t - self.t_space[4])
                if t_ramp_down > ZERO_TOLERANCE
                else 0.0
            )
        elif self.t_space[5] < t <= self.t_space[6]:
            return -a_down
        elif self.t_space[6] < t <= self.t_space[7]:
            return -a_down + (3.0 * a_down / t_ramp_down) * (t - self.t_space[6])

    def velocity(self, t):
        self._validate_time(t)
        t_ramp_up = self.t_space[3]
        t_ramp_down = self.t_space[7] - self.t_space[4]
        a_up = self._ramp_up_acceleration
        a_down = self._ramp_down_acceleration

        if t <= self.t_space[1]:
            return (
                (3.0 * a_up / (2.0 * t_ramp_up)) * t**2 + self.initial_velocity
                if t_ramp_up > ZERO_TOLERANCE
                else self.initial_velocity
            )
        elif self.t_space[1] < t <= self.t_space[2]:
            dt = t - self.t_space[1]
            v1 = (3.0 * a_up / (2.0 * t_ramp_up)) * (
                t_ramp_up / 3.0
            ) ** 2 + self.initial_velocity
            return a_up * dt + v1
        elif self.t_space[2] < t <= self.t_space[3]:
            dt = t - self.t_space[2]
            v1 = (3.0 * a_up / (2.0 * t_ramp_up)) * (
                t_ramp_up / 3.0
            ) ** 2 + self.initial_velocity
            v2 = a_up * (t_ramp_up / 3.0) + v1
            return a_up * dt - (3.0 * a_up / (2.0 * t_ramp_up)) * dt**2 + v2
        elif self.t_space[3] < t <= self.t_space[4]:
            return self.target_velocity
        elif self.t_space[4] < t <= self.t_space[5]:
            dt = t - self.t_space[4]
            return (
                self.target_velocity - (3.0 * a_down / (2.0 * t_ramp_down)) * dt**2
                if t_ramp_down > ZERO_TOLERANCE
                else self.target_velocity
            )
        elif self.t_space[5] < t <= self.t_space[6]:
            dt = t - self.t_space[5]
            v5 = (
                self.target_velocity
                - (3.0 * a_down / (2.0 * t_ramp_down)) * (t_ramp_down / 3.0) ** 2
            )
            return v5 - a_down * dt
        elif self.t_space[6] < t <= self.t_space[7]:
            dt = t - self.t_space[6]
            v5 = (
                self.target_velocity
                - (3.0 * a_down / (2.0 * t_ramp_down)) * (t_ramp_down / 3.0) ** 2
            )
            v6 = v5 - a_down * (t_ramp_down / 3.0)
            return v6 - a_down * dt + (3.0 * a_down / (2.0 * t_ramp_down)) * dt**2

    def position(self, t):
        self._validate_time(t)
        t_ramp_up = self.t_space[3]
        t_ramp_down = self.t_space[7] - self.t_space[4]
        a_up = self._ramp_up_acceleration
        a_down = self._ramp_down_acceleration

        if t <= self.t_space[1]:
            cubic = (
                (a_up / (2.0 * t_ramp_up)) * t**3 if t_ramp_up > ZERO_TOLERANCE else 0.0
            )
            return (
                cubic * self.direction
                + self.initial_velocity * self.direction * t
                + self.initial_position
            )
        elif self.t_space[1] < t <= self.t_space[2]:
            dt = t - self.t_space[1]
            v1 = self.velocity(self.t_space[1])
            return (
                (a_up / 2.0) * self.direction * dt**2
                + v1 * self.direction * dt
                + self.s_space[1]
            )
        elif self.t_space[2] < t <= self.t_space[3]:
            dt = t - self.t_space[2]
            v2 = self.velocity(self.t_space[2])
            return (
                (a_up / 2.0) * self.direction * dt**2
                - (a_up / (2.0 * t_ramp_up)) * self.direction * dt**3
                + v2 * self.direction * dt
                + self.s_space[2]
            )
        elif self.t_space[3] < t <= self.t_space[4]:
            dt = t - self.t_space[3]
            return self.target_velocity * self.direction * dt + self.s_space[3]
        elif self.t_space[4] < t <= self.t_space[5]:
            dt = t - self.t_space[4]
            cubic = (
                (a_down / (2.0 * t_ramp_down)) * dt**3
                if t_ramp_down > ZERO_TOLERANCE
                else 0.0
            )
            return (
                self.target_velocity * self.direction * dt
                - cubic * self.direction
                + self.s_space[4]
            )
        elif self.t_space[5] < t <= self.t_space[6]:
            dt = t - self.t_space[5]
            v5 = self.velocity(self.t_space[5])
            return (
                v5 * self.direction * dt
                - (a_down / 2.0) * self.direction * dt**2
                + self.s_space[5]
            )
        elif self.t_space[6] < t <= self.t_space[7]:
            dt = t - self.t_space[6]
            v6 = self.velocity(self.t_space[6])
            return (
                v6 * self.direction * dt
                - (a_down / 2.0) * self.direction * dt**2
                + (a_down / (2.0 * t_ramp_down)) * self.direction * dt**3
                + self.s_space[6]
            )


class ArcSegment(MotionSegment):
    """One G2/G3 move, planned as a run of chord segments.

    The chords follow the arc within ``junction_deviation``. Evaluating the
    segment at time ``t`` delegates to the chord active at that time.

    Attributes:
        chords (list[MotionSegment]): The planned chords, in path order.
    """

    def __init__(self, chords):
        """Initializes an arc segment from its planned chords.

        Args:
            chords (Sequence[MotionSegment]): Consecutive chord segments.

        Raises:
            ValueError: If ``chords`` is empty.
        """
        if not chords:
            raise ValueError(
                f"ArcSegment needs at least one chord. Received {chords!r}"
            )
        self.chords = list(chords)
        super().__init__(
            self.chords[0].initial_position,
            self.chords[-1].final_position,
            _distance=float(sum(c.distance for c in self.chords)),
        )
        first, last = self.chords[0], self.chords[-1]
        self.initial_velocity = getattr(
            first, "initial_velocity", getattr(first, "v", None)
        )
        # A short first chord can cap its own target, so report the highest one.
        self.target_velocity = max(
            getattr(c, "target_velocity", getattr(c, "v", 0.0)) for c in self.chords
        )
        self.final_velocity = getattr(last, "final_velocity", getattr(last, "v", None))
        self._chord_end_times = np.cumsum([c.elapsed_time for c in self.chords])
        self._dt = float(self._chord_end_times[-1])

    def _chord_at(self, t: float):
        """Returns the chord active at time ``t`` and the time local to it."""
        self._validate_time(t)
        index = int(np.searchsorted(self._chord_end_times, t, side="left"))
        index = min(index, len(self.chords) - 1)
        chord_start = self._chord_end_times[index - 1] if index > 0 else 0.0
        chord = self.chords[index]
        return chord, min(max(t - chord_start, 0.0), chord.elapsed_time)

    def jerk(self, t: float):
        """Instantaneous jerk at time ``t``, from the chord active then."""
        chord, local_t = self._chord_at(t)
        return chord.jerk(local_t)

    def acceleration(self, t: float):
        """Instantaneous acceleration at time ``t``, from the chord active then."""
        chord, local_t = self._chord_at(t)
        return chord.acceleration(local_t)

    def velocity(self, t: float):
        """Instantaneous speed at time ``t``, from the chord active then."""
        chord, local_t = self._chord_at(t)
        return chord.velocity(local_t)

    def position(self, t: float):
        """Position at time ``t``, on the chord active then."""
        chord, local_t = self._chord_at(t)
        return chord.position(local_t)


def extract_motion_scalars(operation) -> dict:
    """Extract per-segment velocity scalars from a processed operation.

    Returns three numpy arrays aligned 1:1 with ``operation.process_data``:

    - ``initial_velocity`` — entry speed into the segment (units/s).
    - ``target_velocity`` — commanded cruise ceiling (units/s).
    - ``final_velocity`` — exit speed from the segment (units/s).

    ``None`` entries in ``motion_profile`` (zero-length moves) produce ``NaN``.
    ``ConstantVelocity`` segments, which have no separate target/final velocity,
    use their single ``v`` attribute for all three fields.

    Args:
        operation: A processed ``Operation`` whose ``motion_profile`` list has
            been populated by ``MotionProfile.from_operation()``.

    Returns:
        Dict with keys ``"initial_velocity"``, ``"target_velocity"``,
        ``"final_velocity"``, each a shape ``(N,)`` float64 array.

    Raises:
        ValueError: If ``operation.motion_profile`` is empty or not set.
    """
    if not operation.motion_profile:
        raise ValueError(
            "operation.motion_profile is empty. "
            "Call MotionProfile.from_operation() before extracting scalars."
        )

    n = len(operation.process_data)
    initial_velocity = np.full(n, np.nan)
    target_velocity = np.full(n, np.nan)
    final_velocity = np.full(n, np.nan)

    for i, segment in enumerate(operation.motion_profile):
        if segment is None:
            continue
        # ConstantVelocity has a single `v`; all others have separate fields.
        v = getattr(segment, "v", None)
        initial_velocity[i] = getattr(segment, "initial_velocity", v)
        target_velocity[i] = getattr(segment, "target_velocity", v)
        final_velocity[i] = getattr(segment, "final_velocity", v)

    return {
        "initial_velocity": initial_velocity,
        "target_velocity": target_velocity,
        "final_velocity": final_velocity,
    }
