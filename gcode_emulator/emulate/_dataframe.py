import logging
import re

import numpy as np
import pandas as pd

from ..syntax import resolve_flavor, ABS_POSITION
from ..constants import ZERO_TOLERANCE
from ..read import read_gcode_file
from . import arcs
from .tag_literals import *  # Special case where it is fine to do an import all because the file contains ONLY literals


def gcode_file_to_dataframe(
    filepath: str,
    flavor: str = "default",
    ffill: bool = True,
    dist: bool = True,
    tag: bool = True,
    time: bool = True,
    encoding: str | None = None,
):
    """Reads a G-code file into a pandas DataFrame using basic emulation

    Args:
        filepath (str): Path (absolute or relative) to a G-code program file
        flavor (dict, optional): Syntax definition for line. Defaults to flavors["default"].
        ffill (bool, optional): Forward fill missing column values. Defaults to True
        dist (bool, optional): Calculate distances between line locations. Defaults to True
        tag (bool, optional): Insert contextual tags for G-code lines (rows). Defaults to True
        time (bool, optional): Estimate elapsed time (s) for G-code lines (rows). Defaults to True

    Returns:
        pd.DataFrame: All lines in G-code program as clean DataFrame
    """
    flavor = resolve_flavor(flavor)
    lines_dict = list(read_gcode_file(filepath, flavor, encoding))
    df = pd.DataFrame(lines_dict)

    # Do this before possible ffill
    # Ingersoll Dwell (G4) uses F for time specification
    if (
        "time_ms" in flavor["word_map"]
        and flavor["word_map"]["time_ms"] == flavor["word_map"]["feed_rate"]
    ):
        # Dwell command code
        dwell_cmd = 4
        if "dwell" in flavor["special_codes"]:
            dwell_cmd = flavor["special_codes"]["dwell"]
        # Set time column to time_ms (aka feed_rate) column
        if time:
            df.loc[df["G"] == dwell_cmd, flavor["word_map"]["time_s"]] = df.loc[
                df["G"] == dwell_cmd, flavor["word_map"]["time_ms"]
            ]
        # Remove the Dwell time data so it is not confused for feedrate
        df.loc[df["G"] == dwell_cmd, flavor["word_map"]["feed_rate"]] = np.nan

    if ffill:
        # Regular ffill
        ffill_cols = ["G"]
        if "feed_rate" in flavor["word_map"]:
            ffill_cols.append(flavor["word_map"]["feed_rate"])
        if "spindle" in flavor["word_map"]:
            ffill_cols.append(flavor["word_map"]["spindle"])
        if "height" in flavor["word_map"]:
            ffill_cols.append(flavor["word_map"]["height"])

        clean_cols = [col for col in ffill_cols if col in df.columns.tolist()]
        df.loc[:, clean_cols] = df.loc[:, clean_cols].ffill(axis=0)

        # Only ffill location and extruder if config line is nan
        # check for config
        if flavor["word_map"]["config"] in df.columns:
            cols = []
            # extrusion rate
            if "extrusion_rate" in flavor["word_map"]:
                cols.append(flavor["word_map"]["extrusion_rate"])
            # location
            if "location" in flavor["word_map"]:
                if isinstance(
                    flavor["word_map"]["location"], (list, tuple, np.ndarray)
                ):
                    cols.extend(flavor["word_map"]["location"])
                else:
                    cols.append(flavor["word_map"]["location"])
            # nothing to ffill
            if cols != []:
                # account for turn extruder on/off commands
                ffill_codes = []
                if "extruder_on" in flavor["special_codes"]:
                    ffill_codes.append(flavor["special_codes"]["extruder_on"])
                if "extruder_off" in flavor["special_codes"]:
                    ffill_codes.append(flavor["special_codes"]["extruder_off"])
                    # Make sure the extruder off codes are applied
                    if "extrusion_rate" in flavor["word_map"]:
                        df.loc[
                            df[flavor["word_map"]["config"]]
                            == flavor["special_codes"]["extruder_off"],
                            flavor["word_map"]["extrusion_rate"],
                        ] = 0

                # rows where config is nan or is a extruder code
                config_col = flavor["word_map"]["config"]
                valid_rows = df[config_col].isna() | df[config_col].isin(ffill_codes)
                df.loc[valid_rows, cols] = df.loc[valid_rows, cols].ffill(axis=0)
        # config is not there
        else:
            if "location" in flavor["word_map"]:
                cols = []
                if "extrusion_rate" in flavor["word_map"]:
                    cols.append(flavor["word_map"]["extrusion_rate"])

                if isinstance(
                    flavor["word_map"]["location"], (list, tuple, np.ndarray)
                ):
                    cols.extend(flavor["word_map"]["location"])
                else:
                    cols.append(flavor["word_map"]["location"])
                df[cols] = df[cols].ffill(axis=0)

    df = calculate_location_dataframe(df, flavor)

    if dist and not time:
        df = calculate_distances_gcode_dataframe(df, flavor)
    elif time:
        df = calculate_distances_gcode_dataframe(df, flavor)
        df = calculate_time_gcode_dataframe(df, flavor)

    if tag:
        df = create_tags_gcode_dataframe(df, flavor)

    return df


def calculate_location_dataframe(df: pd.DataFrame, flavor: str = "default"):
    """Sets up the location in the dataframe (accounts for printers with Z and W commands, for instance)
    Assumes index of command matches the index of the corrected location (in the syntax list)

    Args:
        df (pd.DataFrame): cleaned G-code
        flavor (dict, optional): Syntax definition for G-code. Defaults to flavors["default"].

    Returns:
        pd.DataFrame: Modified DataFrame with calculated location columns inserted
    """
    flavor = resolve_flavor(flavor)

    for i, location_key in enumerate(ABS_POSITION):
        command_key = flavor["word_map"]["location"][i]
        df[location_key] = df.loc[:, command_key]

        # Prohibit M-commands from modifying spatial information
        if flavor["word_map"]["config"] in df.columns:
            df.loc[df[flavor["word_map"]["config"]].notna(), location_key] = np.nan

        if (
            "location_correction_pairs" in flavor
            and command_key in flavor["location_correction_pairs"].keys()
        ):
            pair = flavor["location_correction_pairs"][command_key]
            modifier_key = pair[0]
            if modifier_key in df.columns:
                if pair[1] == "-":
                    df[location_key] -= df[modifier_key]
                else:
                    df[location_key] += df[modifier_key]

    return df


def calculate_distances_gcode_dataframe(df: pd.DataFrame, flavor: str = "default"):
    """Calculates distance between location columns (default: ["X", "Y", "Z"]) in G-code DataFrame.

    A G2/G3 row with an I or J word gets its arc length; dx, dy, and dz stay the
    straight-line change in position.

    Args:
        df (pd.DataFrame): cleaned G-code
        flavor (dict, optional): Syntax definition for G-code. Defaults to flavors["default"].

    Raises:
        KeyError: When any location columns not in df

    Returns:
        pd.DataFrame: Modified DataFrame with calculated columns ["dx", "dy", "dz", "distance"] inserted
    """
    flavor = resolve_flavor(flavor)

    try:
        if flavor["word_map"]["config"] in df.columns:
            loc_df = df.loc[
                df[flavor["word_map"]["config"]].isna(),
                ABS_POSITION,
            ].copy()
        else:
            loc_df = df[ABS_POSITION].copy()
    except KeyError:
        raise KeyError(
            f"G-code DataFrame missing keys {ABS_POSITION}. Unable to calculate distances between locations"
        )
    # don't include the config commands in the distance calculation
    delta = loc_df[1::].to_numpy() - loc_df[0:-1].to_numpy()
    d2 = delta**2
    dist = np.sqrt(d2.sum(axis=1))

    delta = np.concatenate([[[0, 0, 0]], delta], axis=0)
    dist = np.concatenate([np.array([0]), dist])
    dist = _arc_distances(df, loc_df, dist, flavor)

    if flavor["word_map"]["config"] in df.columns:
        df.loc[df[flavor["word_map"]["config"]].isna(), ["dx", "dy", "dz"]] = delta
        df.loc[df[flavor["word_map"]["config"]].isna(), "distance"] = dist
    else:
        df[["dx", "dy", "dz"]] = delta
        df["distance"] = dist

    return df


def _arc_distances(df, loc_df, dist, flavor):
    """Replaces the chord with the arc length on G2/G3 rows that carry I or J.

    Args:
        df (pd.DataFrame): G-code DataFrame with a ``G`` column.
        loc_df (pd.DataFrame): The move rows' absolute positions, in order.
        dist (np.ndarray): Chord length of each row in ``loc_df``.
        flavor (dict): Syntax definition naming the arc center words.

    Returns:
        np.ndarray: ``dist`` with arc lengths in place of the arcs' chords.
    """
    center_keys = list(flavor["word_map"].get("arc_center") or [])[:2]
    if "G" not in df.columns or len(center_keys) < 2 or len(loc_df) < 2:
        return dist

    rows = loc_df.index
    codes = pd.to_numeric(df.loc[rows, "G"], errors="coerce").to_numpy(float)
    offsets = np.column_stack(
        [
            (
                pd.to_numeric(df.loc[rows, key], errors="coerce").to_numpy(float)
                if key in df.columns
                else np.full(len(rows), np.nan)
            )
            for key in center_keys
        ]
    )
    is_arc = np.isin(codes, (arcs.CLOCKWISE_CODE, arcs.COUNTERCLOCKWISE_CODE))
    is_arc[0] = False  # The first row has no start point.
    has_center = ~np.all(np.isnan(offsets), axis=1)

    # NOTE: G is forward-filled here, so a later row that moves without I or J
    # under G2/G3 is an arc this path cannot measure. It keeps its chord.
    unmeasured = is_arc & ~has_center & (np.nan_to_num(dist) > ZERO_TOLERANCE)
    if unmeasured.any():
        logging.warning(
            f"{int(unmeasured.sum())} G2/G3 rows have no I or J center offset, "
            f"as with an R radius or a G18/G19 plane, and are measured as "
            f"straight lines."
        )

    measured = np.nonzero(is_arc & has_center)[0]
    if len(measured) == 0:
        return dist
    positions = loc_df.to_numpy(dtype=float)
    lengths = arcs.arc_lengths(
        positions[measured - 1],
        positions[measured],
        np.nan_to_num(offsets[measured]),
        codes[measured] == arcs.CLOCKWISE_CODE,
    )
    known = np.isfinite(lengths)
    dist = np.asarray(dist, dtype=float).copy()
    dist[measured[known]] = lengths[known]
    return dist


def _check_loc_dist_time_gcode_dataframe(
    gcode: pd.DataFrame, flavor: str = "default", ffill=False, force=False
):
    """Checks if the G-code DataFrame has been simply emulated based on flavor to calculate locations, distances, and elapsed time

    Args:
        gcode (pd.DataFrame): G-code DataFrame
        flavor (dict, optional):Syntax definition for G-code. Defaults to flavors["default"].
        ffill (bool, optional): Forward fill missing column values. Defaults to False.
        force (bool, optional): Force calculation of location, distance and time

    Returns:
        pd.DataFrame:  G-code DataFrame
    """
    flavor = resolve_flavor(flavor)

    if ffill:
        ffill_cols = (
            flavor["word_map"]["location"]
            + [flavor["word_map"]["feed_rate"]]
            + [flavor["word_map"]["extrusion_rate"]]
        )
        clean_cols = [col for col in ffill_cols if col in gcode.columns.tolist()]
        gcode.loc[:, clean_cols] = gcode.loc[:, clean_cols].ffill(axis=0)

    for key in ABS_POSITION:
        if not key in gcode.columns.to_list() or force:
            gcode = calculate_location_dataframe(gcode, flavor)
            break

    if not "distance" in gcode.columns.to_list() or force:
        gcode = calculate_distances_gcode_dataframe(gcode, flavor)

    if not "time" in gcode.columns.to_list() or force:
        gcode = calculate_time_gcode_dataframe(gcode, flavor)

    return gcode


def calculate_time_gcode_dataframe(df: pd.DataFrame, flavor: str = "default"):
    """Estimates elapsed time for each row in a G-code DataFrame

    Args:
        df (pd.DataFrame): G-code DataFrame
        flavor (dict, optional):Syntax definition for G-code. Defaults to flavors["default"].

    Returns:
        pd.DataFrame: The original dataframe with a time column created
    """
    flavor = resolve_flavor(flavor)

    feed_rate = df[flavor["word_map"]["feed_rate"]]

    # Movement based elapsed time:
    df["time"] = np.multiply(
        np.divide(df["distance"], feed_rate), flavor["units"]["feed_rate"]
    )

    # Purge and dwell command elapsed time
    # Dwell specifies an elapsed time
    # Purge command can be tricker, but assume a time is specified
    # Use "special_codes" section of syntax to specify custom purge and dwell commands
    cmd = []
    if "purge" in flavor["special_codes"]:
        cmd.append(flavor["special_codes"]["purge"])
    if "dwell" in flavor["special_codes"]:
        cmd.append(flavor["special_codes"]["dwell"])
    else:
        cmd.append(4)  # G4 is default Dwell command unless otherwise specified

    # Filter by purge and dwell, then apply the new time estimate to the original dataframe
    purge_dwell_mask = df["G"].isin(cmd)
    word_map = flavor["word_map"]
    time_s_col = word_map.get("time_s") if "time_s" in word_map else None
    time_ms_col = word_map.get("time_ms")

    if time_s_col is not None and time_s_col in df.columns:
        df.loc[purge_dwell_mask, "time"] = df.loc[purge_dwell_mask, time_s_col]
    elif time_ms_col is not None and time_ms_col in df.columns:
        df.loc[purge_dwell_mask, "time"] = (
            df.loc[purge_dwell_mask, time_ms_col] / 1000.0
        )

    return df


def _insert_tags_gcode_dataframe(df: pd.DataFrame, index_range: tuple, tags: str):
    """Inserts set of tags to a G-code DataFrame for a specified range of indices

    Args:
        df (pd.DataFrame): cleaned G-code
        index_range (tuple): Range of indices in DataFrame "index" column to insert tags
        tags (str): Set of action identifiers for G-code line
    """
    if not type(tags) == str:
        if type(tags) == list:
            tags = "".join(tags)
        else:
            tags = str(tags)
    if tags[0] != "#":
        tags = "#" + tags

    if not "tags" in df.keys():
        df["tags"] = ""

    df.loc[index_range[0] : index_range[1], "tags"] += tags

    # how to prevent duplicate tags?


def _has_any_tag(df: pd.DataFrame, *tags: str) -> pd.Series:
    """Marks the rows whose tags include any of the given tag literals.

    Args:
        df (pd.DataFrame): G-code DataFrame with a "tags" column.
        *tags (str): Tag literals, each with its leading "#".

    Returns:
        pd.Series: Boolean mask, True where a row carries one of the tags.
    """
    # NOTE: literals are escaped and joined as given. A hand-written pattern
    # that adds its own "#" never matches, and the exclusion silently lapses.
    pattern = "|".join(re.escape(tag) for tag in tags)
    return df["tags"].str.contains(pattern)


def _infer_df_tags_setup(df: pd.DataFrame, tol=ZERO_TOLERANCE, flavor: str = "default"):
    flavor = resolve_flavor(flavor)

    df_word_keys = df.keys()
    assert "G" in df_word_keys

    if not "tags" in df.keys():
        df["tags"] = ""

    df.loc[df["G"] == 0, "tags"] += f"{RAPID_MOVE}"

    # G4 is default Dwell command unless otherwise specified
    dwell_cmd = 4
    if "dwell" in flavor["special_codes"]:
        dwell_cmd = flavor["special_codes"]["dwell"]

    df.loc[df["G"] == dwell_cmd, "tags"] += f"{DWELL}"

    return df_word_keys


def _infer_df_tags_comment_config(
    df: pd.DataFrame,
    df_word_keys,
    tol=ZERO_TOLERANCE,
    flavor: str = "default",
):
    flavor = resolve_flavor(flavor)

    # Columns that carry no G-code word, so an "all words are nan" test must
    # ignore them. source_line is stamped on every row by the reader, so leaving
    # it in would make the all-nan comment test below never fire.
    excl_cols = ["tags"]
    for key in ["dx", "dy", "dz", "distance", "source_line"]:
        if key in df.columns:
            excl_cols.append(key)
    # Comment lines
    if "raw" in df.columns:
        excl_cols.append("raw")
        # Remove the group indicators to get rid of that annoying warning
        comment_re_src = flavor["comment_re"]
        comment_re_str = (
            comment_re_src.pattern
            if hasattr(comment_re_src, "pattern")
            else comment_re_src
        )
        clean_comment_re = comment_re_str.replace("(.*)", ".*")
        df.loc[
            df["raw"].str.contains(rf"^{clean_comment_re}"),
            "tags",
        ] += f"{COMMENT}"
    # Comment if all words are nan
    # https://stackoverflow.com/a/75010114
    if "comment" in df.columns:
        excl_cols.append("comment")
        df.loc[
            ~(df.tags.str.contains(f"{COMMENT}"))
            & df[df.columns.symmetric_difference(excl_cols)].isna().all(axis=1),
            "tags",
        ] += f"{COMMENT}"

    # Config
    if "config" in flavor["word_map"] and flavor["word_map"]["config"] in df_word_keys:
        df.loc[df[flavor["word_map"]["config"]].notna(), "tags"] += f"{CONFIG}"


def _infer_df_tags_additive(
    df: pd.DataFrame, tol=ZERO_TOLERANCE, flavor: str = "default"
):
    """Infers G-code line action from values in the Dataframe

    Args:
        df (pd.DataFrame): G-code DataFrame
        tol (float, optional): Tolerance for movement. Defaults to ZERO_TOLERANCE.
    """

    flavor = resolve_flavor(flavor)

    df_word_keys = _infer_df_tags_setup(df, tol, flavor)
    _infer_df_tags_comment_config(df, df_word_keys, tol, flavor)

    # NOTE: runs before the extrusion tags. The extrusion word is forward
    # filled, so a stationary non-move row (mode change, position preset,
    # dwell) would otherwise read as priming the nozzle.
    if "distance" in df_word_keys:
        df.loc[
            ~(_has_any_tag(df, CONFIG, COMMENT))
            & ((df["distance"].isna()) | (df["distance"] == 0))
            & ((df["G"] != 1) & (df["G"] != 0)),
            "tags",
        ] += f"{CONFIG}"

    # NOTE: a rapid never extrudes. The extrusion word is forward filled, so its
    # presence on a G0 row is the previous move's value, and tagging on it
    # marked every travel after an extrusion as depositing.
    is_rapid = df["G"] == 0

    # Check for extrusion rate
    if (
        "extrusion_rate" in flavor["word_map"]
        and flavor["word_map"]["extrusion_rate"] in df_word_keys
    ):
        df.loc[
            ~(df.tags.str.contains(f"{CONFIG}|{COMMENT}"))
            & (df[flavor["word_map"]["extrusion_rate"]] < 0),
            "tags",
        ] += f"{RETRACTION}"
        # Prime nozzle
        if "distance" in df_word_keys:
            df.loc[
                ~(_has_any_tag(df, CONFIG, RETRACTION, COMMENT))
                & ((df["distance"].isna()) | (df["distance"] == 0))
                & (df[flavor["word_map"]["extrusion_rate"]].notna())
                & ~is_rapid,
                "tags",
            ] += f"{PRIME_NOZZLE}"
        # Move Extrude
        df.loc[
            ~(_has_any_tag(df, CONFIG, RETRACTION, PRIME_NOZZLE, COMMENT))
            & (df[flavor["word_map"]["extrusion_rate"]].notna())
            & ~is_rapid,
            "tags",
        ] += f"{MOVE_EXTRUDE}"

    # Line Movement tags
    # NOTE: a motion tag describes the path and sits beside the action tag of
    # a moving row. Only rows that do not move are excluded.

    # Z move
    if all([key in df_word_keys for key in ["dx", "dy", "dz"]]):
        df.loc[
            ~(_has_any_tag(df, CONFIG, PRIME_NOZZLE, COMMENT))
            & (abs(df["dx"]) < tol)
            & (abs(df["dy"]) < tol)
            & (abs(df["dz"]) > tol),
            "tags",
        ] += f"{Z_MOVE}"

    # Linear move
    df.loc[
        ~(_has_any_tag(df, CONFIG, PRIME_NOZZLE, COMMENT, DWELL)),
        "tags",
    ] += f"{LINEAR_MOVE}"


def _infer_df_tags_subtractive(
    df: pd.DataFrame, tol=ZERO_TOLERANCE, flavor: str = "default"
):
    """Infers G-code line action from values in the Dataframe

    Args:
        df (pd.DataFrame): G-code DataFrame
        tol (float, optional): Tolerance for movement. Defaults to ZERO_TOLERANCE.
    """
    flavor = resolve_flavor(flavor)

    df_word_keys = _infer_df_tags_setup(df, tol, flavor)

    if "tool" in flavor["word_map"] and flavor["word_map"]["tool"] in df_word_keys:
        df.loc[df[flavor["word_map"]["tool"]].notna(), "tags"] += f"{TOOL_CHANGE}"

    _infer_df_tags_comment_config(df, df_word_keys, tol, flavor)

    if ("spindle" in flavor["word_map"]) and (
        flavor["word_map"]["spindle"] in df_word_keys
    ):
        if "distance" in df_word_keys:
            # Distance, not nan or 0
            df.loc[
                ~(_has_any_tag(df, CONFIG, TOOL_CHANGE, COMMENT))
                & (
                    (df[flavor["word_map"]["spindle"]].notna())
                    & ((df[flavor["word_map"]["spindle"]] != 0))
                )
                & ((df["distance"].notna()) & (df["distance"] != 0)),
                "tags",
            ] += f"{MOVE_MILL}"
            # Distance, nan or 0
            df.loc[
                ~(_has_any_tag(df, CONFIG, TOOL_CHANGE, MOVE_MILL, COMMENT))
                & (
                    (df[flavor["word_map"]["spindle"]].notna())
                    & (df[flavor["word_map"]["spindle"]] != 0)
                )
                & ((df["distance"].isna()) | (df["distance"] == 0)),
                "tags",
            ] += f"{CONFIG}"
        else:
            # No distance
            df.loc[
                ~(_has_any_tag(df, CONFIG, TOOL_CHANGE, COMMENT))
                & (
                    (df[flavor["word_map"]["spindle"]].notna())
                    | (df[flavor["word_map"]["spindle"]] != 0)
                ),
                "tags",
            ] += f"{CONFIG}"

    # Line Movement Tags

    if "distance" in df_word_keys:
        df.loc[
            ~(_has_any_tag(df, CONFIG, TOOL_CHANGE, MOVE_MILL, COMMENT))
            & ((df["distance"].isna()) | (df["distance"] == 0))
            & ((df["G"] != 1) & (df["G"] != 0)),
            "tags",
        ] += f"{CONFIG}"

    # Z move
    if all([key in df_word_keys for key in ["dx", "dy", "dz"]]):
        df.loc[
            ~(_has_any_tag(df, CONFIG, TOOL_CHANGE, COMMENT))
            & (abs(df["dx"]) < tol)
            & (abs(df["dy"]) < tol)
            & (abs(df["dz"]) > tol),
            "tags",
        ] += f"{Z_MOVE}"

    # Linear move
    df.loc[
        # NOTE: motion tags sit beside MOVE_MILL, as on the additive path.
        ~(_has_any_tag(df, CONFIG, TOOL_CHANGE, COMMENT)),
        "tags",
    ] += f"{LINEAR_MOVE}"


def create_tags_gcode_dataframe(df: pd.DataFrame, flavor: str = "default"):
    """From a cleaned G-code DataFrame, insert tags of inferred G-code line actions

    Args:
        df (pd.DataFrame): cleaned G-code

    Returns:
        pd.DataFrame: cleaned G-code with "tags" column of inferred G-code line actions
    """

    flavor = resolve_flavor(flavor)

    df["tags"] = ""

    # Key differentiator between additive and subtractive operations are the presence of
    # Extruder and Spindle keywords
    if "extrusion_rate" in flavor["word_map"] and not "spindle" in flavor["word_map"]:
        _infer_df_tags_additive(df, flavor=flavor)
    elif "spindle" in flavor["word_map"] and not "extrusion_rate" in flavor["word_map"]:
        _infer_df_tags_subtractive(df, flavor=flavor)

    print_commands = df.loc[df.tags.str.contains(f"{MOVE_EXTRUDE}")]

    i_start = print_commands.index.min()
    i_end = print_commands.index.max()

    _insert_tags_gcode_dataframe(df, (i_start, i_start), START)
    _insert_tags_gcode_dataframe(df, (i_end, i_end), END)
    _insert_tags_gcode_dataframe(df, (i_end + 1, df.shape[0]), POST_PRINT)

    return df


def insert_layer_indices_gcode_dataframe(
    df: pd.DataFrame,
    layer_normal: np.ndarray = None,
    location_col: str = None,
    coord_resolution: float = 1e-3,
) -> pd.DataFrame:
    """Assign a ``layer_index`` column to a G-code DataFrame by projecting locations onto a layer normal vector.

    Args:
        df (pd.DataFrame): G-code DataFrame. Must contain ABS_POSITION columns (``x``, ``y``, ``z``) unless
            ``location_col`` is provided.
        layer_normal (np.ndarray, optional): Unit vector normal to the layer planes. Defaults to ``[0, 0, 1]`` (Z-axis).
        location_col (str, optional): Name of a DataFrame column whose cells are coordinate arrays (e.g.
            ``"first_location"``). When provided, locations are read from that column instead of ABS_POSITION.
        coord_resolution (float, optional): Smallest representable step in the source coordinates (e.g. ``1e-3``
            for 3-decimal G-code). Used to derive a clustering tolerance so that endpoints in the same physical
            layer are not split apart when projected onto a non-axis-aligned normal.

    Returns:
        pd.DataFrame: Input DataFrame with ``layer_height`` and ``layer_index`` columns inserted. ``layer_index``
        is assigned in ascending order of projected height (0 = lowest).
    """
    if layer_normal is None:
        layer_normal = np.array([0.0, 0.0, 1.0])
    layer_normal = np.asarray(layer_normal, dtype=float)
    layer_normal = layer_normal / np.linalg.norm(layer_normal)

    if location_col is not None:
        locations_array = np.vstack(df[location_col].to_numpy())
    else:
        locations_array = df[ABS_POSITION].ffill().to_numpy()
    heights = locations_array @ layer_normal

    df["layer_height"] = heights

    # Worst-case projected height change from a single coord_resolution step in each axis.
    # For an axis-aligned normal this is just coord_resolution; for (1,0,1)/sqrt(2) it is
    # coord_resolution * sqrt(2). The 10x factor leaves margin for accumulated float drift
    # while still being far below any realistic layer thickness.
    tol = 10.0 * coord_resolution * float(np.sum(np.abs(layer_normal)))

    sorted_idx = np.argsort(heights, kind="stable")
    sorted_h = heights[sorted_idx]
    new_layer = np.empty(sorted_h.shape, dtype=bool)
    new_layer[0] = True
    new_layer[1:] = np.diff(sorted_h) > tol
    sorted_layer_idx = np.cumsum(new_layer) - 1
    layer_idx = np.empty_like(sorted_layer_idx)
    layer_idx[sorted_idx] = sorted_layer_idx
    df["layer_index"] = layer_idx
    return df


def insert_deposition_layer_indices_gcode_dataframe(
    df: pd.DataFrame,
    layer_index_col: str = "layer_index",
    deposition_col: str = "is_depositing",
    geometric_col: str = "geometric_layer_index",
) -> pd.DataFrame:
    """Re-index ``layer_index`` over the layers that actually contain deposition.

    ``insert_layer_indices_gcode_dataframe`` indexes every height plane it finds,
    travel-only planes included. A file that z-hops therefore produces gaps: the
    printed layers land on indices like 0, 3, 6, 10 while the planes in between
    hold nothing but travel. Consumers that treat ``layer_index`` as a dense
    ``0..n-1`` sequence (``AdditivePart.generate_layers``) then walk indices that
    hold no material and never reach the ones that do.

    This function renumbers ``layer_index_col`` so that the planes carrying
    deposition become ``0..n-1`` in ascending height order. The original plane
    ordinals are preserved in ``geometric_col``, appended as the last column, so
    the raw geometric layering stays available for debugging and for
    ``diagnostics.check_layer_grouping``.

    Rows that deposit nothing are folded into the nearest deposition layer at or
    below their height, so a z-hop is attributed to the layer just printed.
    That keeps the column a dense integer and keeps per-layer sums (elapsed time
    especially) adding up to the whole print.

    Height alone cannot tell a row before printing from one after: a park or
    purge that reads taller than every layer the part reaches ranks above all
    depositing planes whichever end of the file it is on. Row position breaks
    the tie: a row before the first depositing row clips to layer 0 regardless
    of height, and a row after the last one folds to the last layer regardless
    of height. Rows between the first and last depositing row keep the
    height-based fold.

    Args:
        df (pd.DataFrame): DataFrame carrying ``layer_index_col`` and
            ``deposition_col``, i.e. one already passed through
            ``insert_layer_indices_gcode_dataframe``.
        layer_index_col (str, optional): Column holding the raw plane ordinals.
            Overwritten in place with the deposition-layer ordinals.
        deposition_col (str, optional): Boolean column marking rows that deposit.
        geometric_col (str, optional): Name for the appended column that
            preserves the raw plane ordinals.

    Returns:
        pd.DataFrame: The input DataFrame with ``layer_index_col`` renumbered and
        ``geometric_col`` appended.

    Raises:
        KeyError: If ``layer_index_col`` or ``deposition_col`` is missing.
    """

    for col in (layer_index_col, deposition_col):
        if col not in df.columns:
            raise KeyError(
                f"insert_deposition_layer_indices_gcode_dataframe: column {col!r} not "
                f"found in dataframe columns: {df.columns.to_list()}"
            )

    geometric_index = df[layer_index_col].to_numpy()
    df[geometric_col] = geometric_index

    is_depositing = df[deposition_col].to_numpy(dtype=bool)
    depositing_planes = np.unique(geometric_index[is_depositing])

    if depositing_planes.size == 0:
        # Nothing was deposited, so there are no deposition layers to number.
        # Collapsing to a single index keeps the column a dense integer;
        # AdditivePart.n_layers still reports 0 because it counts depositing rows.
        logging.warning(
            "insert_deposition_layer_indices_gcode_dataframe: no depositing rows found. "
            f"{layer_index_col!r} collapsed to 0 for every row; the raw plane ordinals "
            f"are preserved in {geometric_col!r}."
        )
        df[layer_index_col] = np.zeros_like(geometric_index)
        return df

    # For each row, the position of the last depositing plane at or below it.
    deposition_index = (
        np.searchsorted(depositing_planes, geometric_index, side="right") - 1
    )
    deposition_index = np.clip(deposition_index, 0, depositing_planes.size - 1)

    # Height rank can put a pre-print park above every depositing plane, which
    # would otherwise fold it into the last layer. Row position corrects the
    # two boundary cases without touching the height-based fold in between.
    row_position = np.arange(geometric_index.size)
    depositing_positions = row_position[is_depositing]
    deposition_index = np.where(
        row_position < depositing_positions.min(), 0, deposition_index
    )
    deposition_index = np.where(
        row_position > depositing_positions.max(),
        depositing_planes.size - 1,
        deposition_index,
    )

    df[layer_index_col] = deposition_index
    return df


def insert_positive_start_cumsum(df: pd.DataFrame, col: str, insert_col: str):

    if not col in df.columns:
        raise KeyError(f"col ({col}) not found in dataframe columns: {df.columns}")
    if not isinstance(insert_col, str):
        raise TypeError(f"insert_col must be type str. Received {type(insert_col)}")

    is_pos_start = (df[col] > 0) & (df[col].shift(1).fillna(0) == 0)
    df[insert_col] = is_pos_start.cumsum()
    return df
