import codecs
import io
import logging
import re
from enum import Enum

from . import syntax
from . import preprocess


# Decoding fallbacks tried, in order, when no explicit encoding is given.
# NOTE: slicer banners are the only non-ASCII content; one bad byte used to
# abort the whole read.
class Encoding(str, Enum):
    """Encodings a G-code file is likely to arrive in.

    Members are ``str``, so ``Encoding.CP1252`` and ``"cp1252"`` are
    interchangeable wherever an encoding is accepted. This is a convenience for
    naming the common cases, not a restriction: any codec Python knows is valid.

    Attributes:
        UTF_8: The default, and what a modern slicer writes.
        CP1252: Windows Western European. Older ORNL Slicer 2 banners use it.
        LATIN_1: ISO-8859-1. Decodes any byte, so it never raises.
        ASCII: Strict 7-bit; useful to assert a file carries no extended bytes.
        UTF_16: Occasionally produced by Windows text tooling.
        CP437: Original IBM PC set, seen from older DOS-era controllers.
    """

    UTF_8 = "utf-8"
    CP1252 = "cp1252"
    LATIN_1 = "latin-1"
    ASCII = "ascii"
    UTF_16 = "utf-16"
    CP437 = "cp437"


def _validate_encoding(encoding):
    """Checks an encoding argument before any file is read.

    NOTE: the readers are generators, so an unchecked codec name surfaced as a
    LookupError on first iteration, far from the call that caused it.

    Args:
        encoding (str | Encoding | None): Codec name, or None for the fallback
            chain.

    Returns:
        str | None: The encoding, unchanged.

    Raises:
        TypeError: If *encoding* is neither a string nor None.
        ValueError: If Python has no codec of that name.
    """
    if encoding is None:
        return None
    if not isinstance(encoding, str):
        raise TypeError(
            f"encoding must be a str, an Encoding, or None. Received "
            f"{encoding!r} of type {type(encoding).__name__}"
        )
    try:
        codecs.lookup(encoding)
    except LookupError as exc:
        raise ValueError(
            f"Unknown encoding {encoding!r} of type {type(encoding).__name__}. "
            f"Expected a codec name Python recognizes; the common ones are "
            f"{[member.value for member in Encoding]}"
        ) from exc
    return encoding


_ENCODING_FALLBACKS = (Encoding.UTF_8.value, Encoding.CP1252.value)

# Local regex compile cache for hot paths
_local_pattern_cache = {}
# Per-flavor type-converter cache: id(flavor) -> (type_map, default_type)
_converter_cache: dict = {}
# Per-word_map cache: id(word_map) -> (scalar_pairs, vector_pairs)
_word_map_parts_cache: dict = {}
# Per-flavor read spec: id(flavor) -> (comment_re, word_re, comment_sentinel)
_read_spec_cache: dict = {}


def int_or_float(val):
    """Converts to ``int``, keeping the fraction when a value carries one.

    A flavor declares its G and M codes as ``int``, but dialects use fractional
    codes -- a Prusa printer-model check, ``G38.2`` probing -- and a plain
    ``int()`` either raises on the string or silently truncates the number.

    Args:
        val (str | float | int): Value to convert.

    Returns:
        int | float: ``int`` when the value is whole, otherwise ``float``.
    """
    number = float(val)
    return int(number) if number.is_integer() else number


def _get_converters(flavor: dict):
    flavor_id = id(flavor)
    if flavor_id not in _converter_cache:
        type_map = flavor.get("data_type_map", {})
        default_type = type_map.get("default", str)
        # Build a case-extended map so the hot loop can skip .lower() on every word key.
        extended_type_map = {}
        for key, type_converter in type_map.items():
            if key != "default":
                # NOTE: a declared int is read leniently. G/M codes are integers
                # until a dialect uses a fractional one, which used to raise.
                if type_converter is int:
                    type_converter = int_or_float
                extended_type_map[key] = type_converter
                extended_type_map[key.upper()] = type_converter
        _converter_cache[flavor_id] = (extended_type_map, default_type)
    return _converter_cache[flavor_id]


def _get_read_spec(flavor: dict):
    flavor_id = id(flavor)
    if flavor_id in _read_spec_cache:
        return _read_spec_cache[flavor_id]
    comment_re = _c(flavor.get("comment_re"))
    word_re = _c(flavor["word_re"])
    # Infer comment sentinel: first literal character of the comment pattern
    comment_sentinel = None
    if comment_re is not None:
        pattern_str = comment_re.pattern
        if pattern_str and pattern_str[0] not in r"([\^$":
            comment_sentinel = pattern_str[0]
    _read_spec_cache[flavor_id] = (comment_re, word_re, comment_sentinel)
    return _read_spec_cache[flavor_id]


def _c(pattern):
    if pattern is None:
        return None
    if isinstance(pattern, re.Pattern):
        return pattern
    if pattern not in _local_pattern_cache:
        _local_pattern_cache[pattern] = re.compile(pattern)
    return _local_pattern_cache[pattern]


def read_gcode_line(line: str, named_parameters: dict = {}, flavor: str = "default"):
    """Reads a G-code line into a clean dictionary of words and comments

    Args:
        line (str): Un-processed line (block) from a G-code program
        flavor (str, optional): Syntax definition for line. Defaults to "default".

    Returns:
        dict: Words and comments
    """
    if isinstance(
        flavor, str
    ):  # allows us to just continue if flavor is already a dict
        flavor = syntax.resolve_flavor(flavor)

    _raw_line = "%s" % line

    line = preprocess.line_insert_parameters(line, named_parameters, flavor)
    line = preprocess.line_insert_function_expressions(line, flavor)
    line = preprocess.line_insert_generic_expressions(line, flavor)

    comment_re, word_re, comment_sentinel = _get_read_spec(flavor)

    # Fast path: skip comment regex scan when sentinel char is absent
    if comment_sentinel is not None and comment_sentinel not in line:
        comments = []
        no_comment_line = line
    elif comment_re is not None:
        comments = comment_re.findall(line)
        no_comment_line = comment_re.sub("", line)
    else:
        comments = []
        no_comment_line = line

    all_words = word_re.findall(no_comment_line) if word_re is not None else []

    type_map, default_type = _get_converters(flavor)

    # Fast path: build dict with type conversion in a single comprehension when there
    # are no duplicate keys (the common case). Detects duplicates via length comparison.
    processed_line = {
        key: type_map.get(key, default_type)(val) for key, val in all_words
    }
    if len(processed_line) < len(all_words):
        # Duplicates exist — re-build with list-aggregation and convert
        processed_line = {}
        for key, val in all_words:
            if key in processed_line:
                existing = processed_line[key]
                if isinstance(existing, list):
                    existing.append(val)
                else:
                    processed_line[key] = [existing, val]
            else:
                processed_line[key] = val
        for key, val in processed_line.items():
            target_type = type_map.get(key, default_type)
            if isinstance(val, list):
                processed_line[key] = [target_type(v) for v in val]
            else:
                processed_line[key] = target_type(val)

    # Hendrick has multiple comment formats, so a tuple of a comment and empty string is returned
    for i in range(len(comments)):
        if type(comments[i]) != str:
            comments[i] = "".join(comments[i])
    processed_line["comment"] = "".join(comments)
    processed_line["raw"] = _raw_line

    return processed_line


def _clean_word_value(key, val, flavor: str = "default"):
    """Function to convert the raw string value for a word to the syntax specified data type"""

    if isinstance(
        flavor, str
    ):  # allows us to just continue if flavor is already a dict
        flavor = syntax.resolve_flavor(flavor)

    # Safely obtain the targeted type for conversion
    # Fall back on str as the default
    clean_key = key.lower()
    type_map = flavor.get("data_type_map", {})
    default_type = type_map.get("default", str)
    target_type = type_map.get(clean_key, default_type)
    if target_type is int:
        target_type = int_or_float  # a fractional code must not be truncated

    try:
        if isinstance(val, (list, tuple)):
            return [target_type(item) for item in val]
        else:
            return target_type(val)
    except:
        raise TypeError(
            f'Failed to convert Word ("{key}", "{val}") to required type {target_type.__name__}'
        )


def _to_lines(text: str) -> list[str]:
    """Splits decoded text into lines the way text-mode ``open()`` would.

    NOTE: universal-newline translation, not ``str.splitlines`` -- a trailing CR
    breaks the ``$``-anchored comment regexes.
    """
    return io.StringIO(text, newline=None).readlines()


def read_gcode_text(filepath: str, encoding: str | None = None) -> list[str]:
    """Reads a G-code file into a list of lines, decoding it without failing.

    Args:
        filepath (str): Path (absolute or relative) to a G-code program file.
        encoding (str | None, optional): Force a specific encoding. When None
            (the default) the file is decoded by trying UTF-8, then cp1252, and
            finally UTF-8 with undecodable bytes replaced. Each fallback logs a
            warning naming the file and the encoding used.

    Returns:
        list[str]: The lines of the file, newline characters retained.
    """
    encoding = _validate_encoding(encoding)

    with open(filepath, "rb") as f:
        raw = f.read()

    if encoding is not None:
        return _to_lines(raw.decode(encoding))

    for candidate in _ENCODING_FALLBACKS:
        try:
            text = raw.decode(candidate)
        except UnicodeDecodeError:
            continue
        if candidate != _ENCODING_FALLBACKS[0]:
            logging.warning(
                "read_gcode_text: %s is not valid %s; decoded it as %s instead. "
                "Pass encoding=... to choose explicitly.",
                filepath,
                _ENCODING_FALLBACKS[0],
                candidate,
            )
        return _to_lines(text)

    logging.warning(
        "read_gcode_text: %s could not be decoded as any of %s; decoding as %s "
        "with undecodable bytes replaced. Pass encoding=... to choose explicitly.",
        filepath,
        ", ".join(_ENCODING_FALLBACKS),
        _ENCODING_FALLBACKS[0],
    )
    return _to_lines(raw.decode(_ENCODING_FALLBACKS[0], errors="replace"))


def read_gcode_file(
    filepath: str, flavor: str = "default", encoding: str | None = None
):
    """Reads a G-code file into a set of clean dictionaries of words

    Every yielded dict carries a 1-based ``source_line`` naming the line of
    ``filepath`` it came from. Only the reader can supply this: it expands modal
    groups into several dicts (which all share their source line) and drops
    parameter declarations entirely, so a consumer counting yields cannot
    recover the line number afterwards.

    Args:
        filepath (str): Path (absolute or relative) to a G-code program file
        flavor (str, optional): Syntax definition for line. Defaults to "default".
        encoding (str | None, optional): Force a specific file encoding. When
            None (the default) the file is decoded by trying UTF-8, then cp1252,
            then UTF-8 with undecodable bytes replaced. See ``read_gcode_text``.
    Returns:
        Generator[dict]: All lines as clean dictionary of words, each stamped
            with a 1-based ``source_line``.
    """
    # Validate before returning the generator: a bad codec must fail here, not
    # on the caller's first next().
    encoding = _validate_encoding(encoding)
    return _read_gcode_words(filepath, flavor, encoding)


def _read_gcode_words(filepath: str, flavor, encoding: str | None):
    """Yields the word dicts of *filepath*. See :func:`read_gcode_file`."""
    flavor = syntax.resolve_flavor(flavor)

    gcode = read_gcode_text(filepath, encoding)

    named_parameters = {}
    # Cache patterns outside the hot loop
    comment_re_compiled = _c(flavor["comment_re"])
    cmd_re_compiled = preprocess._get_compiled(flavor.get("command_re"))
    for source_line, line in enumerate(gcode, start=1):
        # Don't look for parameters and modal groups in comments
        first_comment = (
            comment_re_compiled.search(line)
            if comment_re_compiled is not None
            else None
        )

        if first_comment is not None and first_comment.start() == 0:
            words = read_gcode_line(line, named_parameters, flavor)
            words["source_line"] = source_line
            yield words
        else:
            # Split off modal groups into individual lines
            modal_group = (
                cmd_re_compiled.findall(line) if cmd_re_compiled is not None else []
            )
            line_is_modal_group = len(modal_group) > 1

            if line_is_modal_group:
                for command in modal_group:
                    # Just using dict(command) doesn't work for CEAD (no clue why)
                    clean_value = _clean_word_value(command[0], command[1], flavor)
                    comments = (
                        comment_re_compiled.findall(line)
                        if comment_re_compiled is not None
                        else []
                    )
                    # Every command split out of a modal group came from the same
                    # physical line, so they all report it.
                    yield {
                        command[0]: clean_value,
                        "comment": "".join(comments),
                        "raw": line,
                        "source_line": source_line,
                    }
                continue

            # Capture parameter declarations
            # NOTE: This might be too rigid for G-code styles that only declare parameters on unique lines
            line_declares_parameters, named_parameters = (
                preprocess.line_declares_parameters(line, named_parameters, flavor)
            )
            if line_declares_parameters:
                # Yields nothing, so this line never reaches a Command. This is
                # exactly why source_line cannot be reconstructed downstream.
                continue

            # Process the line
            words = read_gcode_line(line, named_parameters, flavor)
            words["source_line"] = source_line
            yield words


def _get_word_map_parts(word_map: dict):
    """Returns (scalars, vectors, scalar_word_keys_set, scalar_reverse_map).

    - scalars: list of (abstract_key, word_key) for non-vector entries (legacy API)
    - vectors: list of (abstract_key, [word_key, ...])
    - scalar_word_keys_set: frozenset of word_keys for fast membership intersection
    - scalar_reverse_map: dict mapping word_key -> tuple of abstract_keys (a single
      word_key may map to multiple abstract concepts, e.g. MasterPrint maps F to both
      feed_rate and time_s).
    """
    word_map_id = id(word_map)
    if word_map_id not in _word_map_parts_cache:
        scalars = []
        vectors = []
        scalar_reverse: dict = {}
        for key, word_key in word_map.items():
            if word_key is None:
                continue
            if isinstance(word_key, list):
                vectors.append((key, word_key))
            else:
                scalars.append((key, word_key))
                scalar_reverse.setdefault(word_key, []).append(key)
        # Freeze the per-key abstract lists into tuples for cheap iteration.
        scalar_reverse = {k: tuple(v) for k, v in scalar_reverse.items()}
        scalar_set = frozenset(scalar_reverse)
        _word_map_parts_cache[word_map_id] = (
            scalars,
            vectors,
            scalar_set,
            scalar_reverse,
        )
    return _word_map_parts_cache[word_map_id]


def apply_word_abstractions(word_map: dict, words: dict) -> dict:
    """Translates a dictionary of G-code words into abstract command concepts.

    Uses a word map to reverse-map concrete G-code words (e.g., 'X', 'F') into
    their abstract representations (e.g., 'location', 'feed_rate').  Modifies
    `words` in-place by adding the abstract keys, then returns it.

    Args:
        word_map (dict): A dictionary mapping abstract concepts to their
            G-code word representations. See `syntax.flavors` for examples.
        words (dict): Parsed G-code words from a single line.

    Returns:
        dict: The same `words` dict, with abstract keys added.
    """
    _, vectors, scalar_set, scalar_reverse = _get_word_map_parts(word_map)
    # Fast path: only scan keys that are actually present in `words` and map to a scalar.
    present = scalar_set & words.keys()
    for word_key in present:
        val = words[word_key]
        for abstract_key in scalar_reverse[word_key]:
            words[abstract_key] = val
    for key, word_keys in vectors:
        # Build the value list only when at least one component key is present.
        for k in word_keys:
            if k in words:
                words[key] = [words.get(k2) for k2 in word_keys]
                break
    return words
