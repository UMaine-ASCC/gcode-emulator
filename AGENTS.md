# AGENTS.md

Contract for AI coding agents on `gcode-emulator`. Applies to every tool.
Machine-specific setup lives in `AGENTS.local.md` (gitignored) — read if present.

## Hard rules

- Branch from `main`; never commit to it.
- **Never push unless a human approves that push.** Default: no.
- **Never open a merge request.** A human decides what is MR-ready.
- Committing locally is expected.
- Never `git add -A`, `git add .`, or `git commit -a`. Stage explicit paths — the
  tree carries untracked scratch (`debug/`, `examples/*.vtk`, `paper/`).
- Never weaken, skip, or delete a test to make a suite pass. If an expectation is
  wrong, say so.
- Never hand-edit `poetry.lock`.
- Report failures with output. State what you did not verify.

## Workflow

Both paths: branch, verify, commit, stop.

### Verify

```
pytest tests/ -q
black gcode_emulator tests scripts
pylint gcode_emulator --fail-under=8.1
```

### Bug fix — reproduce first

Reproduce before changing anything; paste real output. Reports understate: one
"confusing layer indices" issue also turned out to hide 13 of 25 layers. The
reproduction becomes the regression test. Stay scoped to the bug — report
adjacent problems, don't fix them.

### New feature — plan with a human first

A one-line request is not a specification.

1. Read the surrounding code; say what already exists to reuse.
2. **Ask before building.** API shape, what becomes public, defaults, behavior
   changes for existing callers, domain semantics — none of these follow from the
   code. ("Never aggregate, because bead width is becoming variable" was a call
   no reading of the source would produce.)
3. Propose one approach with trade-offs and a recommendation. Get agreement.
4. Build. Tests define the contract: intended use, boundaries, error paths.
5. Add one `CHANGELOG.md` bullet; update the user guide if the public surface changed.

Prototyping and throwing work away is fine. Deciding semantics alone is not.

### Public GitHub mirror

GitLab is the source of truth. Each `v*` tag exports the tree to
`UMaine-ASCC/gcode-emulator` as one commit; anything marked `export-ignore` in
`.gitattributes` stays internal. To port a GitHub pull request, apply it on a
branch here; the commit body names the pull request URL (provenance) and has a
`Co-authored-by:` trailer for the contributor, which the export carries into the
release commit. Then close the pull request with a link.

## Layout

| Concern | Module |
|---|---|
| Variable/macro resolution | `gcode_emulator/preprocess.py` |
| Lines to word dicts | `gcode_emulator/read.py` |
| Word dicts to `Command`s | `gcode_emulator/emulate/parsers.py` |
| Machine state emulation | `gcode_emulator/emulate/machine.py`, `machines/` |
| Toolpath geometry, physics | `gcode_emulator/emulate/additive_part.py` |
| Velocity planning | `gcode_emulator/emulate/motion.py` |
| Machine configuration | `gcode_emulator/emulate/settings.py` |
| Reading config/slicer files | `gcode_emulator/emulate/config_files.py` |
| Dialect definitions | `gcode_emulator/syntax.py` |
| User-facing sanity checks | `gcode_emulator/emulate/diagnostics.py` |

Public API: `__init__.py` (`__all__`) and `interface.py`; leading underscore is
private. Tests mirror modules ~1:1; fixtures in `tests/fixtures.py` are
**imported explicitly** (no `conftest.py`); real G-code in `tests/gcode/`.
`scripts/` must not modify library code. `debug/` is scratch.

## Conventions

Already practised in the source — read the named exemplar, not this summary.

- **`# NOTE:`** = rationale the code can't show (~25 in source). **`# TODO:`** = known gap.
- **A fixed bug leaves a comment at the fix site** naming the failure mode.
  `emulate/extruders.py:134`.
- **Regression test docstrings state bug, cause, consequence.**
  `tests/test_extruder.py:114`.
- **Cap an explanation at 30 words.** Applies to a `#` block and to the
  explanatory body of a docstring, regression-test docstrings included. Google
  docstrings themselves stay complete — the summary line and the `Args:` /
  `Returns:` / `Raises:` sections are structure, not narration, and are not
  capped. Applies to new and edited comments; leave untouched ones alone.
- **Name the failure mode, not the incident.** Don't narrate
  past → present → worked example. Never paste measurements, layer or line
  counts, timings, filenames, part names, or G-code lifted from a real
  production file: this repo is public and those files are not. "An unknown
  table speed is silently wrong" — not "on <part> the default was 400x fast".
- **American spelling** in names, comments, docstrings, and docs (`behavior`,
  `normalize`, `recognize`, `modeled`). The repo was swept once; keep it that way.
- **A fixture reduced from a real file carries its provenance.** Slicer headers
  name people and sites: `(Sliced by: ...)`, `(Printed by: ...)`, operator
  initials, a customer in a filename. Keep only the bytes the test actually
  needs and invent the rest. A cp1252 fixture needs one non-UTF-8 byte, not a
  real banner. Check before handing off:

  ```
  git diff origin/main...HEAD -- tests/ | grep -inE "sliced by|printed by|licensed to|operator:|serial"
  ```

- **Raise with the received value and type** (40 of 88 sites). But
  `diagnostics.py` returns `warnings` lists — that path is user error, not
  programmer error.
- **Cross-class invariants hard-fail at import** (`emulate/operations.py:448`).
  Fix what it names; don't route around it.
- **Google docstrings** on public API, with units. Units are deliberately generic
  (`units/s²`, not `mm`) — the library is unit-agnostic.
- **Extend by `@register`** + the `gcode_emulator.machines` entry-point group.
  No static maps.
- **Ratchet, don't sweep** (`pylint --fail-under=8.1`). Stop a backlog growing,
  report its size, don't expand scope to clear it.
- **Conventional Commits with scope**; `(#114)` in the subject, `Closes #114` in
  the body. Bodies under ~20 lines — this history runs 0–23, median 7.
- **`CHANGELOG.md` is append-only.** Add one bullet to the flat `## [Unreleased]`
  list, prefixed `Added:` / `Changed:` / `Fixed:` / `Removed:`. Never rewrite an
  existing bullet and never add a `###` heading there — the file uses git's union
  merge driver, which keeps both sides of anything it can't reconcile, so an
  edited line silently duplicates and a heading duplicates once branches add
  differing numbers of bullets above it. Grouped into sections at release.

## Documentation voice

Reference prose in `docs/` and `README.md`. Exemplar:
`docs/machine_settings.md`.

- **The API object is the grammatical subject.** A class, a function, or a
  machine performs the action being described.
- **Do not address the reader.** Describe what the library does.
- **State the thing.** No "not X, but Y" contrasts, no fragments for emphasis,
  no closing flourish.
- **A heading names its subject.**
- **Hedge what is conditional** (`can require`, `may differ`).
- **Full clauses and Oxford commas.**

Flat prose runs slightly longer. Accept the length. Do not pad to fill it and do
not compress back into fragments.

## Escalate to a human

- Removing or renaming public API, or changing what a field means.
- Machine-flavor constants (feed-rate bases, displacement, acceleration limits) —
  these come from hardware docs, not from a G-code file.
- New dependency; any edit to `poetry.lock` or `.gitlab-ci.yml`.
- Any change that required relaxing a test.
- Anything you could not verify.

## Handoff

- [ ] Bug: reproduced first, output pasted. Feature: approach agreed before coding
- [ ] `pytest tests/ -q` passes; `black --check` clean
- [ ] Tests added — for a bug, one that fails without the change
- [ ] One `CHANGELOG.md` bullet appended to the flat `[Unreleased]` list
- [ ] Only intended files staged
- [ ] New fixtures carry no operator, customer, or site identifiers
- [ ] Stated what was not verified
- [ ] Stopped before pushing

Draft the MR body and hand it over. Use
`.gitlab/merge_request_templates/Agent.md` — What / Why / How / Review focus,
under ~200 words. It is written for a human deciding whether to approve: the
case that proves the problem, and where to be suspicious. Detail stays in the
code and the commit message. One AI attribution per MR, in that body — never a
per-commit trailer.
