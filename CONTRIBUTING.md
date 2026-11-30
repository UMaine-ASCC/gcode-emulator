# Contributing to gcode-emulator

Thank you for your interest in contributing to `gcode-emulator`. Contributions are welcome in the form of bug reports, feature requests, documentation improvements, and code changes.

## Reporting issues

Please open an issue on [GitHub](https://github.com/UMaine-ASCC/gcode-emulator/issues) with a minimal reproducible example and a description of the expected vs. actual behavior.

## Getting help

Questions about installing or using the library belong in the [GitHub issue tracker](https://github.com/UMaine-ASCC/gcode-emulator/issues). Please include the `gcode-emulator` version, the machine name, and a small G-code sample that you are able to share.

## Setting up a development environment

Requires Python 3.11 or newer and [Poetry](https://python-poetry.org/).

```bash
git clone https://github.com/UMaine-ASCC/gcode-emulator.git
cd gcode-emulator
poetry install --with dev,docs,extras -E viz
```

The test suite also runs with pip alone:

```bash
pip install -e ".[viz]" pytest
pytest
```

## Running tests

```bash
poetry run pytest
```

## Code style

This project uses `black` for formatting. Check compliance before submitting:

```bash
poetry run black --check .
```

## Submitting changes

1. Fork the repository and create a branch from `main`.
2. Make your changes, including tests for any new behavior.
3. Run `pytest` and `black --check .` locally before pushing.
4. Open a pull request against `main` with a clear description of the change and the motivation for it.

This repository is published from an internal one at each release, so pull requests are not merged on GitHub. A maintainer reviews the pull request, applies the change internally, and closes the pull request with a link. The release commit credits you as a co-author.

## License

Contributions are accepted under the Apache-2.0 license (section 5 of [LICENSE](LICENSE)). By opening a pull request you confirm you have the right to submit it under that license.
