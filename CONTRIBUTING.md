# Contributing to ArrayPact

ArrayPact validates scientific array contracts and plans numeric representation
changes. A small example dataset with expected bindings or diagnostics makes
a useful bug report or new profile proposal.

Everyone taking part is expected to follow the
[Code of Conduct](https://github.com/shinobi-dosho/arraypact/blob/main/CODE_OF_CONDUCT.md).

## Scope and philosophy

Keep shared constraints explicit and portable. The core package owns
generic matching, checks and conversion. The radio package expresses selected
consumer requirements through the same API available to downstream authors.
Producer adapters and operations such as resampling, calibration and reference
frame transformations belong with the consuming project.

See **[`AGENTS.md`](https://github.com/shinobi-dosho/arraypact/blob/main/AGENTS.md)**
for the design rationale and the conventions review comments are drawn from.
Read it before changing anything structural.

## Ways to contribute

- **Report bugs** via [issues](https://github.com/shinobi-dosho/arraypact/issues).
  A report that says what you ran, what the input looked like, and what happened
  instead is worth more than a traceback alone. Security issues go to
  `SECURITY.md`, never to a public issue.
- **Fix a bug**, with a regression test that fails without the fix.
- **Improve documentation** under `docs/`, or the docstrings that feed the API
  reference. Documentation that has gone stale against the code is a bug.
- **Sizable change or addition** — open an issue to discuss it first, especially
  for anything that adds a dependency or widens the scope above.

## Development setup

Use Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/shinobi-dosho/arraypact.git
cd arraypact
uv sync --locked
uv run pytest
uv run ruff check .

# enable the repo's pre-commit hook (once per clone)
git config core.hooksPath .githooks
```

Run the `git config` command once per clone to enable the tracked hook.

### The pre-commit hook

`.githooks/pre-commit` is a tracked shell script (no `pre-commit` framework, no
separate pinned tool universe). It runs two checks.

- **lint** — `ruff check` and `ruff format --check` over staged Python files, on
  every commit that touches `.py`. The hook uses the same locked Ruff version
  as CI. To fix a format failure, run `uv run ruff format <file>` and stage the
  updated file.
- **audit** — `uv lock --check` then `pip-audit` over the locked runtime
  dependencies for both distributions, including the `units` and `tables`
  extras. It runs
  when the commit touches either workspace manifest or `uv.lock`.

`git commit --no-verify` bypasses the hook. CI runs lint and tests with
`uv run --locked`. Update and commit `uv.lock` when dependencies change.

## Testing

```bash
uv run pytest -q
```

Assert the bindings, diagnostics and values a caller depends on. Add a regression
test that fails before the fix.

## Code style

- Run `uv run ruff check .` before opening a pull request.
  Ruff runs at `line-length = 100` with the rule set selected in
  `pyproject.toml` — stated outright rather than inherited, so a ruff release
  cannot widen it under you.
- `ruff format` is available and uses the same line width.
- Use **type hints** and write **docstrings** on public API — they render into
  the Sphinx API reference via autodoc.
- Match the surrounding code's naming, comment density, and idiom.

## Documentation

```bash
uv sync --locked
uv run sphinx-build -b html docs docs/_build/html -W --keep-going
```

With `-W`, warnings fail the build in CI and locally. Use absolute GitHub URLs
for links to repository-root files in the Markdown Sphinx renders.

## Pull requests

1. Branch off `main` and keep PRs **small and focused** — one logical change per
   PR is much easier to review.
2. Make sure `uv run pytest -q` and `uv run ruff check .` pass locally,
   and that docs build if you touched public API.
3. Push and open a PR against `main`. Reference any related issue
   (e.g. "Closes #12").
4. **CI must be green.** The matrix runs tests and Ruff on Python 3.12,
   3.13 and 3.14. CI also builds the docs and audits locked runtime dependencies.

### Commit messages

Write clear, descriptive commit messages explaining *why* a change is made. No
formal convention (Conventional Commits, sign-off/DCO, or CLA) is required.

Provenance for an assistant-assisted commit goes in a commit trailer and never
in the PR description — see
[*Attribution: commit trailers yes, PR trailers no*](https://github.com/shinobi-dosho/.github/blob/main/AGENTS.md#attribution-commit-trailers-yes-pr-trailers-no).

## Versioning and releases

The project follows [Semantic Versioning](https://semver.org/). The maintainer
updates both workspace versions, the exact core pin in `radio/pyproject.toml`,
`CITATION.cff` and `uv.lock`. Publishing one GitHub Release runs CI and builds
both distributions. The workflow uploads the core wheel and source archive
first, then uploads the radio artifacts using the second publisher.

For a first release, register one pending GitHub Trusted Publisher per project
in the [PyPI publishing settings](https://pypi.org/manage/account/publishing/).
Both entries use owner `shinobi-dosho`, repository `arraypact` and workflow
filename `publish.yml`. Use the following GitHub environments so PyPI can
distinguish the two pending entries.

| PyPI project | GitHub environment |
| --- | --- |
| `arraypact` | `pypi` |
| `arraypact-radio` | `pypi-radio` |

## License

By contributing, you agree that your contributions are licensed under the
project's [Apache License 2.0](https://github.com/shinobi-dosho/arraypact/blob/main/LICENSE).

You are responsible for ensuring that you have the right to submit your
contribution under this licence, including any necessary employer or
third-party permissions. Do not submit confidential, proprietary, or
otherwise restricted material that you are not authorised to release.
The project's open-source terms apply irrespective of contributors'
employment or institutional affiliations. See [NOTICE](https://github.com/shinobi-dosho/arraypact/blob/main/NOTICE).
