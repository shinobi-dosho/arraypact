# Security Policy

## Supported versions

Security fixes are applied to the latest release only; there are no
long-term-support branches. While the project is pre-1.0, that means the newest
`0.x`.

| Version | Supported |
| ------- | --------- |
| latest `0.x` | :white_check_mark: |
| older       | :x: |

## Reporting a vulnerability

**Please do not report security issues in public GitHub issues.**

Report vulnerabilities privately by email to **sphemakh@gmail.com** (or via
GitHub's [private vulnerability reporting][ghsa] on this repository, if
enabled). Include enough detail to reproduce — affected version, the operation
you ran, the inputs involved, and the impact you observed.

We aim to acknowledge reports within a reasonable time, work with you on a fix,
and credit you in the release notes if you'd like.

[ghsa]: https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability

## Security posture

Schema and conversion-plan JSON are data. Loading them resolves supported
fields and format versions with the core codec. The loader never imports an
authoring module or executes code named in a document. Plan replay rebuilds the
plan from the schema, requested targets and current node metadata, then checks
the rebuilt result before applying it.

The core has no shell commands or dataset writers. It accepts xarray objects,
pandas DataFrames and PyArrow Tables already opened by the caller. Callers are
responsible for the safety of storage
backends and the scientific trustworthiness of supplied schemas, metadata and
unit tables. Coordinate validation loads the requested vectors into memory, and
large unconstrained searches can use substantial resources. Apply input size
limits at the application boundary when serving untrusted callers.

Conversion returns a Dataset. Unchanged arrays may still share data with the
input. The repository's example exporter writes the tracked JSON files when
explicitly invoked.

## Dependency discipline

Runtime dependencies are pinned in `uv.lock` and audited by `pip-audit`, run
both by `.githooks/pre-commit` (on commits touching a workspace manifest or
`uv.lock`) and by the `audit` CI job. Both audit the locked external runtime
dependencies for both distributions, including the optional `units` and
`tables` extras.

When an advisory lands, raise the floor in `pyproject.toml` as well as
regenerating the lock: the lock alone protects this repo's checkouts, but a
downstream `pip install` resolving against an old floor could still land on a
flagged release.
