# Upstream source

This folder is an unmodified snapshot of [sqlparse](https://github.com/andialbrecht/sqlparse) at commit
`073099d963e904ca45817e85d10bd81bf2b4373a` (July 2024), distributed under the BSD 3-Clause License (see `LICENSE`).

Changes from the upstream tree: `docs/`, `examples/`, CI configuration and the Makefile were removed to keep the
snapshot small, and one upstream regression test was added (`tests/test_split.py`, with
`tests/files/multiple_case_in_begin.sql`).

Run the tests with `python -m pytest -q tests`.
