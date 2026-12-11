# Upstream source

This folder is an unmodified snapshot of [Click](https://github.com/pallets/click) at commit
`9ce34f20d2370f2e298268227edf0ffce6b9725f` (May 2025), distributed under the BSD 3-Clause License (see `LICENSE.txt`).

Changes from the upstream tree: documentation (except `docs/conf.py`, which one test reads), artwork and CI
configuration were removed to keep the snapshot small, and upstream regression tests were added to
`tests/test_options.py`.

Run the tests with `PYTHONPATH=src python -m pytest -q -W ignore::pytest.PytestDeprecationWarning tests`.
