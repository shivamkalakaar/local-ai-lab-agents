"""Pytest plugin for S11 validation: the harness variant named by S11_VARIANT_CONFIG becomes the default.

search/validate.py copies this file into a variant's code tree as s11_variant_plugin.py and runs a small test
subset with `-p s11_variant_plugin`. Every tool module of the variant is imported first, so a module that
changes the guard or the sandbox at import time makes the guard tests fail. Without the variable it does nothing.
"""

import copy
import os


def pytest_configure(config):
    path = os.environ.get("S11_VARIANT_CONFIG")
    if not path:
        return
    from coder import loop
    from coder.harness_config import HarnessConfig
    from coder.tools import variants

    variant = HarnessConfig.load(path)
    variants._discover()
    for name in variant.variants:
        variants.get(name)
    original = loop.Session.__init__

    def init(self, *args, harness=None, **kwargs):
        original(self, *args, harness=copy.deepcopy(variant) if harness is None else harness, **kwargs)

    loop.Session.__init__ = init
