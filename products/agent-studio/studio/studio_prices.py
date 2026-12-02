"""pytest plugin: lets the HW1 live tests run on the Studio's open models.

    cd ../hw1 && PYTHONPATH=../agent-studio CS329Z_GRADING_MODEL=amazon/ergo-1.0 \
        uv run pytest -m live -s -p studio_prices
"""
from models import register

register()
