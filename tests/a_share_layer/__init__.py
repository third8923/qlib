"""Tests for the A-share adaptation layer (``a_share``) and workbench.

The suite is split so a failing area points at the responsible layer:

``test_core_*.py``      pure helpers in ``a_share._core`` -- no qlib, no network
``test_config_build.py`` config generation (the YAML contract qlib depends on)
``test_retrain.py``     the retrain decision state machine
``test_signals.py``     signal formatting / profile helpers
``test_workbench_api.py`` HTTP surface of the dashboard

The whole suite must run offline and finish in seconds: nothing here trains a
model or downloads data.
"""
