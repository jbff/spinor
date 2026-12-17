"""Shared fixtures."""

import sys

import pytest


@pytest.fixture(autouse=True)
def restore_argv(monkeypatch):
    """Undo any sys.argv assignment a test makes."""
    monkeypatch.setattr(sys, "argv", sys.argv[:])
