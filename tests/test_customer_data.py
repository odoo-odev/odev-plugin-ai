"""Whether a database that looks like a customer's is cloned (`AICommandMixin._ensure_database_safety`)."""

from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.common import mixins


def command(**flags):
    """A command on a customer-looking database: no demo data, never asked anything."""
    return SimpleNamespace(
        args=SimpleNamespace(**{"yolo": False, "allow_customer_data": False, **flags}),
        console=SimpleNamespace(confirm=lambda *_a, **_k: pytest.fail("asked for a confirmation")),
        _database_has_demo=lambda _db: False,
        _database_is_neutralized=lambda _db: False,
    )


@pytest.fixture(autouse=True)
def database(monkeypatch):
    monkeypatch.setattr(mixins, "LocalDatabase", lambda name: SimpleNamespace(name=name, exists=True))


def test_yolo_leaves_customer_data_out():
    assert not mixins.AICommandMixin._ensure_database_safety(command(yolo=True), "db")


def test_allow_customer_data_wins_over_yolo():
    assert mixins.AICommandMixin._ensure_database_safety(command(yolo=True, allow_customer_data=True), "db")
