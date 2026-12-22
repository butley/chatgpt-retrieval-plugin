import hashlib
import signal
from unittest.mock import Mock

import pytest

from server import consolidated


@pytest.fixture
def environment(monkeypatch):
    env = {
        "WEAVIATE_CLASS": "LegacyDocument",
        "WEAVIATE_URL": "http://weaviate:8080",
        "DATASTORE": "weaviate",
        "OPENAI_API_KEY": "fake-embedding-credential",
        "BEARER_TOKEN": "fake-legacy-token",
        "RETRIEVAL_OWNER_BINDINGS_FILE": "/owner/static/bindings.json",
        "RETRIEVAL_OWNER_PROVISION_TOKEN_SHA256": "a" * 64,
        "RETRIEVAL_OWNER_PROVISION_DB": "/owner/state/bindings.sqlite",
        "RETRIEVAL_OWNER_RESERVED_CLASS": "FormerDocument",
    }
    monkeypatch.setattr(consolidated.os, "environ", env)
    return env


def test_each_listener_receives_only_its_own_credentials(environment):
    (legacy_port, legacy), (owner_port, owner) = consolidated._worker_configs(environment)
    assert (legacy_port, owner_port) == (9982, 9983)
    assert legacy["BEARER_TOKEN"] == environment["BEARER_TOKEN"]
    assert all(not key.startswith("RETRIEVAL_OWNER_") for key in legacy)
    assert "BEARER_TOKEN" not in owner
    assert owner["RETRIEVAL_OWNER_PROVISION_DB"] == environment["RETRIEVAL_OWNER_PROVISION_DB"]
    assert owner["RETRIEVAL_OWNER_RESERVED_CLASS"] == "FormerDocument"
    assert owner["RETRIEVAL_OWNER_LEGACY_TOKEN_SHA256"] == hashlib.sha256(
        environment["BEARER_TOKEN"].encode()
    ).hexdigest()
    assert owner["WEAVIATE_CLASS"] == legacy["WEAVIATE_CLASS"] == "LegacyDocument"


def test_rejects_missing_private_scope_conflicting_ports_or_reused_operator_token(environment):
    for overrides in (
        {"RETRIEVAL_OWNER_BINDINGS_FILE": ""},
        {"RETRIEVAL_OWNER_PORT": "9982"},
        {"RETRIEVAL_OWNER_PORT": "100000"},
        {"RETRIEVAL_OWNER_PROVISION_TOKEN_SHA256": hashlib.sha256(
            environment["BEARER_TOKEN"].encode()
        ).hexdigest()},
    ):
        with pytest.raises(ValueError):
            consolidated._worker_configs({**environment, **overrides})


def test_listener_failure_stops_the_sibling_and_exits_nonzero(environment, monkeypatch):
    exited = Mock()
    exited.poll.return_value = 1
    sibling = Mock()
    sibling.poll.return_value = None
    monkeypatch.setattr(consolidated, "_start_worker", Mock(side_effect=[exited, sibling]))
    monkeypatch.setattr(consolidated.signal, "signal", Mock())

    assert consolidated.main() == 1
    exited.terminate.assert_not_called()
    sibling.terminate.assert_called_once()
    exited.wait.assert_called_once()
    sibling.wait.assert_called_once()


def test_sigterm_stops_both_workers_and_exits_cleanly(environment, monkeypatch):
    workers = [Mock(), Mock()]
    for worker in workers:
        worker.poll.return_value = None
    handlers = {}
    monkeypatch.setattr(consolidated, "_start_worker", Mock(side_effect=workers))
    monkeypatch.setattr(consolidated.signal, "signal", handlers.__setitem__)
    monkeypatch.setattr(
        consolidated.time, "sleep", lambda _: handlers[signal.SIGTERM](signal.SIGTERM, None)
    )

    assert consolidated.main() == 0
    for worker in workers:
        worker.terminate.assert_called_once()
        worker.wait.assert_called_once()
        worker.kill.assert_not_called()
