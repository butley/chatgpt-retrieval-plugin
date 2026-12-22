import hashlib
import json
import secrets
import sqlite3
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from tests.test_owner_routing import authorization, write_registry
from server import main, owner_provisioning


ROUTE = "/internal/owner-bindings"


@pytest.fixture
def enabled(tmp_path, monkeypatch):
    registry = tmp_path / "bindings.json"
    write_registry(registry, {"installation_id": "test", "bindings": []})
    database = tmp_path / "provisioning.sqlite"
    operator = secrets.token_urlsafe(32)
    monkeypatch.setattr(main, "OWNER_BINDINGS_FILE", str(registry))
    monkeypatch.setenv("DATASTORE", "weaviate")
    monkeypatch.setenv(owner_provisioning.DATABASE_ENV, str(database))
    monkeypatch.setenv(owner_provisioning.TOKEN_DIGEST_ENV, hashlib.sha256(operator.encode()).hexdigest())
    provider = Mock()
    provider.return_value.query = AsyncMock(return_value=[])
    monkeypatch.setattr(owner_provisioning, "WeaviateDataStore", provider)
    return operator, registry, database, provider


def new_binding():
    return {
        "installationId": "test",
        "ownerId": str(uuid4()),
        "bindingId": str(uuid4()),
        "token": secrets.token_urlsafe(32),
    }


def test_only_operator_can_create_an_immutable_binding_and_restart_keeps_it(enabled):
    operator, _, database, provider = enabled
    first, second = new_binding(), new_binding()
    query = {"queries": [{"query": "disposable test input"}]}
    data_auth = authorization(first["token"], first["bindingId"])
    with TestClient(main.app) as client:
        assert client.put(ROUTE, headers=data_auth, json=first).status_code == 401
        for payload in ({**first, "installationId": "other"}, {**first, "token": operator}):
            assert client.put(ROUTE, headers=authorization(operator), json=payload).status_code == 409
        assert client.post("/query", json=query, headers=data_auth).status_code == 401

        for payload in (first, first, second):
            response = client.put(ROUTE, headers=authorization(operator), json=payload)
            assert response.status_code == 200
            assert response.json() == {key: value for key, value in payload.items() if key != "token"}
        swapped = authorization(first["token"], second["bindingId"])
        assert client.post("/query", json=query, headers=swapped).status_code == 401
        assert client.post("/query", json=query, headers=authorization(operator, first["bindingId"])).status_code == 401
        assert client.post("/query", json=query, headers=data_auth).status_code == 200
        assert client.put(ROUTE, headers=authorization(operator), json={**first, "token": second["token"]}).status_code == 409
        assert client.put(ROUTE, headers=authorization(operator), json={**new_binding(), "bindingId": first["bindingId"]}).status_code == 409

    assert provider.call_count == 2
    for call, payload in zip(provider.call_args_list, (first, second)):
        assert call.kwargs["collection_name"].endswith(payload["ownerId"].replace("-", ""))
        assert call.kwargs["managed_binding_id"] == payload["bindingId"]
        assert call.kwargs["create_managed"] is True
    assert first["token"].encode() not in database.read_bytes()

    with TestClient(main.app) as client:
        assert client.post("/query", json=query, headers=data_auth).status_code == 200
    assert provider.call_args.kwargs["create_managed"] is False


def test_partial_failure_is_retryable_and_owner_stays_unavailable_until_ready(enabled):
    operator, _, database, provider = enabled
    binding = new_binding()
    query = {"queries": [{"query": "disposable test input"}]}
    headers = authorization(binding["token"], binding["bindingId"])
    provider.side_effect = (RuntimeError("deliberate provider failure"), provider.return_value)
    with TestClient(main.app) as client:
        failed = client.put(ROUTE, headers=authorization(operator), json=binding)
        assert failed.status_code == 503
        assert binding["bindingId"] not in failed.text
        assert client.post("/query", json=query, headers=headers).status_code == 401
        with sqlite3.connect(database) as connection:
            assert connection.execute("SELECT ready FROM provisioned_owner_bindings").fetchall() == [(0,)]
    with TestClient(main.app) as client:
        assert client.put(ROUTE, headers=authorization(operator), json=binding).status_code == 200
        assert client.post("/query", json=query, headers=headers).status_code == 200
    assert provider.call_count == 2


def test_rejects_malformed_requests_and_preserves_offline_bindings(enabled):
    operator, registry, _, provider = enabled
    binding = new_binding()
    manual = {
        "owner_id": binding["ownerId"], "binding_id": binding["bindingId"],
        "token_sha256": hashlib.sha256(binding["token"].encode()).hexdigest(),
        "enabled": False, "collection": "ManualUser" + binding["ownerId"].replace("-", ""),
    }
    write_registry(registry, {"installation_id": "test", "bindings": [manual]})
    headers = {**authorization(operator), "Content-Type": "application/json"}
    with TestClient(main.app) as client:
        assert client.put(ROUTE, headers=headers, json=binding).status_code == 409
        duplicate = json.dumps(binding).replace('"installationId":', '"installationId": "other", "installationId":')
        assert client.put(ROUTE, headers=headers, content=duplicate).status_code == 400
        assert client.put(ROUTE, headers=headers, json={**binding, "collection": "OpenAIDocument"}).status_code == 400
        assert client.put(ROUTE, headers=headers, content="A" * 3000).status_code == 413
    provider.assert_not_called()


def test_provisioning_endpoint_is_disabled_in_existing_modes(enabled, monkeypatch):
    operator, _, _, _ = enabled
    monkeypatch.delenv(owner_provisioning.DATABASE_ENV)
    monkeypatch.delenv(owner_provisioning.TOKEN_DIGEST_ENV)
    with TestClient(main.app) as client:
        assert client.put(ROUTE, headers=authorization(operator), json=new_binding()).status_code == 404
    monkeypatch.setattr(main, "OWNER_BINDINGS_FILE", None)
    monkeypatch.setattr(main, "get_datastore", AsyncMock())
    with TestClient(main.app) as client:
        assert client.put(ROUTE, headers=authorization(operator), json=new_binding()).status_code == 404


def test_shared_service_token_cannot_be_provisioned_as_an_owner_credential(enabled, monkeypatch):
    operator, _, _, provider = enabled
    binding = new_binding()
    monkeypatch.setenv(
        "RETRIEVAL_OWNER_LEGACY_TOKEN_SHA256", hashlib.sha256(binding["token"].encode()).hexdigest()
    )
    with TestClient(main.app) as client:
        assert client.put(ROUTE, headers=authorization(operator), json=binding).status_code == 409
    provider.assert_not_called()
