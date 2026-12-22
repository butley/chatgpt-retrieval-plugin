import asyncio
import hashlib
import json
import os
import secrets
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from loguru import logger

os.environ.setdefault("BEARER_TOKEN", "test-token")
os.environ.setdefault("OPENAI_API_KEY", "test-key")

from models.models import Document, QueryResult  # noqa: E402
from server import main, owner_routing  # noqa: E402
from services import file as file_service  # noqa: E402


def authorization(token, binding_id=None):
    headers = {"Authorization": f"Bearer {token}"}
    if binding_id is not None:
        headers["X-Retrieval-Binding"] = binding_id
    return headers


def write_registry(path, registry):
    """An operator atomically replaces the current registry."""
    next_path = path.with_suffix(".next")
    fd = os.open(next_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        json.dump(registry, file)
    next_path.replace(path)


@pytest.fixture
def scoped(tmp_path, monkeypatch):
    path = tmp_path / "bindings.json"
    tokens = [secrets.token_urlsafe(32), secrets.token_urlsafe(32)]
    owners = [uuid.uuid4(), uuid.uuid4()]
    collections = [f"TestUser{owner.hex}" for owner in owners]
    registry = {
        "installation_id": "test",
        "bindings": [
            {
                "owner_id": str(owner),
                "binding_id": str(uuid.uuid4()),
                "token_sha256": hashlib.sha256(token.encode()).hexdigest(),
                "collection": collection,
                "enabled": True,
            }
            for collection, token, owner in zip(collections, tokens, owners)
        ],
    }
    write_registry(path, registry)

    stores = []
    for i in range(2):
        store = Mock()
        store.query = AsyncMock(return_value=[QueryResult(query=f"owner-{i}", results=[])])
        store.upsert = AsyncMock(return_value=[f"owner-{i}"])
        store.delete = AsyncMock(return_value=True)
        stores.append(store)
    by_collection = dict(zip(collections, stores))
    factory = AsyncMock(side_effect=lambda *, collection_name: by_collection[collection_name])
    uploads = AsyncMock(return_value=Document(id="file-id", text="upload fixture"))
    monkeypatch.setenv("DATASTORE", "weaviate")
    monkeypatch.setattr(main, "OWNER_BINDINGS_FILE", str(path))
    monkeypatch.setattr(owner_routing, "get_datastore", factory)
    monkeypatch.setattr(main, "get_document_from_file", uploads)
    monkeypatch.setattr(main, "get_datastore", AsyncMock(side_effect=AssertionError("legacy fallback")))
    return path, registry, tokens, stores, factory, uploads


def test_only_the_authenticated_owner_store_is_used_on_every_route(scoped):
    _, registry, tokens, stores, factory, uploads = scoped
    assert factory.await_count == 0
    with TestClient(main.app) as client:
        for i in [0, 1, 0]:
            headers = authorization(tokens[i], registry["bindings"][i]["binding_id"])
            payload = {"queries": [{"query": "identical text"}]}
            for route in ("/query", "/sub/query"):
                response = client.post(route, json=payload, headers=headers)
                assert response.status_code == 200
                assert response.json()["results"][0]["query"] == f"owner-{i}"
            upsert = client.post(
                "/upsert", headers=headers,
                json={"documents": [{"id": "same-id", "text": "same text"}]},
            )
            assert upsert.json() == {"ids": [f"owner-{i}"]}
            upload = client.post(
                "/upsert-file", headers=headers,
                files={"file": ("test.txt", b"same text")},
            )
            assert upload.json() == {"ids": [f"owner-{i}"]}
            delete = client.request("DELETE", "/delete", json={"ids": ["same-id"]}, headers=headers)
            assert delete.json() == {"success": True}
    assert factory.await_count == 2
    assert uploads.await_count == 3
    assert [store.query.await_count for store in stores] == [4, 2]
    assert [store.upsert.await_count for store in stores] == [4, 2]
    assert [store.delete.await_count for store in stores] == [2, 1]


def test_overlapping_queries_keep_separate_datastores(scoped):
    _, registry, tokens, stores, _, _ = scoped
    both_started = asyncio.Event()
    started = set()

    def response_for_owner(owner):
        async def query(queries):
            started.add(owner)
            if len(started) == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=2)
            return [QueryResult(query=owner, results=[])]
        return query

    for owner, store in zip(("first", "second"), stores):
        store.query.side_effect = response_for_owner(owner)

    with TestClient(main.app) as client, ThreadPoolExecutor(2) as pool:
        def query(index):
            headers = authorization(tokens[index], registry["bindings"][index]["binding_id"])
            return client.post("/sub/query", json={"queries": [{"query": "fixture"}]}, headers=headers)

        first, second = pool.map(query, (0, 1))
    assert first.json()["results"][0]["query"] == "first"
    assert second.json()["results"][0]["query"] == "second"


def test_overlapping_file_uploads_parse_request_local_streams(scoped, monkeypatch):
    _, registry, tokens, stores, _, _ = scoped
    both_parsing = Barrier(2)
    original_extract = file_service.extract_text_from_file

    def extract(stream, mimetype):
        both_parsing.wait(timeout=3)
        return original_extract(stream, mimetype)

    monkeypatch.setattr(main, "get_document_from_file", file_service.get_document_from_file)
    monkeypatch.setattr(file_service, "extract_text_from_file", extract)
    legacy_extract = AsyncMock(side_effect=AssertionError("shared temporary upload path"))
    monkeypatch.setattr(file_service, "extract_text_from_form_file", legacy_extract)

    with TestClient(main.app) as client, ThreadPoolExecutor(2) as pool:
        def upload(index):
            headers = authorization(tokens[index], registry["bindings"][index]["binding_id"])
            body = f"fixture-{index}".encode()
            return client.post("/upsert-file", files={"file": ("same.txt", body, "text/plain")}, headers=headers)

        first, second = pool.map(upload, (0, 1))
    assert first.status_code == second.status_code == 200
    for i, store in enumerate(stores):
        assert store.upsert.await_args.args[0][0].text == f"fixture-{i}"
    legacy_extract.assert_not_called()


def test_rejects_unauthorized_credentials_and_forged_selectors_before_datastore(scoped):
    _, registry, tokens, stores, _, uploads = scoped
    binding_id = registry["bindings"][0]["binding_id"]
    wrong_binding_id = registry["bindings"][1]["binding_id"]
    secret = authorization(tokens[0], binding_id)
    other_collection = registry["bindings"][1]["collection"]
    with TestClient(main.app) as client:
        assert client.post("/query", json={"queries": []}).status_code in (401, 403)
        for token in ("wrong-token", main.BEARER_TOKEN):
            assert client.post("/sub/query", json={"queries": []}, headers=authorization(token, binding_id)).status_code == 401
        for headers in (
            authorization(tokens[0]),
            authorization(tokens[0], wrong_binding_id),
            [*secret.items(), ("X-Retrieval-Binding", wrong_binding_id)],
        ):
            assert client.post("/sub/query", json={"queries": []}, headers=headers).status_code == 401
        assert client.post(
            "/query", params={"collection": other_collection}, json={"queries": []}, headers=secret,
        ).status_code == 400
        assert client.post(
            "/sub/query", json={"queries": []}, headers={**secret, "X-Retrieval-Collection": other_collection},
        ).status_code == 400
        assert client.post(
            "/upsert", headers=secret,
            json={"documents": [{"text": "fixture", "metadata": {"collection": other_collection}}]},
        ).status_code == 400
        for data in ({"metadata": json.dumps({"owner_id": "fake"})}, {"collection": other_collection}):
            assert client.post(
                "/upsert-file", headers=secret, data=data,
                files={"file": ("a.txt", b"fixture")},
            ).status_code == 400
    for store in stores:
        assert not (store.query.called or store.upsert.called or store.delete.called)
    uploads.assert_not_called()


def test_private_failures_keep_provider_payloads_out_of_logs(scoped):
    _, registry, tokens, stores, _, _ = scoped
    secret_detail = "provider echoed a private query and document id"
    partial = main.WeaviateBatchWriteError(succeeded_ids=["private-success"], failed_ids=["private-failure"])
    stores[0].query.side_effect = ValueError(secret_detail)
    stores[0].upsert.side_effect = partial
    messages = []
    handler = logger.add(messages.append, format="{message}")
    try:
        with TestClient(main.app) as client:
            headers = authorization(tokens[0], registry["bindings"][0]["binding_id"])
            assert client.post("/query", json={"queries": []}, headers=headers).status_code == 500
            response = client.post("/upsert", json={"documents": []}, headers=headers)
            assert response.status_code == 502
            assert response.json()["detail"] == partial.as_http_detail()
    finally:
        logger.remove(handler)
    joined = "".join(messages)
    assert "Private retrieval query failed" in joined
    assert secret_detail not in joined
    assert "private-failure" not in joined


def test_deletion_accepts_document_or_source_filters_without_broad_deletion(scoped):
    _, registry, tokens, stores, _, _ = scoped
    with TestClient(main.app) as client:
        headers = authorization(tokens[0], registry["bindings"][0]["binding_id"])
        for invalid in (
            {"filter": {}}, {"filter": {"author": "author"}},
            {"ids": [" "]}, {"ids": ["note"], "filter": {"source_id": "chat"}},
        ):
            assert client.request("DELETE", "/delete", headers=headers, json=invalid).status_code == 400
        assert client.request(
            "DELETE", "/delete", headers=headers, json={"delete_all": True},
        ).status_code == 403
        stores[0].delete.assert_not_called()
        for name in ("source_id", "document_id"):
            response = client.request(
                "DELETE", "/delete", headers=headers, json={"filter": {name: "test-id"}},
            )
            assert response.status_code == 200
            assert getattr(stores[0].delete.await_args.kwargs["filter"], name) == "test-id"
    stores[1].delete.assert_not_called()


def test_registry_changes_rotate_revoke_and_refuse_unvalidated_mappings(scoped):
    path, registry, tokens, stores, factory, _ = scoped
    b1, b2 = registry["bindings"]
    payload = {"queries": [{"query": "test"}]}
    rotated_token = secrets.token_urlsafe(32)
    with TestClient(main.app) as client:
        b1["token_sha256"] = hashlib.sha256(rotated_token.encode()).hexdigest()
        write_registry(path, registry)
        assert client.post("/query", json=payload, headers=authorization(tokens[0], b1["binding_id"])).status_code == 401
        assert client.post("/query", json=payload, headers=authorization(rotated_token, b1["binding_id"])).status_code == 200
        b1["enabled"] = False
        b2["collection"] = "UnvalidatedUser" + uuid.UUID(b2["owner_id"]).hex
        write_registry(path, registry)
        assert client.post("/query", json=payload, headers=authorization(rotated_token, b1["binding_id"])).status_code == 401
        assert client.post("/query", json=payload, headers=authorization(tokens[1], b2["binding_id"])).status_code == 401
        path.unlink()
        assert client.post("/query", json=payload, headers=authorization(tokens[1], b2["binding_id"])).status_code == 503
    assert stores[0].query.await_count == 1
    stores[1].query.assert_not_called()
    assert factory.await_count == 2


@pytest.mark.parametrize("field", ["owner_id", "binding_id", "collection", "token_sha256"])
def test_duplicate_binding_values_are_rejected_before_creating_stores(scoped, field):
    path, registry, _, _, factory, _ = scoped
    registry["bindings"][1][field] = registry["bindings"][0][field]
    write_registry(path, registry)
    with pytest.raises(owner_routing.OwnerBindingsError, match="Duplicate"):
        with TestClient(main.app):
            pass
    factory.assert_not_called()


def test_reserved_collection_and_nonprivate_registry_are_rejected(scoped):
    path, registry, _, _, factory, _ = scoped
    registry["bindings"][0]["collection"] = "OpenAIDocument"
    write_registry(path, registry)
    with pytest.raises(owner_routing.OwnerBindingsError, match="reserved"):
        with TestClient(main.app):
            pass
    os.chmod(path, 0o644)
    with pytest.raises(owner_routing.OwnerBindingsError, match="private regular"):
        with TestClient(main.app):
            pass
    factory.assert_not_called()


def test_registry_size_and_owner_are_validated_before_provider_startup(scoped, monkeypatch):
    path, registry, _, _, factory, _ = scoped
    with path.open("ab") as file:
        file.write(b" " * (1 << 20))
    with pytest.raises(owner_routing.OwnerBindingsError, match="exceeds 1 MiB"):
        with TestClient(main.app):
            pass
    write_registry(path, registry)
    uid = path.stat().st_uid
    with monkeypatch.context() as patch:
        patch.setattr(owner_routing.os, "geteuid", lambda: uid + 1)
        with pytest.raises(owner_routing.OwnerBindingsError, match="owned by the service"):
            with TestClient(main.app):
                pass
    factory.assert_not_called()


def test_collection_cannot_be_reassigned_to_another_owner(scoped):
    path, registry, _, _, factory, _ = scoped
    del registry["bindings"][0]
    registry["bindings"][0]["owner_id"] = str(uuid.uuid4())
    write_registry(path, registry)
    with pytest.raises(owner_routing.OwnerBindingsError, match="does not match its owner"):
        with TestClient(main.app):
            pass
    factory.assert_not_called()


def test_legacy_mode_still_authenticates_the_single_service_token(monkeypatch):
    token = secrets.token_urlsafe(32)
    monkeypatch.setattr(main, "OWNER_BINDINGS_FILE", None)
    monkeypatch.setattr(main, "BEARER_TOKEN", token)
    store = Mock()
    store.query = AsyncMock(return_value=[])
    store.delete = AsyncMock(return_value=True)
    monkeypatch.setattr(main, "get_datastore", AsyncMock(return_value=store))
    with TestClient(main.app) as client:
        for path in ("/query", "/sub/query"):
            assert client.post(path, json={"queries": []}, headers=authorization("wrong")).status_code == 401
            assert client.post(path, json={"queries": []}, headers=authorization(token)).status_code == 200
        assert client.request(
            "DELETE", "/delete", headers=authorization(token), json={"delete_all": True},
        ).status_code == 200
    assert store.query.await_count == 2
    store.delete.assert_awaited_once_with(ids=None, filter=None, delete_all=True)


def test_owner_queries_refuse_a_static_binding_reusing_the_shared_token(scoped, monkeypatch):
    _, registry, tokens, stores, _, _ = scoped
    monkeypatch.setenv(
        "RETRIEVAL_OWNER_LEGACY_TOKEN_SHA256", hashlib.sha256(tokens[0].encode()).hexdigest()
    )
    first = authorization(tokens[0], registry["bindings"][0]["binding_id"])
    second = authorization(tokens[1], registry["bindings"][1]["binding_id"])
    with TestClient(main.app) as client:
        for path in ("/query", "/sub/query"):
            assert client.post(path, json={"queries": []}, headers=first).status_code == 401
            assert client.post(path, json={"queries": []}, headers=second).status_code == 200
    stores[0].query.assert_not_awaited()


@pytest.mark.asyncio
async def test_unauthenticated_local_server_refuses_private_mode(monkeypatch, tmp_path):
    from local_server import main as local_main

    get_store = AsyncMock()
    monkeypatch.setenv(owner_routing.OWNER_BINDINGS_ENV, str(tmp_path / "bindings.json"))
    monkeypatch.setattr(local_main, "get_datastore", get_store)
    with pytest.raises(RuntimeError, match="authenticated retrieval server"):
        await local_main.startup()
    get_store.assert_not_called()
