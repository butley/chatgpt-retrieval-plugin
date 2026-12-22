from copy import deepcopy
from unittest.mock import Mock, call

import pytest
from loguru import logger
from weaviate.util import generate_uuid5

from datastore.providers import weaviate_datastore as provider
from models.models import (
    DocumentChunk,
    DocumentChunkMetadata,
    DocumentMetadataFilter,
    QueryWithEmbedding,
)


def mock_collection(name):
    schema = deepcopy(provider.SCHEMA)
    schema["class"] = name
    schema["properties"].extend(deepcopy(provider.RETRIEVAL_METADATA_SCHEMA))
    client = Mock()
    client.schema.exists.return_value = True
    client.schema.get.return_value = schema
    return client


@pytest.mark.parametrize(
    "name", ["", "lowerCase", "Path/Segment", "Whitespace ", "Type-Name"]
)
def test_invalid_collection_is_rejected_before_connecting(monkeypatch, name):
    client_factory = Mock()
    monkeypatch.setattr(provider, "Client", client_factory)

    with pytest.raises(ValueError, match="Invalid Weaviate collection name"):
        provider.WeaviateDataStore(collection_name=name)

    client_factory.assert_not_called()


def test_explicit_collection_must_exist(monkeypatch):
    client = mock_collection("TestMissing")
    client.schema.exists.return_value = False
    monkeypatch.setattr(provider, "Client", Mock(return_value=client))

    with pytest.raises(ValueError, match="has not been provisioned"):
        provider.WeaviateDataStore(collection_name="TestMissing")

    assert client.schema.mock_calls == [call.exists("TestMissing")]


def test_explicit_collection_requires_compatible_properties(monkeypatch):
    client = mock_collection("TestIncompatible")
    client.schema.get.return_value["properties"][0]["dataType"] = ["boolean"]
    monkeypatch.setattr(provider, "Client", Mock(return_value=client))

    with pytest.raises(ValueError, match="incompatible schema"):
        provider.WeaviateDataStore(collection_name="TestIncompatible")

    assert client.schema.mock_calls == [
        call.exists("TestIncompatible"),
        call.get("TestIncompatible"),
    ]


def test_explicit_collection_requires_retrieval_metadata(monkeypatch):
    client = mock_collection("TestOlder")
    client.schema.get.return_value["properties"] = provider.SCHEMA["properties"]
    monkeypatch.setattr(provider, "Client", Mock(return_value=client))

    with pytest.raises(ValueError, match="incompatible schema"):
        provider.WeaviateDataStore(collection_name="TestOlder")

    client.schema.create_class.assert_not_called()


def test_existing_legacy_collection_preserves_object_id_input(monkeypatch):
    client = Mock()
    client.schema.contains.return_value = True
    client.schema.get.return_value = deepcopy(provider.SCHEMA)
    monkeypatch.setattr(provider, "Client", Mock(return_value=client))
    store = provider.WeaviateDataStore()
    chunk = DocumentChunk(id="test_0", text="test", metadata=DocumentChunkMetadata(document_id="test"))

    assert str(store._chunk_payload(chunk)) == (
        "id='test_0' text='test' metadata=DocumentChunkMetadata(source=None, "
        "source_id=None, url=None, created_at=None, author=None, type=None, "
        "document_id='test') embedding=None"
    )
    chunk.metadata.doc_type = "BAF_CHAT_MESSAGE"
    with pytest.raises(ValueError, match="does not support doc_type"):
        store._chunk_payload(chunk)


def test_legacy_collection_uses_configured_default_and_may_create_schema(monkeypatch):
    client = Mock()
    client.schema.contains.return_value = False
    monkeypatch.setattr(provider, "WEAVIATE_CLASS", "TestLegacy")
    monkeypatch.setattr(provider, "Client", Mock(return_value=client))

    store = provider.WeaviateDataStore()

    assert store.collection_name == "TestLegacy"
    expected_schema = {**provider.SCHEMA, "class": "TestLegacy"}
    expanded_schema = {
        **expected_schema,
        "properties": expected_schema["properties"] + provider.RETRIEVAL_METADATA_SCHEMA,
    }
    assert client.schema.mock_calls == [
        call.contains(expected_schema),
        call.create_class(expanded_schema),
    ]


@pytest.mark.asyncio
async def test_instances_scope_schema_writes_queries_and_deletes(monkeypatch):
    names = ["TestAccountA", "TestAccountB"]
    clients = [mock_collection(name) for name in names]
    monkeypatch.setattr(provider, "Client", Mock(side_effect=clients))
    stores = [provider.WeaviateDataStore(collection_name=name) for name in names]
    chunk = DocumentChunk(
        id="same-id_0",
        text="shared example",
        metadata=DocumentChunkMetadata(
            document_id="same-id", doc_type="BAF_CHAT_MESSAGE", reference="example-reference"
        ),
        embedding=[0.1, 0.2],
    )
    filter_by_id = DocumentMetadataFilter(document_id="same-id", doc_type="BAF_CHAT_MESSAGE")
    queries = [
        QueryWithEmbedding(query="example", embedding=chunk.embedding),
        QueryWithEmbedding(query="example", embedding=chunk.embedding, filter=filter_by_id),
    ]
    ids = []
    for store, client, name in zip(stores, clients, names):
        assert client.schema.mock_calls == [call.exists(name), call.get(name)]
        with pytest.raises(AttributeError):
            store.collection_name = "Other"

        batch = Mock()
        object_id = generate_uuid5(chunk.copy(exclude={"metadata": {"type"}}), name)
        ids.append(object_id)
        batch.create_objects.return_value = [{"id": object_id, "result": {}}]
        monkeypatch.setattr(store, "_new_manual_batch", Mock(return_value=batch))
        assert await store._upsert({"same-id": [chunk]}) == ["same-id"]
        assert batch.add_data_object.call_args.kwargs["uuid"] == object_id
        assert batch.add_data_object.call_args.kwargs["class_name"] == name
        assert batch.add_data_object.call_args.kwargs["data_object"]["doc_type"] == "BAF_CHAT_MESSAGE"
        assert batch.add_data_object.call_args.kwargs["data_object"]["reference"] == "example-reference"

        query_builder = client.query.get.return_value
        query_builder.with_hybrid.return_value = query_builder
        query_builder.with_where.return_value = query_builder
        query_builder.with_limit.return_value = query_builder
        query_builder.with_additional.return_value = query_builder
        stored = batch.add_data_object.call_args.kwargs["data_object"]
        query_builder.do.return_value = {"data": {"Get": {name: [
            {**stored, "_additional": {"score": 1.0}}
        ]}}}
        results = await store._query(queries)
        assert len(results) == 2
        assert results[1].results[0].metadata.doc_type == "BAF_CHAT_MESSAGE"
        assert results[1].results[0].metadata.reference == "example-reference"
        assert query_builder.with_where.call_args.args[0]["operands"][-1]["path"] == ["doc_type"]
        assert [query.args[0] for query in client.query.get.call_args_list] == [name, name]

        client.batch.delete_objects.return_value = {
            "results": {"matches": 1, "successful": 1, "failed": 0}
        }
        assert await store.delete(ids=["same-id"])
        assert await store.delete(filter=filter_by_id)
        assert await store.delete(delete_all=True)
        deletes = client.batch.delete_objects.call_args_list
        assert [delete.kwargs["class_name"] for delete in deletes] == [name] * 3
        assert client.schema.mock_calls == [call.exists(name), call.get(name)]
    assert ids[0] != ids[1]


@pytest.mark.asyncio
async def test_private_weaviate_diagnostics_exclude_requests_and_provider_errors(monkeypatch):
    name = "TestPrivate"
    client = mock_collection(name)
    monkeypatch.setattr(provider, "Client", Mock(return_value=client))
    store = provider.WeaviateDataStore(collection_name=name)
    query_builder = client.query.get.return_value
    query_builder.with_hybrid.return_value = query_builder
    query_builder.with_limit.return_value = query_builder
    query_builder.with_additional.return_value = query_builder
    query_builder.do.return_value = {"data": {"Get": {name: []}}}
    client.batch.delete_objects.return_value = {
        "results": {"successful": 0, "objects": ["private-delete-error"]},
    }
    batch = Mock()
    monkeypatch.setattr(store, "_new_manual_batch", Mock(return_value=batch))
    chunk = DocumentChunk(
        id="private-chunk", text="private-text",
        metadata=DocumentChunkMetadata(document_id="private-id"),
    )
    object_id = generate_uuid5(store._chunk_payload(chunk), name)
    batch.create_objects.return_value = [{
        "id": object_id,
        "result": {"errors": {"error": [{"message": "private-provider-error"}]}},
    }]
    messages = []
    handler = logger.add(messages.append, format="{message}")
    try:
        await store._query([QueryWithEmbedding(query="private-query", embedding=[0.5])])
        await store.delete(ids=["private-id"])
        await store.delete(filter=DocumentMetadataFilter(document_id="private-filter"))
        with pytest.raises(provider.WeaviateBatchWriteError) as err:
            await store._upsert({"private-id": [chunk]})
    finally:
        logger.remove(handler)
    assert err.value.failed_ids == ["private-id"]
    joined = "".join(messages)
    assert "private batch object" in joined
    for detail in (
        "private-query", "private-id", "private-filter",
        "private-delete-error", "private-provider-error", "private-text",
    ):
        assert detail not in joined
