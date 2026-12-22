from unittest.mock import Mock

import pytest

from datastore.providers import weaviate_datastore as provider


@pytest.fixture
def store(monkeypatch):
    client = Mock()
    client.schema.contains.return_value = True
    client.schema.get.return_value = provider.SCHEMA
    monkeypatch.setattr(provider, "Client", Mock(return_value=client))
    store = provider.WeaviateDataStore()
    client.schema.reset_mock()
    return store


@pytest.mark.asyncio
async def test_clear_only_configured_collection(store):
    delete = store.client.batch.delete_objects
    delete.side_effect = [
        {"results": {"matches": 3, "successful": 2, "failed": 0}},
        {"results": {"matches": 1, "successful": 1, "failed": 0}},
        {"results": {"matches": 0, "successful": 0, "failed": 0}},
    ]

    assert await store.delete(delete_all=True)
    assert delete.call_count == 2
    assert await store.delete(delete_all=True)
    assert delete.call_count == 3
    for call in delete.call_args_list:
        assert call.kwargs["class_name"] == store.collection_name
    assert not store.client.schema.mock_calls


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [0, 1])
async def test_clear_does_not_silently_accept_incomplete_deletes(store, failed):
    store.client.batch.delete_objects.return_value = {
        "results": {"matches": 1, "successful": 0, "failed": failed}
    }
    with pytest.raises(RuntimeError):
        await store.delete(delete_all=True)
    assert not store.client.schema.mock_calls
