import hashlib
import hmac
import json
import os
import re
import stat
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from datastore.datastore import DataStore
from datastore.factory import get_datastore


OWNER_BINDINGS_ENV = "RETRIEVAL_OWNER_BINDINGS_FILE"
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
_INSTALLATION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_COLLECTION = re.compile(r"[A-Z][A-Za-z0-9_]*")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_MAX_REGISTRY_BYTES = 1 << 20


class OwnerBindingsError(ValueError):
    """The operator's registry cannot be used."""


@dataclass(frozen=True)
class OwnerBinding:
    installation_id: str
    owner_id: str
    binding_id: str
    collection: str
    token_sha256: str = field(repr=False)
    enabled: bool

    @property
    def store_key(self) -> Tuple[str, str, str, str]:
        return self.installation_id, self.owner_id, self.binding_id, self.collection


def _unique_json_members(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise OwnerBindingsError("Duplicate member in owner bindings JSON")
        result[key] = value
    return result


def _read_registry(path: str):
    # Only open operator-controlled regular files. In particular, do not follow
    # a registry path that has been replaced with a link.
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as file:
            entry = os.fstat(file.fileno())
            if (
                not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1
                or entry.st_mode & 0o077 or entry.st_uid != os.geteuid()
            ):
                raise OwnerBindingsError("Owner bindings must be in a private regular file owned by the service")
            if entry.st_size > _MAX_REGISTRY_BYTES:
                raise OwnerBindingsError("Owner bindings file exceeds 1 MiB")
            contents = file.read(_MAX_REGISTRY_BYTES + 1)
            if len(contents) > _MAX_REGISTRY_BYTES:
                raise OwnerBindingsError("Owner bindings file exceeds 1 MiB")
            return json.loads(contents, object_pairs_hook=_unique_json_members)
    except (OSError, UnicodeError, json.JSONDecodeError) as err:
        raise OwnerBindingsError("Owner bindings file is unreadable or malformed") from err


def _matches(pattern: re.Pattern, value) -> bool:
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def read_owner_registry(path: str, *reserved_collections: str) -> Tuple[str, List[OwnerBinding]]:
    registry = _read_registry(path)
    if not isinstance(registry, dict) or registry.keys() != {"installation_id", "bindings"}:
        raise OwnerBindingsError("Invalid owner bindings registry shape")
    installation_id = registry["installation_id"]
    if not _matches(_INSTALLATION, installation_id) or not isinstance(registry["bindings"], list):
        raise OwnerBindingsError("Invalid installation or bindings")

    bindings = []
    used = set()
    reserved = {"openaidocument", *(name.casefold() for name in reserved_collections)}
    for row in registry["bindings"]:
        if not isinstance(row, dict) or row.keys() != {
            "owner_id", "binding_id", "collection", "token_sha256", "enabled",
        }:
            raise OwnerBindingsError("Invalid owner binding shape")
        if (
            not _matches(_UUID, row["owner_id"])
            or not _matches(_UUID, row["binding_id"])
            or not _matches(_COLLECTION, row["collection"])
            or not _matches(_DIGEST, row["token_sha256"])
            or not isinstance(row["enabled"], bool)
        ):
            raise OwnerBindingsError("Invalid owner binding value")
        if row["collection"].casefold() in reserved:
            raise OwnerBindingsError("A private binding selects a reserved collection")
        for key in ("owner_id", "binding_id", "collection", "token_sha256"):
            scoped_value = (key, row[key].casefold())
            if scoped_value in used:
                raise OwnerBindingsError(f"Duplicate {key} in owner bindings")
            used.add(scoped_value)
        suffix = "User" + row["owner_id"].replace("-", "")
        if not row["collection"].endswith(suffix) or row["collection"] == suffix:
            raise OwnerBindingsError("Collection name does not match its owner ID")
        bindings.append(OwnerBinding(installation_id=installation_id, **row))
    return installation_id, bindings


class OwnerDatastores:
    def __init__(
        self,
        path: str,
        reserved_collections: Tuple[str, ...],
        stores: Dict[Tuple[str, str, str, str], DataStore],
    ):
        self._path = path
        self._reserved_collections = reserved_collections
        self._stores = stores

    @classmethod
    async def load(cls, path: str, *reserved_collections: str):
        if os.environ.get("DATASTORE") != "weaviate":
            raise OwnerBindingsError("Owner routing requires the Weaviate datastore")
        stores = {}
        _, bindings = read_owner_registry(path, *reserved_collections)
        for binding in bindings:
            if binding.enabled:
                stores[binding.store_key] = await get_datastore(collection_name=binding.collection)
        return cls(path, reserved_collections, stores)

    def resolve(self, token: str, binding_assertion: str) -> Optional[DataStore]:
        # Revocation and rotation take effect on the next request. New or
        # remapped bindings cannot use a provider that startup did not validate.
        token_digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
        _, bindings = read_owner_registry(self._path, *self._reserved_collections)
        for binding in bindings:
            if binding.enabled and hmac.compare_digest(binding.token_sha256, token_digest):
                if binding.binding_id != binding_assertion:
                    return None
                return self._stores.get(binding.store_key)
        return None
