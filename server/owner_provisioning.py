import hmac
import os
import re
import sqlite3
import stat
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from typing import Optional

from datastore.providers.weaviate_datastore import WeaviateDataStore
from server.owner_routing import (
    OwnerBindingsError, _DIGEST, _INSTALLATION, _UUID, _matches, read_owner_registry,
)


TOKEN_DIGEST_ENV = "RETRIEVAL_OWNER_PROVISION_TOKEN_SHA256"
DATABASE_ENV = "RETRIEVAL_OWNER_PROVISION_DB"
_TOKEN = re.compile(r"[A-Za-z0-9_-]{32,128}")
_KEYS = {"installationId", "ownerId", "bindingId", "token"}


class OwnerProvisioningConflict(ValueError):
    """Provisioning conflicts with an immutable binding."""


class InvalidOwnerProvisioningRequest(ValueError):
    """The authenticated caller supplied invalid provisioning parameters."""


def _digest(value: str) -> str:
    return sha256(value.encode()).hexdigest()


def _verify_private_database(path: Path) -> None:
    if not path.is_absolute():
        raise OwnerBindingsError("The owner provisioning database path must be absolute")
    parent = path.parent.stat()
    if not stat.S_ISDIR(parent.st_mode) or parent.st_uid != os.geteuid() or parent.st_mode & 0o077:
        raise OwnerBindingsError("The owner provisioning directory must be private")
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags, 0o600), "rb") as file:
        entry = os.fstat(file.fileno())
        if (not stat.S_ISREG(entry.st_mode) or entry.st_uid != os.geteuid()
            or entry.st_mode & 0o077 or entry.st_nlink != 1):
            raise OwnerBindingsError("The owner provisioning database must be private")


class OwnerProvisioner:
    def __init__(self, database: Path, digest: str, registry: str, reserved_collections: tuple[str, ...]):
        _verify_private_database(database)
        self._database = database
        self._digest = digest
        self._registry = registry
        self._reserved_collections = reserved_collections
        self._installation_id, _ = read_owner_registry(registry, *reserved_collections)
        self._stores = {}
        with closing(self._connect()) as connection, connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS provisioned_owner_bindings (
                    installation_id TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    binding_id TEXT NOT NULL UNIQUE,
                    token_digest TEXT NOT NULL UNIQUE,
                    collection TEXT NOT NULL UNIQUE,
                    ready INTEGER NOT NULL DEFAULT 0 CHECK (ready IN (0, 1)),
                    PRIMARY KEY (installation_id, owner_id)
                )
            """)

    @classmethod
    def from_env(cls, registry: Optional[str], *reserved_collections: str):
        database = os.environ.get(DATABASE_ENV)
        digest = os.environ.get(TOKEN_DIGEST_ENV)
        if database is None and digest is None:
            return None
        if not registry or not database or not _matches(_DIGEST, digest):
            raise OwnerBindingsError("Owner provisioning configuration is incomplete")
        return cls(Path(database), digest, registry, reserved_collections)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._database, timeout=2)
        connection.row_factory = sqlite3.Row
        return connection

    def authorized(self, authorization: str) -> bool:
        prefix, _, token = authorization.partition(" ")
        return (
            prefix.lower() == "bearer" and _matches(_TOKEN, token)
            and hmac.compare_digest(self._digest, _digest(token))
        )

    def provision(self, payload):
        if (not isinstance(payload, dict) or payload.keys() != _KEYS
            or not _matches(_INSTALLATION, payload["installationId"])
            or not _matches(_UUID, payload["ownerId"])
            or not _matches(_UUID, payload["bindingId"])
            or not _matches(_TOKEN, payload["token"])):
            raise InvalidOwnerProvisioningRequest("Invalid owner provisioning request")
        installation = payload["installationId"]
        owner = payload["ownerId"]
        binding = payload["bindingId"]
        digest = _digest(payload["token"])
        if installation != self._installation_id or hmac.compare_digest(self._digest, digest):
            raise OwnerProvisioningConflict("Owner provisioning scope does not match")

        # Names are derived only from stable IDs, including the installation namespace.
        collection = f"BafPrivate{_digest(installation)}User{owner.replace('-', '')}"
        configured_installation, configured = read_owner_registry(self._registry, *self._reserved_collections)
        if configured_installation != installation:
            raise OwnerBindingsError("Owner provisioning installation changed")
        if any(collection.casefold() == name.casefold() for name in self._reserved_collections) or any(
            row.owner_id == owner or row.binding_id == binding or row.token_sha256 == digest
            or row.collection.casefold() == collection.casefold() for row in configured
        ):
            raise OwnerProvisioningConflict("Owner provisioning conflicts with a configured binding")

        ready = self._claim(installation, owner, binding, digest, collection)
        store = self._store(binding, collection, create_managed=not ready)
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "UPDATE provisioned_owner_bindings SET ready = 1 WHERE binding_id = ?", (binding,)
            )
        self._stores[binding] = store
        return {"installationId": installation, "ownerId": owner, "bindingId": binding}

    def _claim(self, installation, owner, binding, digest, collection) -> bool:
        # Reserve durable identity before schema creation. The same request can recover after any interruption.
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            previous = connection.execute(
                """SELECT binding_id, token_digest, ready FROM provisioned_owner_bindings
                   WHERE installation_id = ? AND owner_id = ?""",
                (installation, owner),
            ).fetchone()
            if previous is not None:
                if previous["binding_id"] != binding or not hmac.compare_digest(previous["token_digest"], digest):
                    raise OwnerProvisioningConflict("Owner provisioning identity changed")
                return bool(previous["ready"])
            try:
                connection.execute(
                    """INSERT INTO provisioned_owner_bindings
                       (installation_id, owner_id, binding_id, token_digest, collection)
                       VALUES (?, ?, ?, ?, ?)""",
                    (installation, owner, binding, digest, collection),
                )
            except sqlite3.IntegrityError as error:
                raise OwnerProvisioningConflict("Owner provisioning binding already exists") from error
        return False

    def resolve(self, token: str, binding: str) -> Optional[WeaviateDataStore]:
        if not _matches(_UUID, binding) or not _matches(_TOKEN, token):
            return None
        with closing(self._connect()) as connection:
            row = connection.execute(
                """SELECT token_digest, collection FROM provisioned_owner_bindings
                   WHERE installation_id = ? AND binding_id = ? AND ready = 1""",
                (self._installation_id, binding),
            ).fetchone()
        if row is None or not hmac.compare_digest(row["token_digest"], _digest(token)):
            return None
        store = self._store(binding, row["collection"], create_managed=False)
        self._stores[binding] = store
        return store

    def _store(self, binding: str, collection: str, *, create_managed: bool) -> WeaviateDataStore:
        cached = self._stores.get(binding)
        if cached is not None:
            return cached
        return WeaviateDataStore(
            collection_name=collection, managed_binding_id=binding, create_managed=create_managed,
        )
