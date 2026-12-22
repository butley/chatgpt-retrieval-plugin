import hashlib
import hmac
import json
import os
import re
from typing import Optional
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Depends, Body, Request, UploadFile
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from loguru import logger

from models.api import (
    DeleteRequest,
    DeleteResponse,
    QueryRequest,
    QueryResponse,
    UpsertRequest,
    UpsertResponse,
)
from datastore.datastore import DataStore
from datastore.factory import get_datastore
from datastore.providers.weaviate_datastore import (
    WEAVIATE_CLASS, WeaviateBatchWriteError, WeaviateCollectionConflict,
)
from services.file import get_document_from_file
from server.owner_routing import (
    OWNER_BINDINGS_ENV, OwnerBindingsError, OwnerDatastores, _unique_json_members,
)
from server.owner_provisioning import (
    InvalidOwnerProvisioningRequest, OwnerProvisioner, OwnerProvisioningConflict,
)

from models.models import DocumentMetadata, Source

bearer_scheme = HTTPBearer()
BEARER_TOKEN = os.environ.get("BEARER_TOKEN")
OWNER_BINDINGS_FILE = os.environ.get(OWNER_BINDINGS_ENV)
if OWNER_BINDINGS_FILE is None:
    assert BEARER_TOKEN is not None

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
assert OPENAI_API_KEY is not None


def _matches_legacy_token(token: object) -> bool:
    digest = os.environ.get("RETRIEVAL_OWNER_LEGACY_TOKEN_SHA256")
    if not isinstance(token, str) or not digest:
        return False
    try:
        encoded = token.encode()
    except UnicodeEncodeError:
        return False
    return hmac.compare_digest(hashlib.sha256(encoded).hexdigest().encode(), digest.encode())


def _resolve_datastore(
    request: Request,
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
) -> DataStore:
    if credentials.scheme != "Bearer":
        raise HTTPException(status_code=401, detail="Invalid or missing token")

    if OWNER_BINDINGS_FILE is None:
        if BEARER_TOKEN is None or not hmac.compare_digest(
            credentials.credentials.encode("utf-8"), BEARER_TOKEN.encode("utf-8")
        ):
            raise HTTPException(status_code=401, detail="Invalid or missing token")
        return datastore

    binding_headers = request.headers.getlist("X-Retrieval-Binding")
    if len(binding_headers) != 1 or _matches_legacy_token(credentials.credentials):
        raise HTTPException(status_code=401, detail="Invalid credentials or binding")
    routing = getattr(app.state, "owner_datastores", None)
    if routing is None:
        raise HTTPException(status_code=503, detail="Owner routing unavailable")
    try:
        selected = routing.resolve(credentials.credentials, binding_headers[0])
    except OwnerBindingsError as err:
        raise HTTPException(status_code=503, detail="Owner routing unavailable") from err
    provisioner = getattr(app.state, "owner_provisioner", None)
    if selected is None and provisioner is not None:
        try:
            selected = provisioner.resolve(credentials.credentials, binding_headers[0])
        except Exception as err:
            _log_request_error("owner routing", err)
            raise HTTPException(status_code=503, detail="Owner routing unavailable") from None
    if selected is None:
        raise HTTPException(status_code=401, detail="Invalid or missing token")
    return selected


_SELECTORS = {
    "bindingid", "class", "classname", "collection", "collectionname",
    "installationid", "owner", "ownerid", "userid", "weaviateclass",
}


def _selector_name(key: str) -> bool:
    normalized = re.sub("[^a-z0-9]", "", key.lower())
    return any(normalized.removeprefix(prefix) in _SELECTORS for prefix in ("", "x", "xretrieval"))


def _reject_payload_selectors(payload) -> None:
    pending = [payload]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            if any(_selector_name(key) for key in value):
                raise HTTPException(status_code=400, detail="Owner and collection selectors are not accepted")
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)


async def _authorized_datastore(
    request: Request, store: DataStore = Depends(_resolve_datastore),
) -> DataStore:
    if OWNER_BINDINGS_FILE is not None:
        if any(_selector_name(key) for key in request.headers) or any(
            _selector_name(key) for key in request.query_params
        ):
            raise HTTPException(status_code=400, detail="Owner and collection selectors are not accepted")
        if request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
            form = await request.form()
            if any(_selector_name(key) for key in form):
                raise HTTPException(status_code=400, detail="Owner and collection selectors are not accepted")
        else:
            try:
                payload = await request.json()
            except (ValueError, UnicodeError):
                payload = None  # The route model handles malformed bodies.
            _reject_payload_selectors(payload)
    return store


def _log_request_error(operation: str, error: Exception) -> None:
    if OWNER_BINDINGS_FILE is not None:
        logger.error("Private retrieval {} failed ({})", operation, type(error).__name__)
    else:
        logger.error(error)


app = FastAPI()
app.mount("/.well-known", StaticFiles(directory=".well-known"), name="static")

# Create a sub-application, in order to access just the query endpoint in an OpenAPI schema, found at http://0.0.0.0:8000/sub/openapi.json when the app is running locally
sub_app = FastAPI(
    title="Retrieval Plugin API",
    description="A retrieval API for querying and filtering documents based on natural language queries and metadata",
    version="1.0.0",
    servers=[{"url": "https://your-app-url.com"}],
)
app.mount("/sub", sub_app)


@app.put("/internal/owner-bindings", include_in_schema=False)
async def provision_owner_binding(request: Request):
    provisioner = getattr(app.state, "owner_provisioner", None)
    if provisioner is None:
        raise HTTPException(status_code=404, detail="Not found")
    authorization = request.headers.getlist("Authorization")
    if len(authorization) != 1 or not provisioner.authorized(authorization[0]):
        raise HTTPException(status_code=401, detail="Invalid or missing token")
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise HTTPException(status_code=400, detail="Invalid owner provisioning request")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 2048:
            raise HTTPException(status_code=413, detail="Owner provisioning request is too large")
        body.extend(chunk)
    try:
        payload = json.loads(body, object_pairs_hook=_unique_json_members)
    except (ValueError, UnicodeError):
        raise HTTPException(status_code=400, detail="Invalid owner provisioning request") from None
    if isinstance(payload, dict) and _matches_legacy_token(payload.get("token")):
        raise HTTPException(status_code=409, detail="Owner binding conflict")
    try:
        return await run_in_threadpool(provisioner.provision, payload)
    except InvalidOwnerProvisioningRequest:
        raise HTTPException(status_code=400, detail="Invalid owner provisioning request") from None
    except (OwnerProvisioningConflict, WeaviateCollectionConflict):
        raise HTTPException(status_code=409, detail="Owner binding conflict") from None
    except Exception as error:
        _log_request_error("owner provisioning", error)
        raise HTTPException(status_code=503, detail="Owner provisioning unavailable") from None


@app.post(
    "/upsert-file",
    response_model=UpsertResponse,
)
async def upsert_file(
    file: UploadFile = File(...),
    metadata: Optional[str] = Form(None),
    store: DataStore = Depends(_authorized_datastore),
):
    if OWNER_BINDINGS_FILE is not None and metadata:
        try:
            _reject_payload_selectors(json.loads(metadata))
        except ValueError as err:
            raise HTTPException(status_code=400, detail="Invalid file metadata") from err
    try:
        metadata_obj = (
            DocumentMetadata.parse_raw(metadata)
            if metadata
            else DocumentMetadata(source=Source.file)
        )
    except:
        metadata_obj = DocumentMetadata(source=Source.file)

    if OWNER_BINDINGS_FILE is None:
        document = await get_document_from_file(file, metadata_obj)
    try:
        if OWNER_BINDINGS_FILE is not None:
            document = await get_document_from_file(file, metadata_obj, private=True)
        ids = await store.upsert([document])
        return UpsertResponse(ids=ids)
    except Exception as e:
        _log_request_error("file upsert", e)
        if OWNER_BINDINGS_FILE is not None and isinstance(e, WeaviateBatchWriteError):
            raise HTTPException(status_code=502, detail=e.as_http_detail()) from None
        detail = "Internal Service Error" if OWNER_BINDINGS_FILE is not None else f"str({e})"
        raise HTTPException(status_code=500, detail=detail) from None


@app.post(
    "/upsert",
    response_model=UpsertResponse,
)
async def upsert(
    request: UpsertRequest = Body(...),
    store: DataStore = Depends(_authorized_datastore),
):
    try:
        ids = await store.upsert(request.documents)
        return UpsertResponse(ids=ids)
    except WeaviateBatchWriteError as e:
        _log_request_error("upsert", e)
        raise HTTPException(status_code=502, detail=e.as_http_detail()) from None
    except Exception as e:
        _log_request_error("upsert", e)
        raise HTTPException(status_code=500, detail="Internal Service Error") from None


@app.post(
    "/query",
    response_model=QueryResponse,
)
async def query_main(
    request: QueryRequest = Body(...),
    store: DataStore = Depends(_authorized_datastore),
):
    try:
        results = await store.query(
            request.queries,
        )
        return QueryResponse(results=results)
    except Exception as e:
        _log_request_error("query", e)
        raise HTTPException(status_code=500, detail="Internal Service Error") from None


@sub_app.post(
    "/query",
    response_model=QueryResponse,
    # NOTE: We are describing the shape of the API endpoint input due to a current limitation in parsing arrays of objects from OpenAPI schemas. This will not be necessary in the future.
    description="Accepts search query objects array each with query and optional filter. Break down complex questions into sub-questions. Refine results by criteria, e.g. time / source, don't do this often. Split queries if ResponseTooLargeError occurs.",
)
async def query(
    request: QueryRequest = Body(...),
    store: DataStore = Depends(_authorized_datastore),
):
    try:
        results = await store.query(
            request.queries,
        )
        return QueryResponse(results=results)
    except Exception as e:
        _log_request_error("query", e)
        raise HTTPException(status_code=500, detail="Internal Service Error") from None


@app.delete(
    "/delete",
    response_model=DeleteResponse,
)
async def delete(
    request: DeleteRequest = Body(...),
    store: DataStore = Depends(_authorized_datastore),
):
    if OWNER_BINDINGS_FILE is not None:
        if request.delete_all:
            raise HTTPException(status_code=403, detail="Collection-wide deletion is not allowed")
        if request.ids is not None:
            allowed = request.filter is None and request.ids and all(
                item.strip() for item in request.ids
            )
        else:
            allowed = request.filter and any(
                value and value.strip()
                for value in (request.filter.source_id, request.filter.document_id)
            )
        if not allowed:
            raise HTTPException(status_code=400, detail="Use document IDs or a source or document ID filter")
    if not (request.ids or request.filter or request.delete_all):
        raise HTTPException(
            status_code=400,
            detail="One of ids, filter, or delete_all is required",
        )
    try:
        success = await store.delete(
            ids=request.ids,
            filter=request.filter,
            delete_all=request.delete_all,
        )
        return DeleteResponse(success=success)
    except Exception as e:
        _log_request_error("delete", e)
        raise HTTPException(status_code=500, detail="Internal Service Error") from None


@app.on_event("startup")
async def startup():
    global datastore
    reserved_classes = (WEAVIATE_CLASS,)
    previous_class = os.environ.get("RETRIEVAL_OWNER_RESERVED_CLASS")
    if previous_class:
        if not re.fullmatch(r"[A-Z][A-Za-z0-9_]*", previous_class):
            raise OwnerBindingsError("Invalid reserved owner collection")
        reserved_classes += (previous_class,)
    app.state.owner_provisioner = OwnerProvisioner.from_env(OWNER_BINDINGS_FILE, *reserved_classes)
    if OWNER_BINDINGS_FILE is not None:
        app.state.owner_datastores = await OwnerDatastores.load(OWNER_BINDINGS_FILE, *reserved_classes)
        return
    datastore = await get_datastore()


def start():
    uvicorn.run("server.main:app", host="0.0.0.0", port=8000, reload=True)
