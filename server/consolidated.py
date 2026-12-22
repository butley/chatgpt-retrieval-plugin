"""Run the legacy and owner retrieval listeners in the same container."""

import hashlib
import hmac
import os
import signal
import subprocess
import sys
import time
from typing import Mapping


_OWNER_PREFIX = "RETRIEVAL_OWNER_"
_SHUTDOWN_TIMEOUT = 12.0


def _port(value: str) -> int:
    if not value.isascii() or not value.isdecimal() or len(value) > 5:
        raise ValueError("Retrieval listener ports must be numbers between 1 and 65535")
    port = int(value)
    if not 1 <= port <= 65535:
        raise ValueError("Retrieval listener ports must be numbers between 1 and 65535")
    return port


def _worker_configs(env: Mapping[str, str]):
    legacy_port = _port(env.get("PORT", "9982"))
    owner_port = _port(env.get("RETRIEVAL_OWNER_PORT", "9983"))
    if legacy_port == owner_port:
        raise ValueError("Legacy and owner retrieval require separate ports")
    if env.get("DATASTORE") != "weaviate" or not env.get("OPENAI_API_KEY"):
        raise ValueError("Consolidated retrieval requires Weaviate and an embedding credential")
    if not env.get("BEARER_TOKEN") or not env.get("RETRIEVAL_OWNER_BINDINGS_FILE"):
        raise ValueError("Consolidated retrieval requires the legacy token and the owner bindings file")

    legacy_digest = hashlib.sha256(env["BEARER_TOKEN"].encode()).hexdigest()
    provision_digest = env.get("RETRIEVAL_OWNER_PROVISION_TOKEN_SHA256", "")
    if hmac.compare_digest(legacy_digest.encode(), provision_digest.encode()):
        raise ValueError("The provisioning credential must be separate from the legacy token")

    legacy = {key: value for key, value in env.items() if not key.startswith(_OWNER_PREFIX)}
    owner = {key: value for key, value in env.items() if key != "BEARER_TOKEN"}
    owner["RETRIEVAL_OWNER_LEGACY_TOKEN_SHA256"] = legacy_digest
    return ((legacy_port, legacy), (owner_port, owner))


def _start_worker(port: int, env: Mapping[str, str]):
    return subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "server.main:app", "--host", "0.0.0.0",
            "--port", str(port), "--workers", "1",
        ],
        env=env,
    )


def _shutdown(workers):
    for worker in workers:
        if worker.poll() is None:
            worker.terminate()
    deadline = time.monotonic() + _SHUTDOWN_TIMEOUT
    for worker in workers:
        try:
            worker.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()


def main() -> int:
    try:
        configurations = _worker_configs(os.environ)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1

    stopped = False

    def request_shutdown(*_):
        nonlocal stopped
        stopped = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, request_shutdown)

    workers = []
    try:
        for port, env in configurations:
            if stopped:
                break
            workers.append(_start_worker(port, env))
        while not stopped:
            if any(worker.poll() is not None for worker in workers):
                print("A retrieval listener exited. Shutting down both listeners.", file=sys.stderr)
                return 1
            time.sleep(0.2)
        return 0
    finally:
        _shutdown(workers)


if __name__ == "__main__":
    raise SystemExit(main())
