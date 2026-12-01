"""Fixed Raspi library Q4 credential consumer; no privileged broker control.

Only the explicit production-worker opt-in uses this adapter. A missing,
expired or wrong-project permit never becomes an anonymous inference request.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import stat
import time
import urllib.error
import urllib.parse
import urllib.request

PROJECT = "owner-20261101-knowledge-library-growth-newchat"
RESOURCE = "thor/resident-qwen-q4"
BASE_URL = "http://10.8.0.7:14829"
MODEL = "qwen38-q4-default"
CREDENTIAL_PATH = Path("/run/infra-knowledge-library-broker/q4.json")
ENV = "KMD_LIBRARY_Q4_BOOKED"
REFUSAL_DIR = Path("/data/var/knowmoredirt/knowledge-library/broker-access-refusals")
PAUSED_EXIT = 75
GET_PATHS = frozenset({"/health", "/v1/health", "/v1/models", "/props"})
POST_PATHS = frozenset({"/tokenize", "/apply-template", "/v1/chat/completions"})


class LibraryBrokerError(RuntimeError):
    """The selected project booking or request cannot be verified."""


class LibraryAccessPaused(LibraryBrokerError):
    """No new inference may start until verified access is available."""


def booking_required() -> bool:
    value = os.environ.get(ENV, "")
    if value not in ("", "1"):
        raise LibraryBrokerError("invalid_library_booking_configuration")
    return value == "1"


def check_model(base_url: str, model: str) -> None:
    if booking_required() and (base_url.rstrip("/") != BASE_URL or model != MODEL):
        raise LibraryBrokerError("library_requires_exact_shared_q4_model")


def read_credential(path: Path = CREDENTIAL_PATH, *, clock=time.time) -> dict:
    try:
        # Open the private directory first; reject symlink replacement and
        # validate the file through the same directory descriptor.
        dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            d = os.fstat(dfd)
            if d.st_uid != os.geteuid() or d.st_mode & 0o077:
                raise LibraryBrokerError("library_private_credential_directory_required")
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dfd)
            with os.fdopen(fd, "rb") as f:
                s = os.fstat(f.fileno())
                if (not stat.S_ISREG(s.st_mode) or s.st_uid != os.geteuid()
                        or s.st_mode & 0o077 or s.st_nlink != 1):
                    raise LibraryBrokerError("library_private_credential_required")
                raw = f.read(16385)
            if len(raw) > 16384:
                raise LibraryBrokerError("library_credential_oversized")
            record = json.loads(raw)
        finally:
            os.close(dfd)
    except (OSError, ValueError, TypeError) as exc:
        raise LibraryBrokerError("library_credential_unavailable") from None
    if (not isinstance(record, dict)
            or record.get("project") != PROJECT
            or record.get("resource") != RESOURCE
            or not isinstance(record.get("booking_id"), str)
            or re.fullmatch(r"bk_[a-f0-9]{32}", record["booking_id"]) is None
            or type(record.get("generation")) is not int or record["generation"] <= 0
            or type(record.get("valid_until")) not in (int, float)
            or not math.isfinite(record["valid_until"])
            or not isinstance(record.get("credential"), str)
            or re.fullmatch(r"rb1_[A-Za-z0-9_-]{43}", record["credential"]) is None):
        raise LibraryBrokerError("library_credential_unverified")
    current = clock()
    if not current < record["valid_until"] <= current + 46:
        raise LibraryBrokerError("library_credential_stale")
    return record


def _refusal_path(record: dict, directory: Path) -> Path:
    # Binding comes from a strictly validated project credential; no
    # credential bytes or arbitrary user-controlled paths enter a receipt.
    if (record.get("project") != PROJECT or record.get("resource") != RESOURCE
            or not isinstance(record.get("booking_id"), str)
            or re.fullmatch(r"bk_[a-f0-9]{32}", record["booking_id"]) is None
            or type(record.get("generation")) is not int
            or not 1 <= record["generation"] <= 2**63 - 1):
        raise LibraryAccessPaused("library_refusal_binding_invalid")
    try:
        directory.mkdir(mode=0o700, exist_ok=True)
        s = directory.lstat()
        if (not stat.S_ISDIR(s.st_mode) or s.st_uid != os.geteuid()
                or s.st_mode & 0o077):
            raise LibraryAccessPaused("library_refusal_directory_unverified")
    except OSError:
        raise LibraryAccessPaused("library_refusal_directory_unavailable") from None
    return directory / (record["booking_id"] + "-" + str(record["generation"]) + ".json")


def record_refusal(record: dict, reason: str, *, directory=REFUSAL_DIR, clock=time.time):
    """Persist an immutable exact-generation refusal; never renew the grant.

    A future independent active grant has its own identity. The same grant
    cannot be used again unless the broker owner verifies recovery and
    explicitly archives this receipt. Neither token nor prompt is stored.
    """
    if reason not in ("http_401", "http_403", "observed_prior_http_403"):
        raise LibraryAccessPaused("library_refusal_reason_invalid")
    path = _refusal_path(record, directory)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        # Even a malformed existing entry must prevent further access.
        return path
    except OSError:
        raise LibraryAccessPaused("library_refusal_receipt_unverified") from None
    try:
        with os.fdopen(fd, "w") as f:
            json.dump({"project": PROJECT, "resource": RESOURCE,
                       "booking_id": record["booking_id"], "generation": record["generation"],
                       "reason": reason, "observed_at": clock()}, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        d = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(d)
        finally:
            os.close(d)
    except OSError:
        raise LibraryAccessPaused("library_refusal_receipt_unverified") from None
    return path


def require_access(path=CREDENTIAL_PATH, *, directory=REFUSAL_DIR, clock=time.time):
    try:
        record = read_credential(path, clock=clock)
    except LibraryBrokerError as exc:
        raise LibraryAccessPaused(str(exc)) from None
    marker = _refusal_path(record, directory)
    try:
        marker.lstat()
    except FileNotFoundError:
        return record
    except OSError:
        raise LibraryAccessPaused("library_refusal_receipt_unverified") from None
    raise LibraryAccessPaused("library_booking_generation_refused")


def await_access(path=CREDENTIAL_PATH, *, directory=REFUSAL_DIR, clock=time.time,
                 wait_seconds=0, monotonic=time.monotonic, sleep=time.sleep):
    """Wait only before dispatch, for a missing or expired credential."""
    if type(wait_seconds) not in (int, float) or not 0 <= wait_seconds <= 60:
        raise LibraryAccessPaused("library_access_wait_invalid")
    deadline = monotonic() + wait_seconds
    while True:
        try:
            return require_access(path, directory=directory, clock=clock)
        except LibraryAccessPaused as exc:
            remaining = deadline - monotonic()
            if (str(exc) not in ("library_credential_unavailable", "library_credential_stale")
                    or remaining <= 0):
                raise
            sleep(min(1.0, remaining))


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        raise LibraryBrokerError("library_model_redirect_refused")


def _direct_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def open_booked_request(request, *, timeout, credential_path=CREDENTIAL_PATH,
                        refusal_dir=REFUSAL_DIR, clock=time.time, wait_seconds=0):
    u = urllib.parse.urlsplit(request.full_url)
    method = request.get_method()
    allowed = GET_PATHS if method == "GET" else POST_PATHS if method == "POST" else ()
    if (u.scheme != "http" or u.netloc != "10.8.0.7:14829"
            or u.query or u.fragment or u.path not in allowed):
        raise LibraryBrokerError("library_model_route_refused")
    record = await_access(credential_path, directory=refusal_dir, clock=clock,
                          wait_seconds=wait_seconds)
    headers = {k: v for k, v in request.header_items()
               if k.lower() not in ("authorization", "proxy-authorization")}
    req = urllib.request.Request(request.full_url, data=request.data,
                                 headers=headers, method=method)
    req.add_unredirected_header("Authorization", "Bearer " + record["credential"])
    try:
        return _direct_opener().open(req, timeout=timeout)
    except urllib.error.HTTPError as error:
        if error.code not in (401, 403):
            raise
        code = error.code
        error.close()
        record_refusal(record, "http_" + str(code), directory=refusal_dir, clock=clock)
        raise LibraryAccessPaused("library_booking_generation_refused") from None


def open_model_request(request, *, timeout):
    if booking_required():
        return open_booked_request(request, timeout=timeout, wait_seconds=30)
    return urllib.request.urlopen(request, timeout=timeout)
