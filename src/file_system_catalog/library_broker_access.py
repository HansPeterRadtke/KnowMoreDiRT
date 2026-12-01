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
import urllib.parse
import urllib.request

PROJECT = "owner-20261101-knowledge-library-growth-newchat"
RESOURCE = "thor/resident-qwen-q4"
BASE_URL = "http://10.8.0.7:14829"
MODEL = "qwen38-q4-default"
CREDENTIAL_PATH = Path("/run/infra-knowledge-library-broker/q4.json")
ENV = "KMD_LIBRARY_Q4_BOOKED"
GET_PATHS = frozenset({"/health", "/v1/health", "/v1/models", "/props"})
POST_PATHS = frozenset({"/tokenize", "/apply-template", "/v1/chat/completions"})


class LibraryBrokerError(RuntimeError):
    """The selected project booking or request cannot be verified."""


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
            or not clock() < record["valid_until"] <= clock() + 46
            or not isinstance(record.get("credential"), str)
            or re.fullmatch(r"rb1_[A-Za-z0-9_-]{43}", record["credential"]) is None):
        raise LibraryBrokerError("library_credential_unverified")
    return record


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        raise LibraryBrokerError("library_model_redirect_refused")


def _direct_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def open_booked_request(request, *, timeout, credential_path=CREDENTIAL_PATH, clock=time.time):
    u = urllib.parse.urlsplit(request.full_url)
    method = request.get_method()
    allowed = GET_PATHS if method == "GET" else POST_PATHS if method == "POST" else ()
    if (u.scheme != "http" or u.netloc != "10.8.0.7:14829"
            or u.query or u.fragment or u.path not in allowed):
        raise LibraryBrokerError("library_model_route_refused")
    record = read_credential(credential_path, clock=clock)
    headers = {k: v for k, v in request.header_items()
               if k.lower() not in ("authorization", "proxy-authorization")}
    req = urllib.request.Request(request.full_url, data=request.data,
                                 headers=headers, method=method)
    req.add_unredirected_header("Authorization", "Bearer " + record["credential"])
    return _direct_opener().open(req, timeout=timeout)


def open_model_request(request, *, timeout):
    if booking_required():
        return open_booked_request(request, timeout=timeout)
    return urllib.request.urlopen(request, timeout=timeout)
