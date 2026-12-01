import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
import urllib.error
import urllib.request

from file_system_catalog import library_broker_access as access
from file_system_catalog import content_pipeline as pipeline
from file_system_catalog.hierarchical_summary_model import LocalSummaryModel

class LibraryBookingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.root.chmod(0o700)
        self.path = self.root / "q4.json"
        self.now = 1000.
        self.record = {
            "project": access.PROJECT, "resource": access.RESOURCE,
            "booking_id": "bk_" + "a"*32, "generation": 1,
            "valid_until": 1045., "credential": "rb1_" + "b"*43,
        }

    def write(self, **changes):
        self.path.write_text(json.dumps({**self.record, **changes}))
        self.path.chmod(0o600)

    def call(self, url=access.BASE_URL + "/v1/chat/completions", data=b"{}"):
        return access.open_booked_request(urllib.request.Request(url, data=data),
                 timeout=1, credential_path=self.path, clock=lambda:self.now)

    def test_exact_identity_header_and_body(self):
        self.write()
        with patch.object(access, "_direct_opener") as opener:
            opener.return_value.open.return_value = Mock()
            self.call()
            req = opener.return_value.open.call_args.args[0]
            self.assertEqual(req.get_header("Authorization"), "Bearer " + self.record["credential"])
            self.assertEqual(req.data, b"{}")

    def test_wrong_project_stale_and_wrong_route_refused(self):
        for changes in ({"project":"other"}, {"resource":"thor/resident-qwen-coder"},
                        {"valid_until":999}, {"generation":0}, {"valid_until":2000}):
            self.write(**changes)
            with patch.object(access, "_direct_opener") as opener:
                with self.assertRaises(access.LibraryBrokerError): self.call()
                opener.assert_not_called()
        self.write()
        for url in ("http://10.8.0.7:14833/v1/chat/completions",
                    access.BASE_URL + "/v1/chat/completions?x=1",
                    "http://other-host/v1/chat/completions"):
            with self.assertRaises(access.LibraryBrokerError): self.call(url)

    def test_missing_or_symlink_credential_fails_closed(self):
        with patch.object(access, "_direct_opener") as opener:
            with self.assertRaises(access.LibraryBrokerError): self.call()
            self.path.symlink_to("/dev/null")
            with self.assertRaises(access.LibraryBrokerError): self.call()
            opener.assert_not_called()

    def test_no_retry_of_uncertain_booked_request(self):
        with patch.dict(os.environ, {access.ENV:"1"}):
            with patch.object(pipeline, "open_model_request", side_effect=TimeoutError) as op:
                with self.assertRaises(access.LibraryBrokerError):
                    pipeline.request_json(access.BASE_URL + "/tokenize", {"content":"x"}, timeout=1)
                self.assertEqual(op.call_count, 1)
            with patch.object(pipeline, "open_model_request", side_effect=TimeoutError) as op:
                with self.assertRaises(access.LibraryBrokerError):
                    pipeline.stream_chat_completion_json(access.BASE_URL+"/v1/chat/completions",
                                                         {},per_token_timeout_seconds=1)
                self.assertEqual(op.call_count, 1)

    def test_other_model_and_slot_poll_rejected(self):
        with patch.dict(os.environ, {access.ENV:"1"}):
            with self.assertRaises(access.LibraryBrokerError):
                LocalSummaryModel("http://10.8.0.7:14833", model="coder")
            with self.assertRaises(ValueError):
                LocalSummaryModel(access.BASE_URL, model=access.MODEL, shared_slot_idle_seconds=8)

if __name__ == "__main__": unittest.main()
