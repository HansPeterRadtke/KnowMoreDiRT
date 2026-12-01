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
                 timeout=1, credential_path=self.path, refusal_dir=self.root/"refusals",
                 clock=lambda:self.now)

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

    def test_explicit_refusal_persists_across_clients_and_credential_refresh(self):
        self.write()
        with patch.object(access, "_direct_opener") as opener:
            opener.return_value.open.side_effect=urllib.error.HTTPError(
                access.BASE_URL+"/v1/chat/completions",403,"refused",{},None)
            with self.assertRaises(access.LibraryAccessPaused):
                self.call()
            self.assertEqual(opener.return_value.open.call_count,1)
        markers=list((self.root/"refusals").glob("*.json"))
        self.assertEqual(len(markers),1)
        marker=json.loads(markers[0].read_text())
        self.assertEqual(marker["booking_id"],self.record["booking_id"])
        self.assertEqual(marker["generation"],1)
        self.assertEqual(marker["reason"],"http_403")
        self.assertNotIn("credential",marker)
        self.write(credential="rb1_"+"c"*43, valid_until=1044)
        with patch.object(access, "_direct_opener") as opener:
            with self.assertRaisesRegex(access.LibraryAccessPaused,"generation_refused"):
                self.call()
            opener.assert_not_called()
        # A distinct legitimately issued, current generation has its own identity.
        self.write(generation=2)
        with patch.object(access, "_direct_opener") as opener:
            self.call()
            opener.assert_called_once()

    def test_unavailable_credential_waits_only_before_dispatch(self):
        ticks=[0.0]
        def wait(seconds):
            ticks[0]+=seconds
            self.write()
        got=access.await_access(self.path,directory=self.root/"refusals",
                               clock=lambda:self.now,wait_seconds=5,
                               monotonic=lambda:ticks[0],sleep=wait)
        self.assertEqual(ticks[0],1.0)
        self.assertEqual(got["booking_id"],self.record["booking_id"])
        access.record_refusal(got,"http_403",directory=self.root/"refusals",clock=lambda:self.now)
        with self.assertRaises(access.LibraryAccessPaused):
            access.await_access(self.path,directory=self.root/"refusals",
                                clock=lambda:self.now,wait_seconds=5,
                                monotonic=lambda:ticks[0],sleep=lambda _:self.fail("refusal must not wait/retry"))

    def test_malformed_refusal_entry_is_fail_closed(self):
        self.write()
        d=self.root/"refusals";d.mkdir(mode=0o700)
        marker=d/(self.record["booking_id"]+"-1.json")
        marker.symlink_to("/dev/null")
        with patch.object(access,"_direct_opener") as opener:
            with self.assertRaises(access.LibraryAccessPaused):
                self.call()
            opener.assert_not_called()

    def test_other_model_and_slot_poll_rejected(self):
        with patch.dict(os.environ, {access.ENV:"1"}):
            with self.assertRaises(access.LibraryBrokerError):
                LocalSummaryModel("http://10.8.0.7:14833", model="coder")
            with self.assertRaises(ValueError):
                LocalSummaryModel(access.BASE_URL, model=access.MODEL, shared_slot_idle_seconds=8)

if __name__ == "__main__": unittest.main()
