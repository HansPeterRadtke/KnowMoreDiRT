"""Real SQLite lock, read-only bounds and deterministic close acceptance."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import threading
import time
import unittest

from scripts.raspi_source_verified_summary_discovery import (
    SOURCE_MAP_READER_WAIT_SECONDS,NATIVE_READER_WAIT_SECONDS,
    open_query_only_original_database,
)


class OriginalSummaryDiscoveryQueryOnlyConnectionTest(unittest.TestCase):
    def setUp(self):
        self.folder=TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.db=Path(self.folder.name)/'canonical.sqlite3'
        with sqlite3.connect(self.db) as con:
            con.execute('CREATE TABLE originals (id INTEGER PRIMARY KEY, text TEXT)')
            con.execute('INSERT INTO originals(text) VALUES (?)',('publisher version 2026',))

    def test_real_writer_held_exclusive_longer_than_old_default_reader_wait(self):
        self.assertEqual(20.0,SOURCE_MAP_READER_WAIT_SECONDS)
        self.assertEqual(120.0,NATIVE_READER_WAIT_SECONDS)
        writer=sqlite3.connect(self.db,check_same_thread=False,timeout=2)
        worker=None
        try:
            writer.execute('BEGIN EXCLUSIVE')
            def release():
                time.sleep(6.1)  # More than the historical default five seconds.
                writer.commit()
            worker=threading.Thread(target=release,daemon=True)
            worker.start()
            started=time.monotonic()
            with closing(open_query_only_original_database(self.db,wait_seconds=10)) as reader:
                self.assertEqual([('publisher version 2026',)],
                                 reader.execute('SELECT text FROM originals').fetchall())
                self.assertEqual(1,reader.execute('PRAGMA query_only').fetchone()[0])
            elapsed=time.monotonic()-started
            self.assertGreater(elapsed,5.1)
            self.assertLess(elapsed,10.5)
            self.assertEqual(0,writer.execute('SELECT COUNT(*) FROM originals WHERE text=?',('forged',)).fetchone()[0])
        finally:
            if worker:worker.join(timeout=10)
            writer.close()

    def test_genuine_unending_writer_lock_fails_closed_at_small_test_wait(self):
        with sqlite3.connect(self.db) as writer:
            writer.execute('BEGIN EXCLUSIVE')
            started=time.monotonic()
            with self.assertRaises(sqlite3.OperationalError):
                with closing(open_query_only_original_database(self.db,wait_seconds=1)) as reader:
                    reader.execute('SELECT COUNT(*) FROM originals').fetchone()
            self.assertGreaterEqual(time.monotonic()-started,0.8)
        with closing(open_query_only_original_database(self.db,wait_seconds=1)) as reader:
            self.assertEqual(1,reader.execute('SELECT COUNT(*) FROM originals').fetchone()[0])

    def test_reader_is_query_only_and_close_does_not_modify_database(self):
        before=self.db.read_bytes()
        with closing(open_query_only_original_database(self.db,wait_seconds=1)) as reader:
            self.assertEqual(1,reader.execute('PRAGMA query_only').fetchone()[0])
            with self.assertRaises(sqlite3.OperationalError):
                reader.execute("INSERT INTO originals(text) VALUES ('unauthorized write')")
        self.assertEqual(before,self.db.read_bytes())

    def test_malformed_path_and_wait_rejected_without_side_effects(self):
        for wait in (0,0.9,121,float('nan'),float('inf'),True,'20'):
            with self.subTest(wait=wait),self.assertRaises(ValueError):
                open_query_only_original_database(self.db,wait_seconds=wait)
        link=self.db.with_name('symlink.db');link.symlink_to(self.db)
        with self.assertRaisesRegex(ValueError,'symlink'):
            open_query_only_original_database(link,wait_seconds=2)
        with self.assertRaises(ValueError):
            open_query_only_original_database(self.db.with_name('absent.sqlite3'),wait_seconds=2)


if __name__=='__main__':unittest.main()
