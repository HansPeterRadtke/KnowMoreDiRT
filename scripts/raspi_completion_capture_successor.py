#!/usr/bin/env python3
"""Wait for an exact finite predecessor, then enter the admitted collector.

This is an entry point for its own normal preemptible managed job, not a
broker scheduler, grant request, cancellation or process-adoption mechanism.
It does not read the journal until the previous collector is proven terminal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import threading
import time

from raspi_completion_capture_spool import Spool, _private_file_sha, _spool_lock, emit, MAX_PAGES
from file_system_catalog import completion_journal_archive as archive

BROKER = '/data/bin/resource-broker-pool'
FIELDS = {'predecessor', 'predecessor_end_at', 'predecessor_log',
          'anchor_sequence', 'anchor_sha256', 'cursor_file', 'seed_archive',
          'seed_sha256', 'prefix', 'poll_seconds', 'window_seconds'}
IDENTITY = ('id', 'booking_id', 'request_key', 'template_id', 'generation')
SHA = re.compile(r'[0-9a-f]{64}\Z')
JOB = re.compile(r'job_[0-9a-f]{24}\Z')
BOOKING = re.compile(r'bk_[0-9a-f]{32}\Z')


def read_private(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as f:
        st = os.fstat(f.fileno())
        if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid()
                or stat.S_IMODE(st.st_mode) != 0o600 or not 1 <= st.st_size <= limit):
            raise ValueError('unsafe successor evidence file')
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError('oversized successor evidence file')
    return data


def checked_config(c):
    if not isinstance(c, dict) or set(c) != FIELDS:
        raise ValueError('invalid successor configuration fields')
    p = c['predecessor']
    if (not isinstance(p, dict) or set(p) != set(IDENTITY)
            or not isinstance(p['id'], str) or not JOB.fullmatch(p['id'])
            or not isinstance(p['booking_id'], str) or not BOOKING.fullmatch(p['booking_id'])
            or type(p['generation']) is not int or p['generation'] < 1
            or any(not isinstance(p[k], str) or not 1 <= len(p[k]) <= 128 for k in ('request_key','template_id'))):
        raise ValueError('invalid exact predecessor identity')
    if (type(c['predecessor_end_at']) not in (int,float)
            or not math.isfinite(c['predecessor_end_at']) or c['predecessor_end_at'] <= 0
            or type(c['anchor_sequence']) is not int or not 1 <= c['anchor_sequence'] <= MAX_PAGES
            or any(not isinstance(c[k],str) or not SHA.fullmatch(c[k]) for k in ('anchor_sha256','seed_sha256'))
            or type(c['poll_seconds']) is not int or not 10 <= c['poll_seconds'] <= 300
            or type(c['window_seconds']) is not int or not 1 <= c['window_seconds'] <= 21600):
        raise ValueError('invalid successor limits')
    for k in ('predecessor_log','cursor_file','seed_archive'):
        if not isinstance(c[k],str) or not Path(c[k]).is_absolute() or '..' in Path(c[k]).parts:
            raise ValueError('require exact absolute successor paths')
    return c


def broker_status(op, args):
    raw = subprocess.check_output([BROKER,'--project',archive.PROJECT,op],
              input=json.dumps(args).encode(),timeout=20)
    if len(raw)>262144:
        raise ValueError('oversized predecessor status')
    out=json.loads(raw)
    if not isinstance(out,dict) or out.get('ok') is False:
        raise ValueError('predecessor status refused or unverified')
    return out


def predecessor_state(c, rpc):
    expected=c['predecessor']
    j=rpc('job_status',{'job_id':expected['id']})
    b=rpc('get',{'booking_id':expected['booking_id']})
    if (any(j.get(k)!=expected[k] for k in IDENTITY)
            or b.get('id')!=expected['booking_id'] or b.get('end_at')!=c['predecessor_end_at']):
        raise ValueError('predecessor identity or finite boundary changed')
    if j.get('state')=='finished' and j.get('desired') in (0,False):
        return True
    if j.get('state') not in ('queued','starting','running','stopping','suspended','draining'):
        raise ValueError('unverified predecessor lifecycle state')
    return False


def any_native_collector():
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            if proc.stat().st_uid!=os.getuid():
                continue
            args=(proc/'cmdline').read_bytes().split(b'\x00')
            if any(a.endswith(b'/raspi_completion_capture_spool.py') for a in args):
                return True
        except (FileNotFoundError,ProcessLookupError):
            continue
    return False


def terminal_anchor(c, s):
    if _private_file_sha(s.name(c['anchor_sequence']))!=c['anchor_sha256']:
        raise ValueError('previous independently pinned archive changed')
    rows=read_private(Path(c['predecessor_log']),2*1024*1024).splitlines()
    z=json.loads(rows[-1])
    seq=z.get('sequence')
    if (z.get('event')!='completion_spool_stopped' or type(seq) is not int
            or not c['anchor_sequence']<=seq<=MAX_PAGES
            or not isinstance(z.get('archive_sha256'),str) or not SHA.fullmatch(z['archive_sha256'])):
        raise ValueError('no exact graceful terminal archive receipt')
    path=s.name(seq)
    if _private_file_sha(path)!=z['archive_sha256']:
        raise ValueError('terminal archive digest mismatch')
    records,_=archive.inspect_archive(path,expected_sha256=z['archive_sha256'])
    if records[-1].cursor!=z.get('watermark_cursor'):
        raise ValueError('terminal archive cursor mismatch')
    # Revalidate existing complete chain under the same epoch lock, including
    # a later successor prefix extension after a durable preemption/restart.
    with _spool_lock(s.root,s.prefix):
        s.restore()
        if s.sequence<seq:
            raise ValueError('terminal anchor outside restored chain')
    return {'sequence':seq,'archive_sha256':z['archive_sha256'],
            'watermark_cursor':z['watermark_cursor']}


def wait_for_predecessor(c,s,stop,*,rpc=broker_status,native=any_native_collector,
                         verify=terminal_anchor,clock=time.time):
    last=None
    while not stop.is_set():
        terminal=predecessor_state(c,rpc)
        if terminal:
            if native():
                raise ValueError('terminal predecessor but a native collector still exists')
            anchor=verify(c,s)
            if stop.is_set():
                return None
            if not predecessor_state(c,rpc):
                raise ValueError('predecessor terminal identity changed')
            emit({'event':'completion_successor_predecessor_verified',**anchor})
            return anchor
        now=clock()
        if now>c['predecessor_end_at']+900:
            raise ValueError('predecessor terminal reconciliation deadline exceeded')
        if last is None or now-last>=300:
            emit({'event':'completion_successor_waiting','predecessor_job':c['predecessor']['id'],
                  'predecessor_end_at':c['predecessor_end_at'],'capture_started':False})
            last=now
        stop.wait(c['poll_seconds'])
    return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args()
    c=checked_config(json.loads(read_private(args.config,32768)))
    s=Spool(cursor_file=c['cursor_file'],seed_archive=c['seed_archive'],
            seed_sha256=c['seed_sha256'],prefix=c['prefix'])
    stop=threading.Event()
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,lambda *_:stop.set())
    anchor=wait_for_predecessor(c,s,stop)
    if anchor is None or stop.is_set():
        emit({'event':'completion_successor_stopped_before_launch'})
        return
    # Fixed local collector only, same admitted job/cgroup. Its own exclusive
    # lock and current chain validation remain the final launch fences.
    script=str(Path(__file__).resolve().with_name('raspi_completion_capture_spool.py'))
    argv=[sys.executable,'-B',script,'--cursor-file',c['cursor_file'],
          '--seed-archive',c['seed_archive'],'--seed-sha256',c['seed_sha256'],
          '--prefix',c['prefix'],'--poll-seconds',str(c['poll_seconds']),
          '--duration-seconds',str(c['window_seconds']),'--continuous']
    os.execv(sys.executable,argv)


if __name__=='__main__':
    main()
