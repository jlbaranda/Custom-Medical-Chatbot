"""Best-effort, numeric-only snapshot of a provider daily-token rejection.

Not a quota API. Never infer a daily reset from a retry delay, and never
store prompts, raw error bodies, API keys or provider headers.
"""
from contextlib import closing
import hashlib
import math
from pathlib import Path
import sqlite3
import time


class ProviderDailyUsage:
    def __init__(self, path, scope, *, clock=None):
        self.path = Path(path)
        self.scope = scope
        self.clock = clock or time.time
        self.latest = None

    @classmethod
    def for_key(cls, path, key, model):
        # Separate observations for different credentials/models. Only a one-way
        # fingerprint stays in the local database; never return it to callers.
        scope = hashlib.sha256((key + '\0' + model).encode()).hexdigest()
        return cls(path, scope)

    def record(self, details):
        if (details.get('http_status') != 429 or
                details.get('quota') != 'tokens_per_day'):
            return
        limit, used, requested = (details.get('provider_'+k) for k in ('limit','used','requested'))
        if not (type(limit) is int and 0 < limit <= 10**12 and
                type(used) is int and 0 <= used <= 10**12):
            return
        if type(requested) is not int or not 0 <= requested <= 10**12:
            requested = None
        delay = details.get('retry_after_seconds')
        if type(delay) not in (int,float) or not math.isfinite(delay) or not 0 <= delay <= 31*86400:
            delay = None
        now = self.clock()
        self.latest = (now, limit, used, requested, now+delay if delay is not None else None)
        try:
            self.path.parent.mkdir(parents=True,exist_ok=True)
            with closing(sqlite3.connect(self.path,timeout=1)) as con, con:
                con.execute('CREATE TABLE IF NOT EXISTS observations (scope TEXT PRIMARY KEY, observed REAL, cap INTEGER, used INTEGER, requested INTEGER, retry_at REAL)')
                con.execute('INSERT INTO observations VALUES (?,?,?,?,?,?) ON CONFLICT(scope) DO UPDATE SET observed=excluded.observed,cap=excluded.cap,used=excluded.used,requested=excluded.requested,retry_at=excluded.retry_at WHERE excluded.observed>=observations.observed',(self.scope,*self.latest))
        except (OSError,sqlite3.Error):
            pass  # Telemetry must not break medical responses.

    def status(self):
        row = self.latest
        try:
            if self.path.exists():
                with closing(sqlite3.connect(self.path.resolve().as_uri()+'?mode=ro',uri=True,timeout=1)) as con:
                    saved = con.execute('SELECT observed,cap,used,requested,retry_at FROM observations WHERE scope=?',(self.scope,)).fetchone()
                if saved and (row is None or saved[0]>=row[0]): row=saved
        except (OSError,sqlite3.Error,TypeError,ValueError):
            pass
        if row is None: return None
        try:
            observed, limit, used, requested, retry_at = row
            now = self.clock()
            if not (math.isfinite(observed) and 0<=observed<=now and type(limit) is int and 0<limit<=10**12 and type(used) is int and 0<=used<=10**12): return None
            if retry_at is not None and (not math.isfinite(retry_at) or not 0<=retry_at-observed<=31*86400): retry_at=None
            remaining = max(0,math.ceil(retry_at-now)) if retry_at is not None else None
            return {'limit':limit,'used':used,'requested':requested,'observed_at':int(observed),
                    'retry_after_seconds':remaining,'stale':not bool(remaining)}
        except (TypeError,ValueError,OverflowError):
            return None
