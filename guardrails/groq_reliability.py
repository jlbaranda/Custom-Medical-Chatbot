"""Provider-only controls. Never store prompts, responses, credentials or raw headers."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = 'https://api.groq.com/openai/v1'


def env_int(name, default, maximum):
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError:
        raise ValueError(f'{name} must be an integer') from None
    if not 0 <= value <= maximum:
        raise ValueError(f'{name} must be between 0 and {maximum}')
    return value


def nonnegative(value):
    if type(value) is int and 0 <= value <= 10**12:
        return value
    if isinstance(value, str) and re.fullmatch(r'[0-9]{1,12}', value):
        return int(value)
    return None


def seconds(value):
    """Accept seconds or Groq's documented duration e.g. 59m2.4s."""
    if value is None:
        return None
    s = str(value).strip().lower()
    if len(s) > 80:
        return None
    try:
        n = float(s)
        return n if math.isfinite(n) and 0 <= n <= 31*86400 else None
    except ValueError:
        pass
    if re.fullmatch(r'(?:\d+(?:\.\d+)?[dhms])+', s):
        n = sum(float(a)*{'d':86400,'h':3600,'m':60,'s':1}[b]
                for a,b in re.findall(r'(\d+(?:\.\d+)?)([dhms])', s))
        return n if n <= 31*86400 else None
    return None


def safe_headers(headers):
    h = {str(k).lower(): v for k,v in (headers or {}).items()}
    result = {}
    for suffix, key in [('limit-requests','rpd_limit'), ('remaining-requests','rpd_remaining'),
                        ('limit-tokens','tpm_limit'), ('remaining-tokens','tpm_remaining')]:
        n = nonnegative(h.get('x-ratelimit-'+suffix))
        if n is not None: result[key] = n
    for suffix,key in [('requests','rpd_reset_seconds'),('tokens','tpm_reset_seconds')]:
        n = seconds(h.get('x-ratelimit-reset-'+suffix))
        if n is not None: result[key] = n
    retry = seconds(h.get('retry-after'))
    if retry is None and h.get('retry-after'):
        try:
            date = parsedate_to_datetime(str(h['retry-after']))
            retry = max(0., (date-datetime.now(timezone.utc)).total_seconds())
            if retry > 31*86400: retry = None
        except (ValueError, TypeError, OverflowError):
            pass
    if retry is not None: result['retry_after_seconds'] = retry
    return result


def _quota_text(body):
    # Provider text is used only for matching fixed fields, never persisted.
    if isinstance(body, dict):
        err = body.get('error', body)
        if isinstance(err, dict):
            text = ' '.join(str(err.get(k,''))[:4000] for k in ('message','code','type')).lower()
        else: text = ''
    else: text = str(body)[:4000].lower() if isinstance(body,str) else ''
    return text


def quota_kind(body, headers):
    """Only fixed enum values leave this function."""
    text = _quota_text(body)
    for pattern, kind in [(r'\btpd\b|tokens?[_ -]+per[_ -]+day', 'tokens_per_day'),
                          (r'\brpd\b|requests?[_ -]+per[_ -]+day', 'requests_per_day'),
                          (r'\bitpm\b|\botpm\b|\btpm\b|tokens?[_ -]+per[_ -]+minute', 'tokens_per_minute'),
                          (r'\brpm\b|requests?[_ -]+per[_ -]+minute', 'requests_per_minute')]:
        if re.search(pattern,text): return kind
    if headers.get('rpd_remaining') == 0: return 'requests_per_day'
    return 'unknown'


class GroqProviderError(RuntimeError):
    """Safe to show in CLI/GUI; metadata is built only from allowlisted values."""
    def __init__(self, category, message, *, status=None, quota=None, headers=None):
        super().__init__(message)
        self.category = category
        self.details = {'category': category}
        if status is not None: self.details['http_status'] = status
        if quota is not None: self.details['quota'] = quota
        if headers: self.details.update(headers)


def status_error(status, headers, body):
    h = safe_headers(headers)
    if status == 429:
        kind = quota_kind(body,h)
        text = _quota_text(body)
        for field in ('limit','used','requested'):
            match = re.search(r'\b'+field+r'\s*[:=]?\s*([0-9][0-9,]{0,14})\b',text)
            n = nonnegative(match[1].replace(',','')) if match else None
            if n is not None: h['provider_'+field] = n
        retry = h.get('retry_after_seconds')
        msg = f'Groq free-tier limit or provider quota reached (HTTP 429; {kind}).'
        if retry is not None: msg += f' Retry after {math.ceil(retry)} seconds.'
        else: msg += ' Check account limits before retrying.'
        return GroqProviderError('groq_rate_limit',msg,status=status,quota=kind,headers=h)
    if status == 401: cat,msg='groq_auth','Groq rejected the API key (HTTP 401). Check GROQ_API_KEY.'
    elif status == 403:
        cat,msg='groq_access','Groq access denied (HTTP 403). Check provider access or contact support.'
        if isinstance(body,str) and re.search(r'error code:\s*1010\b',body[:4000],re.I):
            msg='Groq access denied (HTTP 403, Cloudflare 1010). Contact provider support.'
    elif status == 404: cat,msg='groq_model_missing','Groq model not found (HTTP 404).'
    elif status >= 500: cat,msg='groq_server_error',f'Groq API returned HTTP {status}.'
    else: cat,msg='groq_http_error',f'Groq API returned HTTP {status}.'
    return GroqProviderError(cat,msg,status=status,headers=h)


class SDKTransport:
    """Official SDK, using its documented generic POST to preserve exact JSON schema."""
    def __init__(self, key, timeout, http_client=None):
        try:
            import groq
            import httpx
        except ImportError:
            raise ValueError('Groq SDK missing. Run python -m pip install groq==1.7.0') from None
        self.sdk = groq
        self.httpx = httpx
        self.client = groq.Groq(api_key=key, base_url=BASE_URL, timeout=timeout,
            max_retries=0, default_headers={'User-Agent':'Custom-Medical-Chatbot/1.1'},
            http_client=http_client or httpx.Client(timeout=timeout,follow_redirects=False))

    def send(self, body):
        try:
            response = self.client.post('/chat/completions', cast_to=self.httpx.Response, body=body)
        except self.sdk.APIStatusError as exc:
            status = exc.status_code
            headers = exc.response.headers
            # Never log or propagate arbitrary error bodies. Only parse quota enum.
            try: data = exc.response.json()
            except ValueError: data = exc.response.text[:4000]
            error = status_error(status,headers,data)
            raise error from None
        except self.sdk.APITimeoutError:
            raise GroqProviderError('timeout','Groq API request timed out.') from None
        except self.sdk.APIConnectionError:
            raise GroqProviderError('groq_network','Cannot reach Groq API. Check internet connectivity.') from None
        except self.sdk.APIError:
            raise GroqProviderError('groq_bad_response','Unexpected Groq response format.') from None
        if response.status_code != 200:
            raise status_error(response.status_code,response.headers,'')
        try:
            result = response.json()
        except ValueError:
            raise GroqProviderError('groq_bad_response','Unexpected Groq response format.',status=200) from None
        if not isinstance(result,dict):
            raise GroqProviderError('groq_bad_response','Unexpected Groq response format.',status=200)
        return result, safe_headers(response.headers)

    def close(self): self.client.close()


def estimate_tokens(body):
    # Heuristic, not a tokenizer or provider quota calculation. Include schema and output reserve.
    payload = dict(body)
    reserve = payload.pop('max_completion_tokens',1024)
    return math.ceil(len(json.dumps(payload,ensure_ascii=False).encode('utf-8'))/3)+256+reserve


def usage_values(result):
    usage = result.get('usage')
    if not isinstance(usage,dict): return None
    prompt=nonnegative(usage.get('prompt_tokens')); completion=nonnegative(usage.get('completion_tokens'))
    total=nonnegative(usage.get('total_tokens'))
    if total is None and prompt is not None and completion is not None: total=prompt+completion
    if prompt is None or completion is None or total is None: return None
    if total < prompt+completion: total=prompt+completion
    details=usage.get('prompt_tokens_details')
    cached=nonnegative(details.get('cached_tokens')) if isinstance(details,dict) else None
    out={'prompt_tokens':prompt,'completion_tokens':completion,'total_tokens':total}
    if cached is not None and cached <= prompt:
        out['cached_input_tokens']=cached
        out['uncached_plus_output_tokens']=prompt-cached+completion
    return out


class DailyBudget:
    """Optional conservative local UTC-day ledger, shared by this checkout's processes.

    Reserve estimated total tokens transactionally before each call. Reconcile known
    usage afterwards. Unknown outcomes retain the reservation. This is not Groq's
    organization quota and cannot bound an unexpectedly larger actual response.
    """
    def __init__(self, cap, path=None):
        self.cap=cap
        self.path=Path(path) if path else ROOT/'data/api_usage/groq_budget.sqlite3'

    def _connect(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        con=sqlite3.connect(self.path,timeout=10)
        con.execute('CREATE TABLE IF NOT EXISTS daily (day TEXT PRIMARY KEY, tokens INTEGER NOT NULL)')
        return con

    def usage_status(self):
        """Read the current UTC ledger without creating it or changing reservations."""
        day=datetime.now(timezone.utc).date().isoformat()
        result={'day_utc':day,'limit':self.cap or None,'used':None}
        if not self.cap:
            return result
        if not self.path.exists():
            result['used']=0
            return result
        try:
            with closing(sqlite3.connect(self.path.resolve().as_uri()+'?mode=ro', uri=True, timeout=1)) as con:
                row=con.execute('SELECT tokens FROM daily WHERE day=?',(day,)).fetchone()
            result['used']=max(0,int(row[0])) if row else 0
        except (OSError,sqlite3.Error,ValueError,TypeError):
            pass  # Unknown is not zero.
        return result

    def reserve(self, estimate):
        if not self.cap: return None
        day=datetime.now(timezone.utc).date().isoformat()
        try:
            with closing(self._connect()) as con, con:
                con.execute('BEGIN IMMEDIATE')
                row=con.execute('SELECT tokens FROM daily WHERE day=?',(day,)).fetchone()
                used=row[0] if row else 0
                if used+estimate>self.cap:
                    raise GroqProviderError('groq_local_budget','Local Groq UTC-day token budget reached. Resume on another UTC day or review MEDICAL_GROQ_DAILY_BUDGET.', headers={'local_budget':self.cap,'local_reserved_tokens':used,'estimated_request_tokens':estimate})
                con.execute('INSERT INTO daily(day,tokens) VALUES(?,?) ON CONFLICT(day) DO UPDATE SET tokens=excluded.tokens',(day,used+estimate))
            return day
        except (OSError,sqlite3.Error):
            raise GroqProviderError('groq_budget_storage','Cannot read or write the local Groq budget ledger.') from None

    def reconcile(self, day, estimate, actual):
        if day is None or actual is None: return
        try:
            with closing(self._connect()) as con, con:
                con.execute('UPDATE daily SET tokens=MAX(0,tokens+?) WHERE day=?',(actual-estimate,day))
        except (OSError,sqlite3.Error):
            # Fail closed rather than publish an answer after budget accounting failed.
            raise GroqProviderError('groq_budget_storage','Cannot update the local Groq budget ledger.') from None


COUNTERS=('attempts','successful_requests','failed_requests','retries','prompt_tokens','completion_tokens','total_tokens','cached_input_tokens','uncached_plus_output_tokens','unknown_usage_requests','unknown_cache_requests')


class RequestManager:
    def __init__(self, transport, *, budget=None, sleep=None, clock=None, daily_usage=None):
        self.transport=transport
        self.daily_usage=daily_usage
        self.retries=env_int('MEDICAL_GROQ_MAX_RETRIES',2,5)
        self.max_wait=env_int('MEDICAL_GROQ_MAX_WAIT_SECONDS',60,300)
        self.interval=env_int('MEDICAL_GROQ_MIN_INTERVAL_SECONDS',0,300)
        self.verbose=env_int('MEDICAL_GROQ_SHOW_USAGE',0,1)
        self.budget=budget or DailyBudget(env_int('MEDICAL_GROQ_DAILY_BUDGET',0,10**9))
        self.sleep=sleep or time.sleep
        self.clock=clock or time.monotonic
        self.totals=dict.fromkeys(COUNTERS,0)
        self.last_headers={}; self.last_response=None; self.last_start=None
        self.blocked_until=None; self.blocked_error=None
        self.lock=threading.Lock()

    def snapshot(self):
        with self.lock: return dict(self.totals)

    def usage_status(self):
        # Nonblocking: an in-flight generation can hold the manager lock for
        # retries. The ledger still reports its current conservative reservation.
        budget=self.budget.usage_status()
        result={'budget':budget,'process_tokens':None,'unknown_usage_requests':None,'minute':None,
                'provider_daily':self.daily_usage.status() if self.daily_usage is not None else None}
        if not self.lock.acquire(blocking=False):
            return result
        try:
            result['process_tokens']=self.totals['total_tokens']
            result['unknown_usage_requests']=self.totals['unknown_usage_requests']
            h=self.last_headers
            limit=h.get('tpm_limit'); remaining=h.get('tpm_remaining')
            if self.last_response is not None and limit is not None and limit>0 and remaining is not None and 0<=remaining<=limit:
                age=max(0,self.clock()-self.last_response)
                reset=h.get('tpm_reset_seconds')
                result['minute']={'limit':limit,'remaining':remaining,'age_seconds':round(age),
                                  'stale':reset is None or age>=reset}
            return result
        finally:
            self.lock.release()

    def _emit(self, data):
        if self.verbose: print('[groq] '+json.dumps(data,sort_keys=True),file=sys.stderr,flush=True)

    def _retry_delay(self,error,attempt):
        d=error.details
        if error.category=='groq_rate_limit':
            if d.get('quota') not in ('tokens_per_minute','requests_per_minute'): return None
            if d.get('provider_requested',0)>d.get('provider_limit',float('inf')): return None
            # Retry only classified minute limits with a provider timing signal.
            wait=d.get('retry_after_seconds')
            if wait is None and d.get('quota')=='tokens_per_minute': wait=d.get('tpm_reset_seconds')
            if wait is None: return None
            return max(1.,wait)+0.25
        if error.category=='groq_server_error' and d.get('http_status') in (500,502,503,504):
            return max(2**attempt,d.get('retry_after_seconds',0))+0.25
        # No auto retry on ambiguous timeouts/network errors, auth/access errors or bad responses.
        return None

    def _pace(self,estimate,remaining_wait):
        now=self.clock(); wait=0.
        if self.last_start is not None: wait=max(wait,self.interval-(now-self.last_start))
        h=self.last_headers
        if self.last_response is not None and 'tpm_remaining' in h and 'tpm_limit' in h:
            # Never block an oversized estimate permanently: caching and provider tokenization differ.
            if h['tpm_remaining']<estimate<=h['tpm_limit'] and 'tpm_reset_seconds' in h:
                wait=max(wait,h['tpm_reset_seconds']-(now-self.last_response)+0.25)
        if wait>remaining_wait:
            raise GroqProviderError('groq_rate_limit','Groq rate limit pacing requires a longer wait. Resume later.',quota='unknown',headers={'retry_after_seconds':wait})
        if wait>0: self.sleep(wait)
        return max(0.,wait)

    def _remember_restriction(self, error):
        if error.category != 'groq_rate_limit': return
        d=error.details
        delay=d.get('retry_after_seconds')
        if delay is None and d.get('quota') == 'requests_per_day': delay=d.get('rpd_reset_seconds')
        if delay is None and d.get('quota') == 'tokens_per_minute': delay=d.get('tpm_reset_seconds')
        if delay is not None and delay > 0:
            self.blocked_until=self.clock()+delay+0.25
            self.blocked_error=error

    def request(self,body):
        with self.lock:
            if self.blocked_until is not None and self.clock() < self.blocked_until:
                remaining=self.blocked_until-self.clock()
                details=dict(self.blocked_error.details)
                details.pop('category',None)
                details['retry_after_seconds']=remaining
                raise GroqProviderError('groq_rate_limit',
                    f'Groq rate limit cooldown is active. Retry after {math.ceil(remaining)} seconds.',
                    headers=details)
            self.blocked_until=None; self.blocked_error=None
            # A previous process may have received a daily rejection for this
            # credential/model. Honor only the provider's explicit retry interval.
            prior=self.daily_usage.status() if self.daily_usage is not None else None
            if prior and prior['retry_after_seconds']:
                remaining=prior['retry_after_seconds']
                raise GroqProviderError('groq_rate_limit',
                    f'Groq daily quota cooldown is active. Retry after {remaining} seconds.',
                    quota='tokens_per_day',headers={'retry_after_seconds':remaining})
            estimate=estimate_tokens(body); waited=0.
            for attempt in range(self.retries+1):
                waited+=self._pace(estimate,self.max_wait-waited)
                day=self.budget.reserve(estimate)
                self.last_start=self.clock(); self.totals['attempts']+=1
                if attempt: self.totals['retries']+=1
                try:
                    result,headers=self.transport.send(body)
                except GroqProviderError as error:
                    self.totals['failed_requests']+=1; self.totals['unknown_usage_requests']+=1
                    self.last_headers={k:v for k,v in error.details.items() if k.startswith(('rpd_','tpm_'))}
                    self.last_response=self.clock()
                    if self.daily_usage is not None: self.daily_usage.record(error.details)
                    self._emit(error.details)
                    delay=self._retry_delay(error,attempt)
                    if attempt>=self.retries or delay is None or waited+delay>self.max_wait:
                        self._remember_restriction(error)
                        raise
                    self.sleep(delay); waited+=delay
                    continue
                self.last_headers=headers; self.last_response=self.clock()
                self.totals['successful_requests']+=1
                usage=usage_values(result)
                if usage is None: self.totals['unknown_usage_requests']+=1
                else:
                    for key,value in usage.items(): self.totals[key]+=value
                    if 'cached_input_tokens' not in usage: self.totals['unknown_cache_requests']+=1
                self.budget.reconcile(day,estimate,None if usage is None else usage['total_tokens'])
                self._emit({'http_status':200,'usage':usage,'limits':headers})
                return result
        raise AssertionError('unreachable')
