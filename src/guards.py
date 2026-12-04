"""Request guards: same-origin writes, size pre-check, rate limits, security headers."""
import os
import threading
import time
from collections import defaultdict, deque
from urllib.parse import urlsplit

from fastapi import Request, Response

from .config import settings

CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; "
       "connect-src 'self'; media-src 'self' blob:; object-src 'none'; frame-src 'self'; frame-ancestors 'self'")
# Writes per minute. The session limit matters behind a tunnel or proxy, where
# every visitor can share one client address unless a trusted header is set.
IP_LIMIT = int(os.getenv('RATE_LIMIT_PER_IP', '30'))
SESSION_LIMIT = int(os.getenv('RATE_LIMIT_PER_SESSION', '20'))
# Only set this when the app is reachable exclusively through that proxy (for
# example a Cloudflare Tunnel, which sends CF-Connecting-IP). Otherwise anyone
# could forge the header and dodge the per-address limit.
TRUSTED_IP_HEADER = os.getenv('TRUSTED_CLIENT_IP_HEADER', '').strip().lower()

rates = defaultdict(deque)
lock = threading.Lock()


def client_address(request: Request):
    if TRUSTED_IP_HEADER:
        values = [v.strip() for v in request.headers.get(TRUSTED_IP_HEADER, '').split(',') if v.strip()]
        if values:
            # X-Forwarded-For is a list the client can pre-fill; only the last
            # entry was added by the trusted proxy. Single-value headers such as
            # CF-Connecting-IP are set entirely by the proxy.
            return values[-1][:64]
    return request.client.host if request.client else 'unknown'


def allow(keys, now=None):
    """Sliding one-minute window; every key must have room or nothing is counted."""
    now = time.monotonic() if now is None else now
    with lock:
        # Bound memory even when many clients visit the public demo.
        for key in [k for k, q in rates.items() if not q or q[-1] < now - 60]:
            rates.pop(key, None)
        for key, limit in keys:
            queue = rates[key]
            while queue and queue[0] < now - 60:
                queue.popleft()
            if len(queue) >= limit:
                return False
        for key, _ in keys:
            rates[key].append(now)
    return True


async def guards(request: Request, call_next):
    if request.method not in ('GET', 'HEAD', 'OPTIONS'):
        origin = request.headers.get('origin')
        if origin and urlsplit(origin).netloc != request.headers.get('host'):
            return Response('Cross-origin writes are not allowed.', status_code=403)
        try:
            content_length = int(request.headers.get('content-length', '0'))
        except ValueError:
            return Response('Invalid Content-Length.', status_code=400)
        if content_length > settings.max_upload + 65536:
            return Response('Upload exceeds 10 MB.', status_code=413)
        keys = [('ip:' + client_address(request), IP_LIMIT)]
        sid = request.cookies.get('rag_session', '')
        if sid:
            keys.append(('sid:' + sid[:64], SESSION_LIMIT))
        if not allow(keys):
            return Response('Too many requests. Wait one minute.', status_code=429)
    response = await call_next(request)
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'same-origin'
    response.headers['Content-Security-Policy'] = CSP
    if request.url.path.startswith('/api/'):
        response.headers['Cache-Control'] = 'no-store'
    return response
