"""Bounded public-page fetching with DNS-pinned connections and redirect checks."""
import http.client
import ipaddress
import socket
import ssl
import time
import certifi
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit


def public_target(url):
    parsed = urlsplit(url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('Use a public http:// or https:// URL without credentials.')
    port = parsed.port or (443 if parsed.scheme == 'https' else 80)
    if port not in (80, 443):
        raise ValueError('Only standard web ports are supported.')
    host = parsed.hostname.encode('idna').decode('ascii')
    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    ips = list(dict.fromkeys(entry[4][0] for entry in addresses))
    if not ips or any(not ipaddress.ip_address(ip).is_global for ip in ips):
        raise ValueError('Private, loopback, and reserved network addresses are not allowed.')
    return parsed, host, port, ips[0]


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hidden = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style', 'noscript', 'nav', 'footer', 'header'):
            self.hidden += 1
        if not self.hidden and tag in ('p', 'div', 'br', 'h1', 'h2', 'h3', 'li', 'tr'):
            self.parts.append('\n')

    def handle_endtag(self, tag):
        if tag in ('script', 'style', 'noscript', 'nav', 'footer', 'header'):
            self.hidden = max(0, self.hidden - 1)

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data + ' ')


def fetch_page(url, limit=2_000_000):
    deadline = time.monotonic() + 30
    for _ in range(4):
        parsed, host, port, ip = public_target(url)
        # Connect to the already validated IP, while retaining original Host and
        # TLS SNI/certificate checks. No proxy environment or second DNS lookup.
        conn = http.client.HTTPConnection(host, port, timeout=10)
        sock = socket.create_connection((ip, port), timeout=10)
        if parsed.scheme == 'https':
            try:
                context = ssl.create_default_context(cafile=certifi.where())
                context.load_default_certs()
                sock = context.wrap_socket(sock, server_hostname=host)
            except Exception:
                sock.close()
                raise
        conn.sock = sock
        try:
            path = parsed.path or '/'
            if parsed.query:
                path += '?' + parsed.query
            conn.request('GET', path, headers={'User-Agent': 'SourceRoom/1.0 (user-requested document fetch)', 'Accept-Encoding': 'identity'})
            response = conn.getresponse()
            if response.status in (301, 302, 303, 307, 308):
                location = response.getheader('Location')
                if not location:
                    raise ValueError('Website returned an empty redirect.')
                url = urljoin(url, location)
                continue
            if response.status != 200:
                raise ValueError(f'Website returned HTTP {response.status}.')
            ctype = response.getheader('Content-Type', '')
            if not any(t in ctype for t in ('text/html', 'text/plain', 'application/xhtml+xml')):
                raise ValueError('URL must return an HTML or text page.')
            payload = bytearray()
            while True:
                if time.monotonic() > deadline:
                    raise ValueError('Website took too long to respond.')
                part = response.read(min(65536, limit + 1 - len(payload)))
                if not part:
                    break
                payload.extend(part)
                if len(payload) > limit:
                    raise ValueError('Website exceeds the 2 MB page limit.')
            charset = response.headers.get_content_charset() or 'utf-8'
            text = payload.decode(charset, errors='replace')
            if 'html' in ctype:
                parser = PageParser()
                parser.feed(text)
                text = '\n'.join(' '.join(line.split()) for line in ''.join(parser.parts).splitlines() if line.strip())
            if len(text.strip()) < 30:
                raise ValueError('No readable page text. JavaScript-only or protected sites require an exported PDF/TXT.')
            return text[:200000], url
        finally:
            conn.close()
    raise ValueError('Too many website redirects.')
