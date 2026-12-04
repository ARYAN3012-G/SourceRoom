import re
from html.parser import HTMLParser
from pathlib import Path

import tree_sitter_javascript
from tree_sitter import Language, Parser


def test_frontend_script_parses_and_ids_exist():
    script = Path('web/app.js').read_bytes()
    tree = Parser(Language(tree_sitter_javascript.language())).parse(script)
    assert not tree.root_node.has_error
    class Page(HTMLParser):
        def __init__(self):
            super().__init__(); self.ids=[]
        def handle_starttag(self, tag, attrs):
            values=dict(attrs)
            if 'id' in values:self.ids.append(values['id'])
    page=Page();page.feed(Path('web/index.html').read_text(encoding='utf-8'))
    assert len(page.ids) == len(set(page.ids))
    referenced=set(re.findall(r"\$\('([^']+)'\)", script.decode('utf-8')))
    assert referenced <= set(page.ids), referenced-set(page.ids)


def test_frontend_never_builds_html_from_strings():
    # Answers, excerpts and titles come from models, documents and MCP servers:
    # the UI must create DOM nodes and set textContent, never parse HTML.
    script = Path('web/app.js').read_text(encoding='utf-8')
    for sink in ('innerHTML', 'outerHTML', 'insertAdjacentHTML', 'document.write', 'eval(', 'new Function', 'DOMParser'):
        assert sink not in script, sink
    # Every link target goes through the http(s)/same-origin allowlist.
    assert 'function safeUrl' in script


def test_upload_accept_list_matches_server_file_types():
    from src.main import FILE_TYPES
    page = Path('web/index.html').read_text(encoding='utf-8')
    accepted = set(re.search(r'id="files"[^>]*accept="([^"]+)"', page).group(1).split(','))
    # Images stay supported by the API, but the upload menu offers documents only.
    images = {s for s, (kind, _) in FILE_TYPES.items() if kind == 'image'}
    assert accepted == set(FILE_TYPES) - images
