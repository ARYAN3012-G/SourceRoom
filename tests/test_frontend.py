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
