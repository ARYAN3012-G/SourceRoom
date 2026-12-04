"""Documents -> Markdown before chunking.

* Office files, CSV, HTML and EPUB use Microsoft MarkItDown.
* PDFs use pymupdf4llm, which gives Markdown per page, so page citations and
  highlights keep working.

Markdown keeps headings and tables as compact structure: chunks split on
headings, and every piece of a large table repeats its header row, so a passage
like "| Sick | 10 |" still says which columns it belongs to. If a converter is
missing or fails, the caller falls back to the plain-text extractors.
"""
import re
from pathlib import Path

from . import office

SLIDE = re.compile(r'<!--\s*Slide number:\s*(\d+)\s*-->')
COMMENT = re.compile(r'<!--.*?-->', re.S)
IMAGE = re.compile(r'!\[([^\]]*)\]\([^)]*\)')
SHEET = re.compile(r'^## (.+)$', re.M)
SEPARATOR = re.compile(r'^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?$')
TABLE_GROUP = 900
ZIP_FORMATS = {'.docx', '.pptx', '.xlsx', '.epub'}


def _clean(text):
    text = IMAGE.sub(lambda m: m.group(1), COMMENT.sub('', text))
    return group_tables(re.sub(r'\n{3,}', '\n\n', text).strip())


def group_tables(text, limit=TABLE_GROUP):
    """Split long Markdown tables into blank-line-separated row groups that each
    start with the header, so the chunker cuts between groups, not mid-table."""
    lines, out, i = text.split('\n'), [], 0
    while i < len(lines):
        if not lines[i].lstrip().startswith('|'):
            out.append(lines[i])
            i += 1
            continue
        start = i
        while i < len(lines) and lines[i].lstrip().startswith('|'):
            i += 1
        table = lines[start:i]
        has_header = len(table) > 2 and SEPARATOR.match(table[1].strip())
        if not has_header or sum(len(r) + 1 for r in table) <= limit:
            out += table
            continue
        header, rows = table[:2], table[2:]
        room = max(limit - sum(len(h) + 1 for h in header), 200)
        group, size = [], 0
        for row in rows:
            if group and size + len(row) + 1 > room:
                out += header + group + ['']
                group, size = [], 0
            group.append(row)
            size += len(row) + 1
        out += header + group
    return '\n'.join(out)


def office_pages(path: Path):
    """(page, markdown) pairs; slides and sheets become pages. None means the
    converter is unavailable and the caller should use its fallback."""
    suffix = path.suffix.lower()
    if suffix in ZIP_FORMATS:
        office._archive(path).close()  # zip-bomb limits before any parser runs
    try:
        from markitdown import MarkItDown
    except ImportError:
        return None
    try:
        text = MarkItDown(enable_plugins=False).convert(str(path)).text_content or ''
    except Exception:
        return None
    if suffix == '.pptx':
        parts = SLIDE.split(text)
        # parts = [before, number, body, number, body, ...]
        pages = [(int(parts[i]), _clean(parts[i + 1])) for i in range(1, len(parts) - 1, 2)]
    elif suffix == '.xlsx':
        starts = list(SHEET.finditer(text))
        pages = [(n + 1, _clean(text[m.start():starts[n + 1].start() if n + 1 < len(starts) else len(text)]))
                 for n, m in enumerate(starts)] or [(1, _clean(text))]
    else:
        pages = [(1, _clean(text))]
    return [(page, body) for page, body in pages if body.strip()]


def pdf_pages(doc):
    """{page number: markdown} from an open PyMuPDF document, or None if
    pymupdf4llm is unavailable or fails on this file."""
    try:
        import pymupdf4llm
        chunks = pymupdf4llm.to_markdown(doc, page_chunks=True, show_progress=False, write_images=False)
    except Exception:
        return None
    pages = {}
    for chunk in chunks:
        meta = chunk.get('metadata') or {}
        number = meta.get('page_number', meta.get('page'))
        if isinstance(number, int):
            pages[number] = _clean(chunk.get('text') or '')
    return pages
