"""Text extraction for DOCX, PPTX, XLSX and CSV using only the standard library.

Office files are ZIP archives of XML. Archives are checked for member count and
total uncompressed size before anything is read, so a small upload cannot expand
into gigabytes (zip bomb). Python's expat parser does not fetch external
entities, and modern expat limits entity expansion.
"""
import csv
import io
import re
import zipfile
from xml.etree import ElementTree as ET

MAX_MEMBERS = 3000
MAX_UNCOMPRESSED = 80 * 1024 * 1024
MAX_ROWS = 5000
MAX_SHEETS = 30

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
A = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
S = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
R = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
REL = '{http://schemas.openxmlformats.org/package/2006/relationships}'


def _archive(path):
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        raise ValueError('The file is damaged or is not a valid Office document.')
    members = archive.infolist()
    if len(members) > MAX_MEMBERS or sum(m.file_size for m in members) > MAX_UNCOMPRESSED:
        archive.close()
        raise ValueError('The Office document expands to more data than this demo accepts.')
    return archive


def _xml(archive, name):
    try:
        return ET.fromstring(archive.read(name))
    except KeyError:
        return None
    except ET.ParseError:
        raise ValueError('The Office document contains invalid XML.')


def _number(name):
    found = re.search(r'(\d+)\.xml$', name)
    return int(found.group(1)) if found else 0


def docx_pages(path):
    """Paragraphs and tables in reading order. Word headings become Markdown
    headings so the chunker can keep sections together; Word's rendered page
    breaks become page numbers when the file records them."""
    with _archive(path) as archive:
        root = _xml(archive, 'word/document.xml')
    if root is None:
        raise ValueError('This DOCX file has no document body.')
    body = root.find(W + 'body')
    pages, page, lines = [], 1, []

    def flush():
        nonlocal lines
        if any(line.strip() for line in lines):
            pages.append((page, '\n'.join(lines)))
        lines = []

    def paragraph_text(p):
        parts = []
        for node in p.iter():
            if node.tag == W + 't':
                parts.append(node.text or '')
            elif node.tag == W + 'tab':
                parts.append('\t')
            elif node.tag in (W + 'br', W + 'cr') and node.get(W + 'type') != 'page':
                parts.append('\n')
        return ''.join(parts)

    for block in list(body) if body is not None else []:
        breaks = sum(1 for n in block.iter() if n.tag == W + 'lastRenderedPageBreak' or
                     (n.tag == W + 'br' and n.get(W + 'type') == 'page'))
        if breaks and lines:
            flush()
            page += breaks
        if block.tag == W + 'p':
            text = paragraph_text(block)
            style = block.find(f'{W}pPr/{W}pStyle')
            level = re.search(r'(\d)$', style.get(W + 'val', '')) if style is not None else None
            if style is not None and style.get(W + 'val', '').lower().startswith(('heading', 'title')) and text.strip():
                text = '#' * (int(level.group(1)) if level else 1) + ' ' + text.strip()
            lines.append(text)
        elif block.tag == W + 'tbl':
            for row in block.iter(W + 'tr'):
                cells = [' '.join(paragraph_text(p) for p in cell.iter(W + 'p')).strip() for cell in row.iter(W + 'tc')]
                if any(cells):
                    lines.append(' | '.join(cells))
    flush()
    return pages


def pptx_pages(path):
    """One page per slide, numbered as PowerPoint numbers them."""
    with _archive(path) as archive:
        names = sorted((n for n in archive.namelist() if re.fullmatch(r'ppt/slides/slide\d+\.xml', n)), key=_number)
        pages = []
        for name in names:
            root = _xml(archive, name)
            paragraphs = [''.join(t.text or '' for t in p.iter(A + 't')) for p in root.iter(A + 'p')]
            text = '\n'.join(p for p in paragraphs if p.strip())
            if text:
                pages.append((_number(name), text))
    return pages


def _rows_text(rows):
    """Header-aware rows: 'Region: North; Sales: 120' retrieves better than bare cells."""
    rows = [[str(c).strip() for c in row] for row in rows if any(str(c).strip() for c in row)]
    if not rows:
        return ''
    header = rows[0]
    named = len(header) > 1 and all(header) and len(set(header)) == len(header)
    if not named:
        return '\n'.join(' | '.join(row) for row in rows)
    lines = [' | '.join(header)]
    for row in rows[1:]:
        lines.append('; '.join(f'{h}: {v}' for h, v in zip(header, row, strict=False) if v))
    return '\n'.join(lines)


def csv_pages(raw):
    try:
        text = raw.decode('utf-8-sig')
    except UnicodeDecodeError:
        text = raw.decode('latin-1')
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=',;\t|')
    except csv.Error:
        dialect = csv.excel
    rows = []
    for i, row in enumerate(csv.reader(io.StringIO(text), dialect)):
        if i >= MAX_ROWS:
            break
        rows.append(row)
    body = _rows_text(rows)
    return [(1, body)] if body else []


def xlsx_pages(path):
    """One page per worksheet (cell values, not formulas)."""
    with _archive(path) as archive:
        shared = []
        root = _xml(archive, 'xl/sharedStrings.xml')
        if root is not None:
            shared = [''.join(t.text or '' for t in si.iter(S + 't')) for si in root.iter(S + 'si')]
        workbook = _xml(archive, 'xl/workbook.xml')
        rels = _xml(archive, 'xl/_rels/workbook.xml.rels')
        targets = {r.get('Id'): r.get('Target', '') for r in rels.iter(REL + 'Relationship')} if rels is not None else {}
        sheets = []
        for sheet in (workbook.iter(S + 'sheet') if workbook is not None else []):
            target = targets.get(sheet.get(R + 'id'), '').lstrip('/')
            target = target if target.startswith('xl/') else 'xl/' + target
            sheets.append((sheet.get('name', 'Sheet'), target))
        pages = []
        for number, (name, target) in enumerate(sheets[:MAX_SHEETS], start=1):
            root = _xml(archive, target)
            if root is None:
                continue
            rows = []
            for row in root.iter(S + 'row'):
                if len(rows) >= MAX_ROWS:
                    break
                values = {}
                for cell in row.iter(S + 'c'):
                    ref = re.match(r'([A-Z]+)', cell.get('r', ''))
                    column = 0
                    for ch in (ref.group(1) if ref else ''):
                        column = column * 26 + ord(ch) - 64
                    kind, value = cell.get('t'), cell.find(S + 'v')
                    if kind == 's' and value is not None and value.text and value.text.isdigit() and int(value.text) < len(shared):
                        text = shared[int(value.text)]
                    elif kind == 'inlineStr':
                        text = ''.join(t.text or '' for t in cell.iter(S + 't'))
                    else:
                        text = value.text if value is not None and value.text else ''
                    values[column or len(values) + 1] = text
                if values:
                    rows.append([values.get(c, '') for c in range(1, max(values) + 1)])
            body = _rows_text(rows)
            if body:
                pages.append((number, f'# Sheet: {name}\n{body}'))
    return pages
