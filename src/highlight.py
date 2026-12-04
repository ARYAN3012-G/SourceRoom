"""Render a cited PDF page with the cited passage highlighted (PyMuPDF)."""
import regex

MAX_RECTS = 300
SCALE = 1.6


def phrases(text):
    """Search keys from a stored passage. PyMuPDF text lines map to visual
    lines, so each line is tried first; long lines are split into word runs
    because ligatures or hyphenation can break an exact whole-line match."""
    keys = []
    for line in text.splitlines():
        line = ' '.join(line.split())
        if len(line) < 8:
            continue
        words = line.split(' ')
        if len(words) <= 10:
            keys.append(line)
        else:
            keys += [' '.join(words[i:i + 8]) for i in range(0, len(words), 8) if len(words[i:i + 8]) >= 3]
    if not keys:
        keys = [s.strip() for s in regex.split(r'(?<=[.!?।。])\s+', text) if len(s.strip()) >= 8]
    return keys[:120]


def render_highlight(path, page_number, text):
    import pymupdf as fitz
    with fitz.open(path) as doc:
        if doc.needs_pass or not 1 <= page_number <= len(doc):
            raise ValueError('Page unavailable.')
        page = doc[page_number - 1]
        rects = []
        for key in phrases(text):
            rects += page.search_for(key, quads=False)[:4]
            if len(rects) >= MAX_RECTS:
                break
        for rect in rects[:MAX_RECTS]:
            annot = page.add_highlight_annot(rect)
            annot.set_colors(stroke=(1, .85, .25))
            annot.update()
        scale = min(SCALE, 2200 / max(page.rect.width, page.rect.height, 1))
        pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), annots=True)
        return pixmap.tobytes('png'), len(rects)
