'use strict';

const $ = id => document.getElementById(id);

let busy = false;
let history = [];
let sourceRows = [];
let recording = false;
let recognition;
let conversations = [];
let activeChat = null;
let historyRequest = 0;
let renameId = null;
let mcp = {enabled: false, name: ''};
const selected = new Set();

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

function rememberChat(id) {
  try { localStorage.setItem('sourceroom-chat', id); } catch {}
}

function recalledChat() {
  try { return localStorage.getItem('sourceroom-chat'); } catch { return null; }
}

function node(tag, text, className) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (className) n.className = className;
  return n;
}

function notice(text, error = false) {
  $('notice').textContent = text;
  $('notice').className = 'notice' + (error ? ' error' : '');
  $('notice').hidden = !text;
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let message = await response.text();
    try {
      const parsed = JSON.parse(message);
      message = typeof parsed.detail === 'string' ? parsed.detail : 'The request was invalid.';
    } catch {}
    throw new Error(message || `Request failed (${response.status}).`);
  }
  return response;
}

// Only same-origin API paths and http(s) links are ever used as link targets.
function safeUrl(url) {
  return typeof url === 'string' && (url.startsWith('/api/sources/') || /^https?:\/\//i.test(url)) ? url : '';
}

function unitLabel(s) {
  if (s.page === null || s.page === undefined) return '';
  if (s.kind === 'pdf' || s.kind === 'docx') return ` · page ${s.page}`;
  if (s.kind === 'pptx') return ` · slide ${s.page}`;
  if (s.kind === 'sheet') return ` · sheet ${s.page}`;
  return '';
}

// ---------------------------------------------------------------------------
// Safe Markdown rendering: every element is created with createElement and
// every piece of text is set with textContent, so model output can never
// inject HTML or scripts. Citations [S1] become buttons.
// ---------------------------------------------------------------------------

// Emphasis markers must sit at word edges, so snake_case names and "2*3*4" stay literal.
const INLINE = /(`[^`\n]+`)|(\*\*[^*\n]+\*\*|(?<!\w)__[^_\n]+__(?!\w))|(\[S\d+\]|\[unverified citation\])|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s<>()]+[^\s<>().,;:!?'"])|((?<![\w*])\*[^*\s][^*\n]*\*(?![\w*])|(?<!\w)_[^_\s][^_\n]*_(?!\w))/g;

function renderInline(text, cite) {
  const fragment = document.createDocumentFragment();
  let last = 0;
  for (const match of text.matchAll(INLINE)) {
    if (match.index > last) fragment.append(text.slice(last, match.index));
    const [whole, code, bold, citation, label, href, bare, italic] = match;
    if (code) {
      fragment.append(node('code', code.slice(1, -1)));
    } else if (bold) {
      const strong = node('strong');
      strong.append(renderInline(bold.slice(2, -2), cite));
      fragment.append(strong);
    } else if (citation) {
      fragment.append(citationButton(citation.slice(1, -1), cite));
    } else if (label) {
      const a = node('a', label);
      a.href = href;
      a.target = '_blank';
      a.rel = 'noopener noreferrer';
      fragment.append(a);
    } else if (bare) {
      const a = node('a', bare);
      a.href = bare;
      a.target = '_blank';
      a.rel = 'noopener noreferrer';
      fragment.append(a);
    } else if (italic) {
      const em = node('em');
      em.append(renderInline(italic.slice(1, -1), cite));
      fragment.append(em);
    } else {
      fragment.append(whole);
    }
    last = match.index + whole.length;
  }
  if (last < text.length) fragment.append(text.slice(last));
  return fragment;
}

function citationButton(id, cite) {
  if (id === 'unverified citation') {
    const chip = node('span', '?', 'cite invalid');
    chip.title = 'The model produced a citation that does not match any retrieved evidence.';
    return chip;
  }
  const button = node('button', id, 'cite');
  button.type = 'button';
  button.title = `Show source ${id}`;
  button.setAttribute('aria-label', `Show source ${id}`);
  button.onclick = () => cite(id);
  return button;
}

function isTableDivider(line) {
  return /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$/.test(line);
}

function tableCells(line) {
  return line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(cell => cell.trim());
}

function renderMarkdown(text, cite = () => {}) {
  const root = document.createDocumentFragment();
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }

    const fence = line.match(/^\s*```\s*([\w+#.-]*)/);
    if (fence) {
      const code = [];
      i++;
      while (i < lines.length && !/^\s*```/.test(lines[i])) code.push(lines[i++]);
      i++;  // closing fence (or end of a still-streaming answer)
      const pre = node('pre');
      if (fence[1]) pre.append(node('span', fence[1], 'code-lang'));
      pre.append(node('code', code.join('\n')));
      root.append(pre);
      continue;
    }

    const heading = line.match(/^(#{1,6})\s+(.*)$/);
    if (heading) {
      const h = node(`h${Math.min(6, heading[1].length + 2)}`);
      h.append(renderInline(heading[2].replace(/\s#+\s*$/, ''), cite));
      root.append(h);
      i++;
      continue;
    }

    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) {
      root.append(node('hr'));
      i++;
      continue;
    }

    if (line.includes('|') && i + 1 < lines.length && isTableDivider(lines[i + 1])) {
      const table = node('table');
      const head = node('tr');
      for (const cell of tableCells(line)) {
        const th = node('th');
        th.append(renderInline(cell, cite));
        head.append(th);
      }
      const thead = node('thead');
      thead.append(head);
      table.append(thead);
      const tbody = node('tbody');
      i += 2;
      while (i < lines.length && lines[i].includes('|') && lines[i].trim()) {
        const row = node('tr');
        for (const cell of tableCells(lines[i])) {
          const td = node('td');
          td.append(renderInline(cell, cite));
          row.append(td);
        }
        tbody.append(row);
        i++;
      }
      table.append(tbody);
      root.append(table);
      continue;
    }

    if (/^\s*>/.test(line)) {
      const quote = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) quote.push(lines[i++].replace(/^\s*>\s?/, ''));
      const blockquote = node('blockquote');
      blockquote.append(renderMarkdown(quote.join('\n'), cite));
      root.append(blockquote);
      continue;
    }

    if (/^\s*([-*+]|\d+[.)])\s+/.test(line)) {
      i = renderList(lines, i, root, cite);
      continue;
    }

    const paragraph = [];
    while (i < lines.length && lines[i].trim() && !/^\s*(```|#{1,6}\s|>|([-*+]|\d+[.)])\s+)/.test(lines[i]) &&
           !(lines[i].includes('|') && i + 1 < lines.length && isTableDivider(lines[i + 1]))) {
      paragraph.push(lines[i++]);
    }
    const p = node('p');
    paragraph.forEach((part, index) => {
      if (index) p.append(node('br'));
      p.append(renderInline(part, cite));
    });
    root.append(p);
  }
  return root;
}

// Lists, including nested lists indented by two or more spaces.
function renderList(lines, start, parent, cite) {
  const indent = lines[start].match(/^\s*/)[0].length;
  const ordered = /^\s*\d+[.)]\s/.test(lines[start]);
  const list = node(ordered ? 'ol' : 'ul');
  if (ordered) list.start = parseInt(lines[start], 10) || 1;
  let i = start;
  let item = null;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      if (i + 1 < lines.length && /^\s*([-*+]|\d+[.)])\s+/.test(lines[i + 1])) { i++; continue; }
      break;
    }
    const marker = line.match(/^(\s*)([-*+]|\d+[.)])\s+(.*)$/);
    const depth = line.match(/^\s*/)[0].length;
    if (marker && depth === indent) {
      item = node('li');
      item.append(renderInline(marker[3], cite));
      list.append(item);
      i++;
    } else if (marker && depth > indent && item) {
      i = renderList(lines, i, item, cite);
    } else if (!marker && depth > indent && item) {
      item.append(node('br'), renderInline(line.trim(), cite));
      i++;
    } else {
      break;
    }
  }
  parent.append(list);
  return i;
}

function renderAnswer(body, text, evidence) {
  body.classList.add('md');
  body.replaceChildren(renderMarkdown(text, id => showCitation(body.closest('.message'), id, evidence())));
}

// ---------------------------------------------------------------------------
// Citations and the source viewer
// ---------------------------------------------------------------------------

function showCitation(box, id, evidence) {
  const source = (evidence || []).find(s => s.citation === id);
  if (!source) {
    notice(`${id} is still loading or is not part of this answer's evidence.`, true);
    return;
  }
  openViewer(source);
  const item = box?.querySelector(`[data-citation="${id}"]`);
  if (item) {
    item.closest('details').open = true;
    item.classList.add('flash');
    setTimeout(() => item.classList.remove('flash'), 1600);
  }
}

function openViewer(source) {
  $('viewer-title').textContent = `[${source.citation}] ${source.name}${unitLabel(source)}`;
  const original = safeUrl(source.kind === 'web' || source.kind === 'repository' ? source.url : source.preview);
  $('viewer-open').hidden = !original;
  if (original) $('viewer-open').href = original;
  const image = $('viewer-image');
  const highlight = safeUrl(source.highlight);
  image.hidden = !highlight;
  image.removeAttribute('src');
  $('viewer-meta').hidden = true;
  if (highlight) {
    image.alt = `Page ${source.page} of ${source.name}, with the cited passage highlighted`;
    image.onerror = () => {
      image.hidden = true;
      $('viewer-meta').textContent = 'The page preview is unavailable (the source may have been removed). The cited text is shown below.';
      $('viewer-meta').hidden = false;
    };
    image.src = highlight;
  } else if (source.kind === 'repository') {
    $('viewer-meta').textContent = 'External documentation via MCP · untrusted third-party content';
    $('viewer-meta').hidden = false;
  }
  $('viewer-excerpt').textContent = source.excerpt || '';
  $('viewer').showModal();
}

// Cited sources as a compact row of chips; each opens the passage.
function addSourceChips(box, sources) {
  if (!sources?.length) return;
  const row = node('div', undefined, 'source-chips');
  row.append(node('span', 'Sources', 'source-chips-label'));
  for (const s of sources) {
    const chip = node('button', undefined, 'source-chip');
    chip.type = 'button';
    chip.append(node('strong', s.citation), ` ${s.name}${unitLabel(s)}`);
    chip.title = `Open ${s.citation}: ${s.name}${unitLabel(s)}`;
    chip.onclick = () => openViewer(s);
    row.append(chip);
  }
  box.append(row);
}

function addEvidence(box, sources, title) {
  if (!sources?.length) return;
  const detail = node('details', undefined, 'evidence');
  detail.append(node('summary', `${title} · ${sources.length}`));
  for (const s of sources) {
    const item = node('div', undefined, 'evidence-item');
    item.dataset.citation = s.citation;
    const link = node('a', `[${s.citation}] ${s.name}${unitLabel(s)}`);
    const url = safeUrl(s.kind === 'web' ? s.url : s.preview);
    if (url) {
      link.href = url;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
    }
    item.append(link);
    if (s.kind === 'repository') {
      item.append(node('p', `External documentation via MCP · untrusted${s.note ? ' · ' + s.note : ''}${s.truncated ? ' · excerpt truncated' : ''}`, 'message-status'));
    }
    item.append(node('p', s.excerpt));
    const actions = node('div', undefined, 'evidence-actions');
    const view = node('button', s.highlight ? 'Show highlighted page' : 'Show passage');
    view.type = 'button';
    view.onclick = () => openViewer(s);
    actions.append(view);
    item.append(actions);
    detail.append(item);
  }
  box.append(detail);
}

function actionButton(label, icon, onClick) {
  const button = node('button', undefined, 'action');
  button.type = 'button';
  button.append(node('span', icon, 'action-icon'), node('span', label));
  button.setAttribute('aria-label', label);
  button.onclick = onClick;
  return button;
}

async function copyText(button, text) {
  try {
    await navigator.clipboard.writeText(text);
    const label = button.lastChild;
    label.textContent = 'Copied';
    setTimeout(() => { label.textContent = 'Copy'; }, 1400);
  } catch {
    notice('Copying is blocked by the browser. Select the text and copy it manually.', true);
  }
}

// Actions under a message. Threads open only from the main chat (no nesting).
function addActions(box, data, view) {
  const bar = node('div', undefined, 'message-actions');
  const text = data.answer || data.content || '';
  if (box.classList.contains('assistant')) {
    const copy = actionButton('Copy', '⧉', () => copyText(copy, text));
    const listen = actionButton('Read aloud', '🔊', () => speakText(listen, text));
    bar.append(copy, listen);
  }
  if (view === mainView && box.dataset.messageId) {
    bar.append(actionButton('Reply in thread', '💬', () => startThread(Number(box.dataset.messageId), '')));
  }
  const m = data.metrics;
  if (m) {
    const firstToken = m.first_token_ms === null || m.first_token_ms === undefined ? '' : `First token ${(m.first_token_ms / 1000).toFixed(2)}s · `;
    const metrics = node('span', `${m.cached ? 'Cached · ' : ''}${firstToken}Retrieval ${(m.retrieval_ms / 1000).toFixed(2)}s · ${m.route}${m.reranked ? ' · Reranked' : ''}`, 'metrics');
    bar.append(metrics);
  }
  if (bar.children.length) box.append(bar);
}

function finishMessage(box, data, view = mainView) {
  const evidence = data.retrieved || data.sources || [];
  const body = box.querySelector('.message-body');
  renderAnswer(body, data.answer || data.content || '', () => evidence);
  body.classList.toggle('not-found', Boolean(data.not_found));
  addSourceChips(box, data.sources);
  addEvidence(box, data.retrieved, 'Retrieved evidence');
  if (data.citation_warning) box.append(node('p', data.citation_warning, 'message-status error-text'));
  if (data.external_notice) box.append(node('p', data.external_notice, 'message-status'));
  if (data.metrics?.warning) box.append(node('p', data.metrics.warning, 'message-status'));
  addActions(box, data, view);
}

// ---------------------------------------------------------------------------
// Layout: panels, modes, chat list
// ---------------------------------------------------------------------------

function sourcePanel(open) {
  $('source-panel').hidden = !open;
  $('source-backdrop').hidden = !open;
  $('sources-toggle').setAttribute('aria-expanded', String(open));
  if (open) $('sources-close').focus();
}

function sidebar(open) {
  $('sidebar').classList.toggle('open', open);
  $('sidebar-backdrop').hidden = !open;
  $('menu-toggle').setAttribute('aria-expanded', String(open));
}

// One chat for everything: files added to a chat are used whenever they're relevant.
function updateHint() {
  const ready = sourceRows.filter(s => s.status === 'ready').length;
  const pending = sourceRows.some(s => ['queued', 'processing'].includes(s.status));
  $('mode-hint').textContent = pending ? 'Reading your file… You can keep chatting meanwhile.'
    : ready ? `Ask anything. ${ready} file${ready === 1 ? '' : 's'} in this chat ${ready === 1 ? 'is' : 'are'} used when relevant.`
    : 'Ask anything. Add files with + and SourceRoom uses them when they’re relevant.';
}

function setBusy(value) {
  busy = value;
  for (const id of ['send', 'thread-send', 'new-chat']) $(id).disabled = value;
  renderChats();
}

function renderChats() {
  const query = $('chat-search').value.toLocaleLowerCase();
  $('chat-list').replaceChildren();
  let lastGroup = '';
  for (const chat of conversations.filter(c => c.title.toLocaleLowerCase().includes(query))) {
    const group = new Date(chat.updated * 1000).toDateString() === new Date().toDateString() ? 'Today' : 'Earlier';
    if (group !== lastGroup) {
      $('chat-list').append(node('div', group, 'chat-group'));
      lastGroup = group;
    }
    const row = node('div', undefined, 'chat-row' + (chat.id === activeChat ? ' active' : ''));
    const open = node('button', undefined, 'chat-open');
    open.append(node('span', chat.title, 'chat-title-text'));
    if (chat.threads) {
      const badge = node('span', `💬 ${chat.threads}`, 'chat-thread-count');
      badge.title = `${chat.threads} thread${chat.threads === 1 ? '' : 's'}`;
      open.append(badge);
    }
    open.title = chat.title;
    open.disabled = busy;
    open.setAttribute('aria-current', String(chat.id === activeChat));
    open.onclick = () => switchChat(chat.id);

    const options = node('div', undefined, 'chat-options');
    const rename = node('button', '✎');
    rename.title = 'Rename chat';
    rename.setAttribute('aria-label', `Rename ${chat.title}`);
    rename.disabled = busy;
    rename.onclick = () => {
      renameId = chat.id;
      $('rename-title').value = chat.title;
      $('rename-dialog').showModal();
      $('rename-title').focus();
    };
    const remove = node('button', '×');
    remove.title = 'Delete chat';
    remove.setAttribute('aria-label', `Delete ${chat.title}`);
    remove.disabled = busy;
    remove.onclick = async () => {
      if (!confirm(`Delete "${chat.title}", its messages and its threads?`)) return;
      try {
        await api(`/api/conversations/${chat.id}`, {method: 'DELETE'});
        await loadChats();
        if (activeChat === chat.id) {
          if (conversations.length) await switchChat(conversations[0].id);
          else await newChat();
        }
      } catch (e) {
        notice(e.message, true);
      }
    };
    options.append(rename, remove);
    row.append(open, options);
    $('chat-list').append(row);
  }
  if (!$('chat-list').children.length) {
    $('chat-list').append(node('p', query ? 'No matching chats.' : 'Your conversations will appear here.', 'no-chats'));
  }
}

async function loadChats() {
  conversations = await (await api('/api/conversations')).json();
  renderChats();
  $('chat-title').textContent = conversations.find(c => c.id === activeChat)?.title || 'New chat';
}

async function switchChat(id) {
  if (busy) return;
  closeThread();
  activeChat = id;
  rememberChat(id);
  selected.clear();
  $('question').value = '';
  notice('');
  sidebar(false);
  renderChats();
  $('chat-title').textContent = conversations.find(c => c.id === id)?.title || 'New chat';
  await loadHistory();
  await loadSources();
}

async function newChat() {
  if (busy) return;
  try {
    const chat = await (await api('/api/conversations', {method: 'POST'})).json();
    await loadChats();
    await switchChat(chat.id);
    $('question').focus();
  } catch (e) {
    notice(e.message, true);
  }
}

// ---------------------------------------------------------------------------
// Messages and history
// ---------------------------------------------------------------------------

// A view is a place messages are shown: the main chat or the thread panel.
const mainView = {
  container: $('messages'),
  scroller: $('conversation'),
  conversation: () => activeChat,
  input: $('question'),
};
const threadView = {
  container: $('thread-messages'),
  scroller: $('thread-messages'),
  conversation: () => thread.id,
  input: $('thread-question'),
};
const thread = {id: null, parent: null, anchor: null, history: []};
let threadsByAnchor = new Map();

function fitInput(box) {
  box.style.height = 'auto';
  box.style.height = `${box.scrollHeight}px`;
}

function scrollView(view) {
  view.scroller.scrollTop = view.scroller.scrollHeight;
}

function message(role, text = '', view = mainView, id = null) {
  if (view === mainView) $('welcome').hidden = true;
  if (view === threadView) $('thread-empty').hidden = true;
  const box = node('article', undefined, `message ${role}`);
  if (id) box.dataset.messageId = String(id);
  if (role === 'assistant') box.append(node('div', 'SOURCEROOM', 'message-label'));
  const body = node('div', text, 'message-body');
  body.dir = 'auto';
  box.append(body);
  view.container.append(box);
  scrollView(view);
  return {box, body};
}

function userMessage(text, view, id) {
  const {box} = message('user', text, view, id);
  addActions(box, {content: text}, view);
  return box;
}

async function loadHistory() {
  if (!activeChat) return;
  const version = ++historyRequest;
  const [messages, threads] = await Promise.all([
    (await api(`/api/history?conversation_id=${encodeURIComponent(activeChat)}`)).json(),
    (await api(`/api/conversations/${encodeURIComponent(activeChat)}/threads`)).json(),
  ]);
  if (version !== historyRequest) return;
  history = messages;
  indexThreads(threads);
  $('messages').replaceChildren();
  $('welcome').hidden = history.length > 0;
  const last = [...history].reverse().find(m => m.role === 'assistant');
  if (last?.preferences) {
    const p = last.preferences;
    $('language').value = p.language === 'Auto: match my question' ? '' : p.language || '';
    $('rerank').checked = p.rerank !== false;
    selected.clear();
    for (const id of p.source_ids || []) selected.add(id);
  }
  for (const m of history) {
    if (m.role === 'user') userMessage(m.content, mainView, m.id);
    else finishMessage(message('assistant', m.content, mainView, m.id).box, m, mainView);
  }
  renderThreadChips();
}

// ---------------------------------------------------------------------------
// Threads: a side discussion about one message, or a selected part of it
// ---------------------------------------------------------------------------

function indexThreads(threads) {
  threadsByAnchor = new Map();
  for (const t of threads) {
    if (!threadsByAnchor.has(t.anchor)) threadsByAnchor.set(t.anchor, []);
    threadsByAnchor.get(t.anchor).push(t);
  }
}

function renderThreadChips() {
  for (const old of $('messages').querySelectorAll('.thread-chips')) old.remove();
  for (const [anchor, threads] of threadsByAnchor) {
    const box = $('messages').querySelector(`.message[data-message-id="${anchor}"]`);
    if (!box) continue;
    const row = node('div', undefined, 'thread-chips');
    for (const t of threads) {
      const chip = node('button', undefined, 'thread-chip' + (t.id === thread.id ? ' active' : ''));
      chip.type = 'button';
      const replies = t.replies ? `${t.replies} repl${t.replies === 1 ? 'y' : 'ies'}` : 'New thread';
      chip.append(node('span', '💬', 'action-icon'), node('strong', replies), node('span', t.quote ? `“${t.quote}”` : 'about this message', 'thread-chip-quote'));
      chip.title = t.title;
      chip.onclick = () => openThread(t);
      row.append(chip);
    }
    const actions = box.querySelector('.message-actions');
    if (actions) actions.before(row);
    else box.append(row);
  }
}

async function refreshThreads() {
  if (!activeChat) return;
  indexThreads(await (await api(`/api/conversations/${encodeURIComponent(activeChat)}/threads`)).json());
  renderThreadChips();
}

async function startThread(messageId, quote) {
  hideSelectionButton();
  if (!activeChat || !messageId) return;
  try {
    const created = await (await api(`/api/conversations/${encodeURIComponent(activeChat)}/threads`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message_id: messageId, quote: quote.slice(0, 1000)}),
    })).json();
    await refreshThreads();
    await openThread({...created, replies: 0});
    loadChats().catch(() => {});
  } catch (e) {
    notice(e.message, true);
  }
}

async function openThread(t) {
  thread.id = t.id;
  thread.parent = activeChat;
  thread.anchor = t.anchor;
  const anchor = history.find(m => m.id === t.anchor);
  $('thread-title').textContent = t.title.replace(/^Thread · /, '') || 'Thread';
  $('thread-origin').textContent = t.quote
    ? `Selected from ${anchor?.role === 'user' ? 'your message' : 'a SourceRoom answer'}`
    : `About ${anchor?.role === 'user' ? 'your message' : 'this SourceRoom answer'}`;
  // A selected passage is shown verbatim; a whole answer is shown formatted.
  if (t.quote) $('thread-focus').textContent = t.quote;
  else $('thread-focus').replaceChildren(renderMarkdown(anchor?.content || '', () => {}));
  $('thread-focus').classList.toggle('md', !t.quote);
  document.body.classList.add('thread-open');
  $('thread-panel').hidden = false;
  for (const box of $('messages').querySelectorAll('.message.thread-anchor')) box.classList.remove('thread-anchor');
  $('messages').querySelector(`.message[data-message-id="${t.anchor}"]`)?.classList.add('thread-anchor');
  renderThreadChips();
  const messages = await (await api(`/api/history?conversation_id=${encodeURIComponent(t.id)}`)).json();
  if (thread.id !== t.id) return;
  thread.history = messages;
  $('thread-messages').replaceChildren($('thread-empty'));
  $('thread-empty').hidden = messages.length > 0;
  for (const m of messages) {
    if (m.role === 'user') userMessage(m.content, threadView, m.id);
    else finishMessage(message('assistant', m.content, threadView, m.id).box, m, threadView);
  }
  $('thread-question').focus();
}

function closeThread() {
  thread.id = null;
  thread.history = [];
  document.body.classList.remove('thread-open');
  $('thread-panel').hidden = true;
  for (const box of $('messages').querySelectorAll('.message.thread-anchor')) box.classList.remove('thread-anchor');
  renderThreadChips();
}

// Selecting text inside a message offers "Discuss in thread" for that exact passage.
function hideSelectionButton() {
  $('selection-thread').hidden = true;
}

function selectionTarget() {
  const selection = window.getSelection();
  if (!selection || selection.isCollapsed || !selection.rangeCount) return null;
  const text = selection.toString().trim();
  if (text.length < 3) return null;
  const range = selection.getRangeAt(0);
  const start = range.startContainer.parentElement?.closest('.message[data-message-id]');
  const end = range.endContainer.parentElement?.closest('.message[data-message-id]');
  if (!start || start !== end || !$('messages').contains(start)) return null;
  return {id: Number(start.dataset.messageId), text, rect: range.getBoundingClientRect()};
}

function updateSelectionButton() {
  const target = selectionTarget();
  const button = $('selection-thread');
  if (!target || busy) {
    hideSelectionButton();
    return;
  }
  button.hidden = false;
  const width = button.offsetWidth;
  const left = Math.min(window.innerWidth - width - 8, Math.max(8, target.rect.left + target.rect.width / 2 - width / 2));
  const top = target.rect.top > 52 ? target.rect.top - 44 : target.rect.bottom + 8;
  button.style.left = `${left}px`;
  button.style.top = `${top}px`;
  button.onclick = () => startThread(target.id, target.text);
}

// ---------------------------------------------------------------------------
// Sources
// ---------------------------------------------------------------------------

async function loadSources() {
  if (!activeChat) return;
  sourceRows = await (await api(`/api/sources?conversation_id=${encodeURIComponent(activeChat)}`)).json();
  $('source-count').textContent = String(sourceRows.length);
  $('source-total').textContent = sourceRows.length;
  updateHint();
  const liveIds = new Set(sourceRows.map(s => s.id));
  for (const id of selected) if (!liveIds.has(id)) selected.delete(id);
  $('sources').replaceChildren();
  if (!sourceRows.length) $('sources').append(node('p', 'Files you add to this chat appear here.', 'empty-sources'));
  for (const s of sourceRows) {
    const row = node('div', undefined, 'source');
    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.checked = selected.has(s.id);
    checkbox.disabled = s.status !== 'ready';
    checkbox.setAttribute('aria-label', `Include ${s.name}`);
    checkbox.onchange = () => (checkbox.checked ? selected.add(s.id) : selected.delete(s.id));

    const content = node('div');
    content.append(node('div', s.name, 'source-name'));
    const meta = s.status === 'ready' ? `${s.kind.toUpperCase()} · ${s.chunks} passages` : s.status === 'error' ? s.error : `${s.status}…`;
    content.append(node('div', meta, 'source-meta' + (s.status === 'error' ? ' source-error' : '')));

    const actions = node('div', undefined, 'source-actions');
    if (s.status === 'ready') {
      // A summary is an ordinary Documents question about one source, so it
      // uses one AI request only when clicked.
      const summarize = node('button', 'Summarize', 'summarize-source');
      summarize.type = 'button';
      summarize.title = `Summarize ${s.name} (uses one AI request)`;
      summarize.disabled = busy;
      summarize.onclick = () => summarizeSource(s);
      actions.append(summarize);
    }
    const remove = node('button', '×', 'delete-source');
    remove.title = `Remove ${s.name} from this chat`;
    remove.setAttribute('aria-label', remove.title);
    remove.disabled = ['queued', 'processing'].includes(s.status) || busy;
    remove.onclick = async () => {
      try {
        await api(`/api/sources/${s.id}?conversation_id=${encodeURIComponent(activeChat)}`, {method: 'DELETE'});
        await loadSources();
        await loadHistory();
      } catch (e) {
        notice(e.message, true);
      }
    };
    actions.append(remove);
    row.append(checkbox, content, actions);
    $('sources').append(row);
  }
}

function summarizeSource(source) {
  if (busy) return;
  selected.clear();
  selected.add(source.id);
  $('question').value = `Summarize "${source.name}": the main points, key facts and figures, and anything that needs attention.`;
  sourcePanel(false);
  loadSources().catch(() => {});
  $('chat-form').requestSubmit();
}

async function uploadFiles(files) {
  if (!activeChat) return;
  for (const file of files) {
    if (file.size > 10 * 1024 * 1024) {
      notice(`${file.name}: maximum size is 10 MB.`, true);
      continue;
    }
    const data = new FormData();
    data.append('file', file);
    data.append('conversation_id', activeChat);
    try {
      const result = await (await api('/api/upload', {method: 'POST', body: data})).json();
      notice(result.duplicate ? `${file.name} was uploaded before. It's now available in this chat too.`
        : `Reading ${file.name}. Keep chatting; it will be used as soon as it's ready.`);
    } catch (e) {
      notice(e.message, true);
    }
  }
  $('files').value = '';
  await loadSources();
}

// ---------------------------------------------------------------------------
// Asking a question (NDJSON stream), shared by the main chat and threads
// ---------------------------------------------------------------------------

async function ask(view) {
  if (busy) return;
  const question = view.input.value.trim();
  if (!question) return;
  const conversationId = view.conversation();
  if (!conversationId) {
    notice('Please wait for your chat to load.', true);
    return;
  }
  setBusy(true);
  hideSelectionButton();
  notice('');
  const userBox = userMessage(question, view);
  const {box, body} = message('assistant', '', view);
  const status = node('div', 'Connecting…', 'message-status typing');
  box.append(status);
  let full = '';
  let done = false;
  let evidence = [];
  let frame = 0;
  const draw = () => {
    frame = 0;
    renderAnswer(body, full, () => evidence);
  };
  try {
    const response = await api('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        question,
        conversation_id: conversationId,
        language: $('language').value.trim() || 'Auto: match my question',
        mode: 'auto',
        rerank: $('rerank').checked,
        source_ids: [...selected],
      }),
    });
    view.input.value = '';
    fitInput(view.input);
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    const handle = line => {
      if (!line.trim()) return;
      const data = JSON.parse(line);
      if (data.type === 'status') status.textContent = data.text;
      if (data.type === 'evidence') evidence = data.sources || [];
      if (data.type === 'token') {
        full += data.text;
        status.textContent = 'Writing…';
        // Re-render at most once per animation frame while tokens stream in.
        if (!frame) frame = requestAnimationFrame(draw);
      }
      if (data.type === 'done') {
        done = true;
        if (frame) cancelAnimationFrame(frame);
        status.remove();
        const ids = data.message_ids || {};
        // With the stored IDs known, the new messages can anchor threads.
        if (ids.user) {
          userBox.dataset.messageId = String(ids.user);
          userBox.querySelector('.message-actions')?.remove();
          addActions(userBox, {content: question}, view);
        }
        if (ids.assistant) box.dataset.messageId = String(ids.assistant);
        finishMessage(box, data, view);
        const record = [{role: 'user', content: question, id: ids.user}, {role: 'assistant', content: data.answer, ...data, id: ids.assistant}];
        if (view === mainView) history.push(...record);
        else thread.history.push(...record);
      }
      if (data.type === 'error') throw new Error(data.text);
      scrollView(view);
    };
    while (true) {
      const {value, done: ended} = await reader.read();
      if (ended) break;
      buffer += decoder.decode(value, {stream: true});
      const lines = buffer.split('\n');
      buffer = lines.pop();
      for (const line of lines) handle(line);
    }
    buffer += decoder.decode();
    if (buffer.trim()) handle(buffer);
    if (!done) throw new Error('Connection ended before the answer completed. Please retry.');
  } catch (err) {
    status.textContent = err.message + (full ? ' Partial answer was not saved.' : '');
    status.classList.remove('typing');
    status.classList.add('error-text');
    view.input.value = question;
    fitInput(view.input);
  } finally {
    setBusy(false);
    await loadChats().catch(() => {});
    if (view === threadView) await refreshThreads().catch(() => {});
    scrollView(view);
  }
}

// ---------------------------------------------------------------------------
// Voice
// ---------------------------------------------------------------------------

// Chrome fills the voice list asynchronously; wait briefly for it.
function loadVoices() {
  const voices = speechSynthesis.getVoices();
  if (voices.length) return Promise.resolve(voices);
  return new Promise(resolve => {
    const done = () => resolve(speechSynthesis.getVoices());
    speechSynthesis.addEventListener('voiceschanged', done, {once: true});
    setTimeout(done, 1500);
  });
}

// The answer's script decides the voice language (a Telugu answer gets a Telugu
// voice); otherwise the Voice language preference or the browser language is used.
const SCRIPT_LANGS = [
  [/[\u0900-\u097F]/, 'hi-IN'], [/[\u0C00-\u0C7F]/, 'te-IN'], [/[\u0B80-\u0BFF]/, 'ta-IN'],
  [/[\u0980-\u09FF]/, 'bn-IN'], [/[\u0600-\u06FF]/, 'ar'], [/[\u3040-\u30FF]/, 'ja-JP'],
  [/[\u4E00-\u9FFF]/, 'zh-CN'], [/[\uAC00-\uD7AF]/, 'ko-KR'], [/[\u0400-\u04FF]/, 'ru-RU'],
];

function speechLanguage(text) {
  for (const [pattern, lang] of SCRIPT_LANGS) if (pattern.test(text)) return lang;
  return $('voice-language').value.trim() || navigator.language || 'en-US';
}

function pickVoice(voices, lang) {
  const want = lang.toLowerCase();
  const base = want.split('-')[0];
  return voices.find(v => v.lang.toLowerCase().replace('_', '-') === want)
    || voices.find(v => v.lang.toLowerCase().split(/[-_]/)[0] === base)
    || null;
}

// Long text is spoken in sentence-sized pieces (Chrome stops long utterances early).
function speechPieces(text) {
  const pieces = [];
  for (const sentence of text.match(/[^.!?।\n]+[.!?।]*\s*/g) || [text]) {
    const last = pieces.length - 1;
    if (last >= 0 && pieces[last].length + sentence.length < 220) pieces[last] += sentence;
    else pieces.push(sentence);
  }
  return pieces.map(p => p.trim()).filter(Boolean);
}

let speakingButton = null;

function setSpeaking(button, on) {
  if (!button) return;
  button.querySelector('.action-icon').textContent = on ? '■' : '🔊';
  button.lastChild.textContent = on ? 'Stop' : 'Read aloud';
  button.setAttribute('aria-label', on ? 'Stop reading' : 'Read aloud');
  button.classList.toggle('speaking', on);
}

async function speakText(button, text) {
  if (!('speechSynthesis' in window)) {
    notice('This browser does not support reading aloud.', true);
    return;
  }
  const wasThis = speakingButton === button;
  speechSynthesis.cancel();
  setSpeaking(speakingButton, false);
  speakingButton = null;
  if (wasThis) return;  // second click stops
  // Read the words, not the Markdown symbols or citation IDs.
  const spoken = text.replace(/\[S\d+\]|\[unverified citation\]/g, '').replace(/```[\s\S]*?```/g, ' code block ')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1').replace(/[#*_`>|~]/g, '').replace(/^\s*-{3,}\s*$/gm, '');
  const lang = speechLanguage(spoken);
  const voice = pickVoice(await loadVoices(), lang);
  if (!voice && !lang.toLowerCase().startsWith((navigator.language || 'en').slice(0, 2).toLowerCase())) {
    notice(`No ${lang} voice is installed in this browser, so the default voice is used.`);
  }
  const pieces = speechPieces(spoken);
  speakingButton = button;
  setSpeaking(button, true);
  pieces.forEach((piece, index) => {
    const utterance = new SpeechSynthesisUtterance(piece);
    utterance.lang = voice ? voice.lang : lang;
    if (voice) utterance.voice = voice;
    if (index === pieces.length - 1) {
      utterance.onend = () => {
        if (speakingButton === button) { setSpeaking(button, false); speakingButton = null; }
      };
    }
    utterance.onerror = e => {
      if (e.error === 'canceled' || e.error === 'interrupted') return;
      setSpeaking(button, false);
      speakingButton = null;
      notice('Reading aloud failed in this browser. Try Chrome or Edge.', true);
    };
    speechSynthesis.speak(utterance);
  });
}

const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;

function dictate() {
  if (!Recognition) {
    notice('Browser dictation is unavailable. Type your question or upload audio if server transcription is enabled.', true);
    return;
  }
  if (recording) {
    recognition.stop();
    return;
  }
  recognition = new Recognition();
  recognition.lang = $('voice-language').value || 'en-US';
  recognition.interimResults = false;
  recognition.onresult = e => {
    $('question').value += ($('question').value ? ' ' : '') + e.results[0][0].transcript;
  };
  recognition.onerror = e => notice(`Dictation: ${e.error}. Check microphone permissions and language support.`, true);
  recognition.onend = () => {
    recording = false;
    $('mic').textContent = '◉ Dictate';
  };
  recognition.start();
  recording = true;
  $('mic').textContent = '■ Stop';
  notice('Listening. Browser dictation may send audio to your browser’s speech provider.');
}

async function transcribe(event) {
  const file = event.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append('file', file);
  form.append('language', $('voice-language').value.split('-')[0] || 'auto');
  notice('Transcribing audio…');
  try {
    const result = await (await api('/api/transcribe', {method: 'POST', body: form})).json();
    $('question').value = result.text;
    notice(`Transcribed ${result.language} audio.`);
  } catch (err) {
    notice(err.message, true);
  } finally {
    $('audio').value = '';
  }
}

// ---------------------------------------------------------------------------
// Wiring
// ---------------------------------------------------------------------------

$('files').onchange = e => uploadFiles(e.target.files);
for (const name of ['dragenter', 'dragover']) {
  $('dropzone').addEventListener(name, e => { e.preventDefault(); $('dropzone').classList.add('dragging'); });
}
for (const name of ['dragleave', 'drop']) {
  $('dropzone').addEventListener(name, e => { e.preventDefault(); $('dropzone').classList.remove('dragging'); });
}
$('dropzone').addEventListener('drop', e => uploadFiles(e.dataTransfer.files));

$('url-form').onsubmit = async e => {
  e.preventDefault();
  try {
    await api('/api/web', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({url: $('url').value, conversation_id: activeChat})});
    notice('Reading the web page. It will be used in this chat when it’s ready.');
    $('url').value = '';
    await loadSources();
  } catch (err) {
    notice(err.message, true);
  }
};

document.querySelectorAll('[data-prompt]').forEach(button => {
  button.onclick = () => {
    if (button.id === 'document-suggestion') sourcePanel(true);
    $('question').value = button.dataset.prompt;
    fitInput($('question'));
    $('question').focus();
  };
});

// Text boxes grow with their content up to the CSS max-height.
for (const id of ['question', 'thread-question']) $(id).addEventListener('input', () => fitInput($(id)));

$('chat-form').onsubmit = e => { e.preventDefault(); ask(mainView); };
$('thread-form').onsubmit = e => { e.preventDefault(); ask(threadView); };
for (const [input, form] of [['question', 'chat-form'], ['thread-question', 'thread-form']]) {
  $(input).addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      $(form).requestSubmit();
    }
  });
}

$('clear').onclick = async () => {
  if (busy || !activeChat) return;
  if (threadsByAnchor.size && !confirm('Clear this chat? Its threads will be removed too.')) return;
  try {
    await api(`/api/history?conversation_id=${encodeURIComponent(activeChat)}`, {method: 'DELETE'});
    closeThread();
    await loadHistory();
    await loadChats();
    notice('This chat was cleared. Your other chats are unchanged.');
  } catch (e) {
    notice(e.message, true);
  }
};

$('export').onclick = () => {
  const blob = new Blob([JSON.stringify(history, null, 2)], {type: 'application/json'});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'sourceroom-chat.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};

$('mic').onclick = dictate;
$('audio').onchange = transcribe;
$('new-chat').onclick = newChat;
$('chat-search').oninput = renderChats;
$('sources-toggle').onclick = () => sourcePanel($('source-panel').hidden);
// The + button: upload a document, add a link, or see this chat's files.
function attachMenu(open) {
  $('attach-menu').hidden = !open;
  $('attach').setAttribute('aria-expanded', String(open));
  if (open) $('attach-file').focus();
}
$('attach').onclick = e => {
  e.stopPropagation();
  attachMenu($('attach-menu').hidden);
};
$('attach-file').onclick = () => { attachMenu(false); $('files').click(); };
$('attach-link').onclick = () => { attachMenu(false); sourcePanel(true); $('url').focus(); };
$('attach-manage').onclick = () => { attachMenu(false); sourcePanel(true); };
document.addEventListener('click', e => { if (!e.target.closest('.attach-wrap')) attachMenu(false); });
document.addEventListener('keydown', e => { if (e.key === 'Escape' && !$('attach-menu').hidden) { attachMenu(false); $('attach').focus(); } });
$('sources-close').onclick = () => sourcePanel(false);
$('source-backdrop').onclick = () => sourcePanel(false);
$('menu-toggle').onclick = () => sidebar(!$('sidebar').classList.contains('open'));
$('sidebar-backdrop').onclick = () => sidebar(false);
$('thread-close').onclick = closeThread;
$('viewer-close').onclick = () => $('viewer').close();
$('viewer').addEventListener('click', e => { if (e.target === $('viewer')) $('viewer').close(); });
$('messages').addEventListener('mouseup', () => setTimeout(updateSelectionButton, 0));
$('messages').addEventListener('keyup', e => { if (e.shiftKey) updateSelectionButton(); });
$('selection-thread').addEventListener('mousedown', e => e.preventDefault());  // keep the selection
$('conversation').addEventListener('scroll', hideSelectionButton);
document.addEventListener('mousedown', e => { if (e.target !== $('selection-thread')) hideSelectionButton(); });
document.addEventListener('keydown', e => {
  if (e.key !== 'Escape' || document.querySelector('dialog[open]')) return;
  if (!$('source-panel').hidden) sourcePanel(false);
  else if ($('sidebar').classList.contains('open')) sidebar(false);
  else if (!$('thread-panel').hidden) closeThread();
  hideSelectionButton();
});

$('rename-cancel').onclick = () => $('rename-dialog').close();
$('rename-form').onsubmit = async e => {
  e.preventDefault();
  try {
    await api(`/api/conversations/${renameId}`, {
      method: 'PATCH',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({title: $('rename-title').value.trim()}),
    });
    $('rename-dialog').close();
    await loadChats();
  } catch (err) {
    notice(err.message, true);
  }
};

// Starts (or resumes) the anonymous workspace. When the server sets an access
// code, a new visitor is asked for it once; the session cookie remembers them.
async function openSession(health) {
  try {
    const session = await (await api('/api/session', {method: 'POST'})).json();
    showAccount(session, health);
    return;
  } catch (e) {
    if (/sign in/i.test(e.message)) {
      window.location.replace('/login');
      return new Promise(() => {});
    }
    if (!health.access_code_required) throw e;
  }
  await new Promise(resolve => {
    const dialog = $('access-dialog');
    dialog.addEventListener('cancel', e => e.preventDefault());
    $('access-form').onsubmit = async e => {
      e.preventDefault();
      try {
        await api('/api/session', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({access_code: $('access-code').value}),
        });
        dialog.close();
        resolve();
      } catch (err) {
        $('access-error').textContent = err.message;
        $('access-error').hidden = false;
      }
    };
    dialog.showModal();
    $('access-code').focus();
  });
}

// Sidebar account block: who is signed in, how long chats are kept, sign out/delete.
function showAccount(session, health) {
  const user = session.user;
  $('account-name').textContent = user ? user.name : 'Guest';
  $('account-detail').textContent = user ? user.email : 'Guest workspace';
  $('account-avatar').textContent = (user ? user.name : 'Guest').trim().charAt(0).toUpperCase() || 'G';
  $('retention').textContent = user ? 'Your chats are saved to your account.' : `Guest chats are kept for ${session.retention_days} days.`;
  $('account-signout').hidden = !user;
  $('account-admin').hidden = !(user && user.admin);
  $('account-delete').hidden = !user;
  $('account-signin').hidden = Boolean(user) || !health.google_enabled;
}

$('account-signout').addEventListener('click', async () => {
  await fetch('/auth/logout', {method: 'POST'}).catch(() => {});
  window.location.href = '/';
});

$('account-delete').addEventListener('click', async () => {
  if (!confirm('Delete your account? This permanently removes your chats, threads and files. This cannot be undone.')) return;
  try {
    await api('/api/account', {method: 'DELETE'});
    window.location.href = '/';
  } catch (e) {
    notice(e.message, true);
  }
});

document.addEventListener('click', e => {
  if (!e.target.closest('#account')) $('account').open = false;
});

// Install as an app (PWA). Android/desktop Chrome and Edge offer a real install
// prompt; iPhone and iPad Safari have none, so explain the two taps instead.
let installPrompt = null;
const installed = () => window.matchMedia('(display-mode: standalone)').matches || window.navigator.standalone === true;
const appleMobile = /iphone|ipad|ipod/i.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
$('account-install').hidden = installed() || !appleMobile;
window.addEventListener('beforeinstallprompt', e => {
  e.preventDefault();
  installPrompt = e;
  $('account-install').hidden = installed();
});
window.addEventListener('appinstalled', () => {
  installPrompt = null;
  $('account-install').hidden = true;
  notice('SourceRoom is installed. Open it from your home screen.');
});
$('account-install').addEventListener('click', async () => {
  $('account').open = false;
  if (installPrompt) {
    installPrompt.prompt();
    await installPrompt.userChoice.catch(() => null);
    installPrompt = null;
    return;
  }
  notice(appleMobile
    ? 'In Safari, tap the Share button, then "Add to Home Screen".'
    : 'Use your browser menu and choose "Install app" or "Add to Home screen".');
});

function setConnection(text, state) {
  $('connection').textContent = text;
  $('connection').dataset.state = state;
}

async function start() {
  try {
    const health = await (await api('/api/health')).json();
    await openSession(health);
    document.querySelector('.audio-upload').hidden = !health.server_stt;
    if (health.mcp) mcp = health.mcp;
    setConnection(health.configured ? 'Ready' : 'AI setup needed', health.configured ? 'ok' : 'warn');
    if (!health.configured) notice('Add a Gemini API key on the server or configure a local Ollama model.');
    await loadChats();
    const saved = recalledChat();
    if (conversations.length) await switchChat(conversations.some(c => c.id === saved) ? saved : conversations[0].id);
    else await newChat();
    setInterval(() => { if (!document.hidden) loadSources().catch(() => {}); }, 4000);
  } catch (e) {
    notice(e.message, true);
    setConnection('Offline', 'error');
  }
}

start();
