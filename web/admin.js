// SourceRoom admin dashboard. All text goes through textContent (no HTML sinks).
(() => {
  const $ = id => document.getElementById(id);
  const node = (tag, text, cls) => {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    if (cls) el.className = cls;
    return el;
  };
  const number = n => Number(n || 0).toLocaleString();
  const bytes = n => {
    if (!n) return '0 MB';
    const mb = n / 1024 / 1024;
    return mb >= 1024 ? `${(mb / 1024).toFixed(2)} GB` : `${mb < 10 ? mb.toFixed(1) : Math.round(mb)} MB`;
  };
  const ago = seconds => {
    const s = Date.now() / 1000 - seconds;
    if (s < 60) return 'just now';
    if (s < 3600) return `${Math.floor(s / 60)} min ago`;
    if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
    if (s < 86400 * 30) return `${Math.floor(s / 86400)} d ago`;
    return new Date(seconds * 1000).toLocaleDateString();
  };
  const date = seconds => new Date(seconds * 1000).toLocaleDateString(undefined, {day: 'numeric', month: 'short', year: 'numeric'});

  async function api(path, options = {}) {
    const response = await fetch(path, {credentials: 'same-origin', ...options});
    if (response.status === 404 && path.startsWith('/api/admin/overview')) {
      window.location.replace('/app');
      throw new Error('Not an admin account.');
    }
    if (!response.ok) {
      let message = `Request failed (${response.status}).`;
      try { message = (await response.json()).detail || message; } catch {}
      throw new Error(message);
    }
    return response.json();
  }

  function showError(message) {
    $('admin-error').textContent = message;
    $('admin-error').hidden = !message;
  }

  // --- Overview -------------------------------------------------------------

  function meter(id, used, limit, unit) {
    const fill = $(id);
    const text = $(id + '-text');
    const note = $(id + '-note');
    if (!limit) {
      fill.parentElement.hidden = true;
      text.textContent = unit === 'bytes' ? bytes(used) : number(used);
      note.textContent = 'No fixed limit with local storage.';
      return;
    }
    const share = Math.min(1, used / limit);
    fill.parentElement.hidden = false;
    fill.style.setProperty('--fill', `${(share * 100).toFixed(1)}%`);
    const near = share >= 0.85;
    fill.parentElement.classList.toggle('near', near);
    text.textContent = unit === 'bytes' ? `${bytes(used)} of ${bytes(limit)}` : `${number(used)} of ${number(limit)}`;
    note.textContent = near ? '⚠ Near the limit' : `${Math.round(share * 100)}% used`;
    note.classList.toggle('warn', near);
  }

  function drawBars(daily) {
    const bars = $('bars');
    const axis = $('bar-axis');
    bars.replaceChildren();
    axis.replaceChildren();
    const peak = Math.max(...daily.map(d => d.questions));
    if (!peak) {
      bars.append(node('p', 'No questions in the last 14 days.', 'bars-empty'));
    }
    daily.forEach((d, i) => {
      const label = new Date(d.day + 'T00:00:00Z').toLocaleDateString(undefined, {day: 'numeric', month: 'short', timeZone: 'UTC'});
      const column = node('div', undefined, 'bar-col');
      column.tabIndex = 0;
      column.setAttribute('aria-label', `${label}: ${d.questions} questions, ${d.ai_calls} AI calls`);
      const bar = node('span', undefined, 'bar');
      bar.style.setProperty('--h', peak ? `${(d.questions / peak) * 100}%` : '0%');
      if (d.questions === peak && peak) column.append(node('span', number(d.questions), 'bar-peak'));
      const tip = node('span', undefined, 'bar-tip');
      tip.append(node('strong', label), node('span', `${number(d.questions)} questions`), node('span', `${number(d.ai_calls)} AI calls`));
      column.append(bar, tip);
      bars.append(column);
      axis.append(node('span', i === 0 || i === daily.length - 1 || i === Math.floor(daily.length / 2) ? label : ''));
    });
    const table = $('daily-table');
    table.replaceChildren();
    for (const d of [...daily].reverse()) {
      const row = node('tr');
      row.append(node('td', d.day), node('td', number(d.questions)), node('td', number(d.ai_calls)));
      table.append(row);
    }
  }

  const resetsIn = seconds => {
    if (!seconds) return 'at midnight US Pacific time';
    const h = Math.floor(seconds / 3600), m = Math.floor(seconds % 3600 / 60);
    return `in ${h ? `${h} h ` : ''}${m} min`;
  };

  function showAiStatus(o) {
    const ai = o.ai_status || {};
    let text = '';
    if (o.daily_limit && o.ai_calls_today >= o.daily_limit) {
      text = `⚠ SourceRoom's own daily limit of ${number(o.daily_limit)} AI calls is reached, so users see a "limit reached" message. It resets at 00:00 UTC. Raise DAILY_MODEL_CALLS to allow more.`;
    } else if (ai.state === 'exhausted') {
      text = `⚠ Gemini's free daily quota is used up${ai.fallback_model ? ' for both the main and the backup model' : ''}. Users see a "limit reached" message until it resets ${resetsIn(ai.resets_in_seconds)}.`;
    } else if (ai.state === 'fallback') {
      text = `Gemini's free daily quota for ${ai.model} is used up, so answers now come from the backup model ${ai.fallback_model}. Back to normal ${resetsIn(ai.resets_in_seconds)}.`;
    } else if (ai.state === 'busy') {
      text = "Gemini's per-minute limit was hit in the last 2 minutes. Requests are retried automatically; users may see a short wait.";
    }
    $('ai-banner').textContent = text;
    $('ai-banner').hidden = !text;
    $('ai-banner').classList.toggle('warn', text.startsWith('⚠'));
  }

  function showOverview(o) {
    $('t-accounts').textContent = number(o.accounts);
    $('t-accounts-note').textContent = `+${number(o.new_accounts_7d)} this week · limit ${number(o.max_users)}`;
    $('t-active').textContent = number(o.active_1d);
    $('t-active-note').textContent = `${number(o.active_7d)} this week`;
    $('t-chats').textContent = number(o.chats);
    $('t-chats-note').textContent = `${number(o.threads)} threads`;
    $('t-questions').textContent = number(o.questions);
    $('t-files').textContent = number(o.files);
    $('t-files-note').textContent = `${number(o.passages)} passages`;
    drawBars(o.daily);
    meter('m-ai', o.ai_calls_today, o.daily_limit, 'count');
    meter('m-db', o.database_bytes, o.database_limit_bytes, 'bytes');
    meter('m-files', o.stored_file_bytes, o.file_budget_bytes, 'bytes');
    showAiStatus(o);
    const ai = o.ai_status || {};
    const facts = $('facts');
    facts.replaceChildren();
    for (const [term, value] of [
      ['Storage', o.storage === 'postgres' ? 'Neon Postgres (permanent)' : 'Local SQLite file'],
      ['AI model', `${o.model} (${o.provider})`],
      ['Backup AI model', ai.fallback_model ? `${ai.fallback_model} · used ${number(ai.fallback_calls_today)}× today` : 'None set'],
      ['AI status', {ok: 'Normal', busy: 'Busy (per-minute limit)', fallback: 'Using backup model', exhausted: 'Out of free quota'}[ai.state] || 'Normal'],
      ['Guest workspaces', number(o.guests)],
      ['Suspended accounts', number(o.suspended)],
    ]) {
      facts.append(node('dt', term), node('dd', value));
    }
  }

  // --- Users ----------------------------------------------------------------

  function statusChips(u) {
    const cell = node('td', undefined, 'status');
    const chips = [];
    if (u.you) chips.push(['You', 'chip you']);
    if (u.admin) chips.push(['Admin', 'chip admin']);
    if (u.suspended) chips.push(['Suspended', 'chip suspended']);
    else chips.push(u.signed_in ? ['Signed in', 'chip on'] : ['Signed out', 'chip off']);
    for (const [text, cls] of chips) cell.append(node('span', text, cls));
    return cell;
  }

  function actionButton(label, cls, onClick, disabled) {
    const button = node('button', label, `row-action ${cls}`);
    button.type = 'button';
    button.disabled = Boolean(disabled);
    button.onclick = onClick;
    return button;
  }

  async function act(u, verb, question, request) {
    if (question && !confirm(question)) return;
    try {
      await api(request.path, {method: request.method});
      showError('');
      await load();
    } catch (e) {
      showError(`${verb} failed: ${e.message}`);
    }
  }

  function showUsers(rows) {
    const body = $('users');
    body.replaceChildren();
    $('user-count').textContent = `(${rows.length})`;
    $('no-users').hidden = rows.length > 0;
    for (const u of rows) {
      const row = node('tr');
      if (u.suspended) row.className = 'is-suspended';
      const who = node('td', undefined, 'who');
      who.append(node('span', (u.name || u.email).trim().charAt(0).toUpperCase(), 'who-avatar'));
      const names = node('span', undefined, 'who-text');
      names.append(node('strong', u.name || '—'), node('span', u.email));
      who.append(names);
      const joined = node('td', date(u.created));
      joined.dataset.label = 'Joined';
      const last = node('td', ago(u.last_login));
      last.dataset.label = 'Last sign-in';
      last.title = new Date(u.last_login * 1000).toLocaleString();
      const cells = [['Chats', u.chats], ['Questions', u.questions], ['Files', u.files]].map(([label, value]) => {
        const cell = node('td', number(value), 'num');
        cell.dataset.label = label;
        return cell;
      });
      const id = encodeURIComponent(u.id);
      const actions = node('td', undefined, 'actions');
      actions.append(
        actionButton('Sign out', '', () => act(u, 'Sign out', null, {path: `/api/admin/users/${id}/sign-out`, method: 'POST'}), u.you || !u.signed_in),
        u.suspended
          ? actionButton('Restore', '', () => act(u, 'Restore', `Let ${u.email} sign in again?`, {path: `/api/admin/users/${id}/restore`, method: 'POST'}), u.you)
          : actionButton('Suspend', 'warn', () => act(u, 'Suspend', `Suspend ${u.email}? They'll be signed out and can't sign in until you restore them.`, {path: `/api/admin/users/${id}/suspend`, method: 'POST'}), u.you),
        actionButton('Delete', 'danger', () => act(u, 'Delete', `Permanently delete ${u.email} and all their chats and files? This can't be undone.`, {path: `/api/admin/users/${id}`, method: 'DELETE'}), u.you),
      );
      row.append(who, joined, last, ...cells, statusChips(u), actions);
      body.append(row);
    }
  }

  // --- Loading --------------------------------------------------------------

  let searchTimer = 0;

  async function loadUsers() {
    const search = $('user-search').value.trim();
    showUsers(await api('/api/admin/users' + (search ? `?search=${encodeURIComponent(search)}` : '')));
  }

  async function load() {
    try {
      const [overview, me] = await Promise.all([api('/api/admin/overview'), api('/api/me')]);
      showOverview(overview);
      if (me.user) $('admin-who').textContent = me.user.email;
      await loadUsers();
      $('updated').textContent = `Updated ${new Date().toLocaleTimeString()}`;
      showError('');
    } catch (e) {
      showError(e.message);
    }
  }

  $('refresh').onclick = load;
  $('backup').addEventListener('click', () => {
    $('backup').textContent = 'Preparing backup…';
    setTimeout(() => { $('backup').textContent = 'Download backup'; }, 6000);
  });
  $('user-search').addEventListener('input', () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => loadUsers().catch(e => showError(e.message)), 250);
  });
  load();
  setInterval(() => { if (!document.hidden) load(); }, 60000);
})();
