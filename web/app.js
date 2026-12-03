'use strict';
const $ = id => document.getElementById(id);
let busy = false, history = [], sourceRows = [], recording = false, recognition;
let conversations = [], activeChat = null, historyRequest = 0, renameId = null, mcp = {enabled:false, name:''};
const selected = new Set();
function rememberChat(id) { try { localStorage.setItem('sourceroom-chat', id); } catch {} }
function recalledChat() { try { return localStorage.getItem('sourceroom-chat'); } catch { return null; } }
function sourcePanel(open) { $('source-panel').hidden=!open; $('source-backdrop').hidden=!open; $('sources-toggle').setAttribute('aria-expanded',String(open)); if(open)$('sources-close').focus(); }
function sidebar(open) { $('sidebar').classList.toggle('open',open);$('sidebar-backdrop').hidden=!open;$('menu-toggle').setAttribute('aria-expanded',String(open)); }
function modeChanged() { const doc=$('mode').value!=='chat';$('mode-hint').textContent=doc?($('mode').value==='research'?(mcp.enabled?`Deeper research across your sources and ${mcp.name} docs (via MCP).`:'Deeper research across your selected sources.'):'Answers grounded in your selected sources.'):'Just ask. No documents needed.';$('question').placeholder=doc?'Ask about your sources…':'Message SourceRoom…'; }
function renderChats() {
  const query=$('chat-search').value.toLocaleLowerCase();$('chat-list').replaceChildren();let lastGroup='';
  for(const chat of conversations.filter(c=>c.title.toLocaleLowerCase().includes(query))) {
    const group=new Date(chat.updated*1000).toDateString()===new Date().toDateString()?'Today':'Earlier';
    if(group!==lastGroup){$('chat-list').append(node('div',group,'chat-group'));lastGroup=group;}
    const row=node('div',undefined,'chat-row'+(chat.id===activeChat?' active':''));
    const open=node('button',chat.title,'chat-open');open.title=chat.title;open.disabled=busy;open.setAttribute('aria-current',String(chat.id===activeChat));open.onclick=()=>switchChat(chat.id);
    const options=node('div',undefined,'chat-options');
    const rename=node('button','✎');rename.title='Rename chat';rename.setAttribute('aria-label',`Rename ${chat.title}`);rename.disabled=busy;
    rename.onclick=()=>{renameId=chat.id;$('rename-title').value=chat.title;$('rename-dialog').showModal();$('rename-title').focus();};
    const remove=node('button','×');remove.title='Delete chat';remove.setAttribute('aria-label',`Delete ${chat.title}`);remove.disabled=busy;
    remove.onclick=async()=>{if(!confirm(`Delete "${chat.title}" and its messages?`))return;try{await api(`/api/conversations/${chat.id}`,{method:'DELETE'});await loadChats();if(activeChat===chat.id){if(conversations.length)await switchChat(conversations[0].id);else await newChat();}}catch(e){notice(e.message,true);}};
    options.append(rename,remove);row.append(open,options);$('chat-list').append(row);
  }
  if(!$('chat-list').children.length)$('chat-list').append(node('p',query?'No matching chats.':'Your conversations will appear here.','no-chats'));
}
async function loadChats(){conversations=await(await api('/api/conversations')).json();renderChats();$('chat-title').textContent=conversations.find(c=>c.id===activeChat)?.title||'New chat';}
async function switchChat(id){if(busy)return;activeChat=id;rememberChat(id);selected.clear();$('question').value='';$('mode').value='chat';modeChanged();notice('');sidebar(false);renderChats();$('chat-title').textContent=conversations.find(c=>c.id===id)?.title||'New chat';await loadHistory();await loadSources();}
async function newChat(){if(busy)return;try{const chat=await(await api('/api/conversations',{method:'POST'})).json();await loadChats();await switchChat(chat.id);$('question').focus();}catch(e){notice(e.message,true);}}
function notice(text, error=false) { $('notice').textContent=text; $('notice').className='notice'+(error?' error':''); $('notice').hidden=!text; }
async function api(path, options={}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let message = await response.text();
    try { const parsed=JSON.parse(message); message=typeof parsed.detail==='string'?parsed.detail:'The request was invalid.'; } catch {}
    throw new Error(message || `Request failed (${response.status}).`);
  }
  return response;
}
function node(tag, text, className) { const n=document.createElement(tag); if(text!==undefined)n.textContent=text; if(className)n.className=className; return n; }
function scrollChat() { $('conversation').scrollTop=$('conversation').scrollHeight; }
function message(role, text='') {
  $('welcome').hidden=true;
  const box=node('article',undefined,`message ${role}`);
  if(role==='assistant') box.append(node('div','SOURCEROOM','message-label'));
  const body=node('div',text,'message-body'); body.dir='auto'; box.append(body);
  $('messages').append(box); scrollChat(); return {box,body};
}
function addEvidence(box, sources, title) {
  if(!sources?.length)return;
  const detail=node('details',undefined,'evidence'); detail.append(node('summary',`${title} · ${sources.length}`));
  for(const s of sources) {
    const item=node('div',undefined,'evidence-item');
    const a=node('a',`[${s.citation}] ${s.name}${s.kind==='pdf'?` · page ${s.page}`:''}`);
    const url=s.kind==='web'?s.url:s.preview;
    // Never render model-generated HTML or javascript URLs.
    if(url && (url.startsWith('/api/sources/') || /^https?:\/\//i.test(url))) {a.href=url;a.target='_blank';a.rel='noopener noreferrer';}
    item.append(a);if(s.kind==='repository')item.append(node('p',`External documentation via MCP · untrusted${s.note?' · '+s.note:''}${s.truncated?' · excerpt truncated':''}`,'message-status'));
    item.append(node('p',s.excerpt));detail.append(item);
  }
  box.append(detail);
}
function finishMessage(box, data) {
  addEvidence(box,data.sources,'Cited sources');
  addEvidence(box,data.retrieved,'Retrieved evidence');
  if(data.citation_warning)box.append(node('p',data.citation_warning,'message-status error-text'));
  if(data.external_notice)box.append(node('p',data.external_notice,'message-status'));
  const m=data.metrics;
  if(m)box.append(node('div',`${m.cached?'Cached · ':''}${m.first_token_ms===null?'':`First token ${(m.first_token_ms/1000).toFixed(2)}s · `}Retrieval ${(m.retrieval_ms/1000).toFixed(2)}s · ${m.route}${m.reranked?' · Reranked':''}`,'metrics'));
  if(m?.warning)box.append(node('p',m.warning,'message-status'));
  const speak=node('button','Listen','quiet');speak.type='button';speak.addEventListener('click',()=>speakText(data.answer||data.content));box.append(speak);
}
async function loadHistory() {
  if(!activeChat)return;const version=++historyRequest;
  const messages=await(await api(`/api/history?conversation_id=${encodeURIComponent(activeChat)}`)).json();if(version!==historyRequest)return;
  history=messages;$('messages').replaceChildren();$('welcome').hidden=history.length>0;
  const last=[...history].reverse().find(m=>m.role==='assistant');
  if(last?.preferences){const p=last.preferences;$('mode').value=p.mode||'chat';$('language').value=p.language==='Auto: match my question'?'':p.language||'';$('rerank').checked=p.rerank!==false;selected.clear();for(const id of p.source_ids||[])selected.add(id);}
  else if(last?.metrics?.route)$('mode').value=last.metrics.route==='general chat'?'chat':last.metrics.route.includes('planned')?'research':'fast';
  modeChanged();
  for(const m of history) {const {box}=message(m.role,m.content);if(m.role==='assistant')finishMessage(box,m);}
}
async function loadSources() {
  sourceRows=await (await api('/api/sources')).json();$('source-count').textContent=`${sourceRows.length} / 12`;$('source-total').textContent=sourceRows.length;
  const liveIds=new Set(sourceRows.map(s=>s.id));for(const id of selected)if(!liveIds.has(id))selected.delete(id);
  $('sources').replaceChildren();
  if(!sourceRows.length)$('sources').append(node('p','Your sources will appear here.','empty-sources'));
  for(const s of sourceRows) {
    const row=node('div',undefined,'source');const checkbox=document.createElement('input');checkbox.type='checkbox';checkbox.checked=selected.has(s.id);checkbox.disabled=s.status!=='ready';checkbox.setAttribute('aria-label',`Include ${s.name}`);checkbox.onchange=()=>checkbox.checked?selected.add(s.id):selected.delete(s.id);
    const content=node('div');content.append(node('div',s.name,'source-name'));
    content.append(node('div',s.status==='ready'?`${s.kind.toUpperCase()} · ${s.chunks} passages`:s.status==='error'?s.error:`${s.status}…`,'source-meta'+(s.status==='error'?' source-error':'')));
    const remove=node('button','×','delete-source');remove.title=`Remove ${s.name}`;remove.setAttribute('aria-label',remove.title);remove.disabled=['queued','processing'].includes(s.status)||busy;
    remove.onclick=async()=>{try{await api(`/api/sources/${s.id}`,{method:'DELETE'});await loadSources();await loadHistory();}catch(e){notice(e.message,true);}};
    row.append(checkbox,content,remove);$('sources').append(row);
  }
}
async function uploadFiles(files) {
  $('mode').value='fast';modeChanged();
  for(const file of files) {
    if(file.size>10*1024*1024){notice(`${file.name}: maximum size is 10 MB.`,true);continue;}
    const data=new FormData();data.append('file',file);data.append('visual',$('visual').checked);
    try{const result=await (await api('/api/upload',{method:'POST',body:data})).json();notice(result.duplicate?`${file.name} is already in this workspace.`:`Processing ${file.name}. You can keep adding sources.`);}catch(e){notice(e.message,true);}
  }
  $('files').value='';await loadSources();
}
$('files').onchange=e=>uploadFiles(e.target.files);
for(const event of ['dragenter','dragover'])$('dropzone').addEventListener(event,e=>{e.preventDefault();$('dropzone').classList.add('dragging');});
for(const event of ['dragleave','drop'])$('dropzone').addEventListener(event,e=>{e.preventDefault();$('dropzone').classList.remove('dragging');});
$('dropzone').addEventListener('drop',e=>uploadFiles(e.dataTransfer.files));
$('url-form').onsubmit=async e=>{e.preventDefault();try{await api('/api/web',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({url:$('url').value})});notice('Webpage queued for extraction.');$('url').value='';await loadSources();}catch(err){notice(err.message,true);}};
document.querySelectorAll('[data-prompt]').forEach(button=>button.onclick=()=>{if(button.id==='document-suggestion'){$('mode').value='fast';modeChanged();sourcePanel(true);}$('question').value=button.dataset.prompt;$('question').focus();});
$('chat-form').onsubmit=async e=>{
  e.preventDefault();if(busy)return;const question=$('question').value.trim();if(!question)return;
  if(!activeChat){notice('Please wait for your chat to load.',true);return;}
  if($('mode').value!=='chat'&&!($('mode').value==='research'&&mcp.enabled)&&!sourceRows.some(s=>s.status==='ready')){notice('Add a source for document questions, or choose Chat to talk normally.',true);sourcePanel(true);return;}
  busy=true;$('send').disabled=true;notice('');message('user',question);const {box,body}=message('assistant');const status=node('div','Connecting…','message-status');box.append(status);let full='',done=false;
  $('new-chat').disabled=true;renderChats();
  try {
    const response=await api('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question,conversation_id:activeChat,language:$('language').value.trim()||'Auto: match my question',mode:$('mode').value,rerank:$('rerank').checked,source_ids:[...selected]})});
    $('question').value='';const reader=response.body.getReader();const decoder=new TextDecoder();let buffer='';
    function event(line) {if(!line.trim())return;const data=JSON.parse(line);if(data.type==='status')status.textContent=data.text;if(data.type==='token'){full+=data.text;body.textContent=full;status.textContent='Writing…';}if(data.type==='done'){done=true;body.textContent=data.answer;status.remove();finishMessage(box,data);history.push({role:'user',content:question},{role:'assistant',content:data.answer,...data});}if(data.type==='error')throw new Error(data.text);scrollChat();}
    while(true){const {value,done:ended}=await reader.read();if(ended)break;buffer+=decoder.decode(value,{stream:true});const lines=buffer.split('\n');buffer=lines.pop();for(const line of lines)event(line);}
    buffer+=decoder.decode();if(buffer.trim())event(buffer);if(!done)throw new Error('Connection ended before the answer completed. Please retry.');
  }catch(err){status.textContent=err.message+(full?' Partial answer was not saved.':'');status.classList.add('error-text');$('question').value=question;}
  finally{busy=false;$('send').disabled=false;$('new-chat').disabled=false;await loadChats().catch(()=>{});scrollChat();}
};
$('question').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();$('chat-form').requestSubmit();}});
$('clear').onclick=async()=>{if(busy||!activeChat)return;try{await api(`/api/history?conversation_id=${encodeURIComponent(activeChat)}`,{method:'DELETE'});await loadHistory();notice('This chat was cleared. Your other chats are unchanged.');}catch(e){notice(e.message,true);}};
$('export').onclick=()=>{const blob=new Blob([JSON.stringify(history,null,2)],{type:'application/json'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='sourceroom-chat.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
function speakText(text){if(!('speechSynthesis'in window)){notice('This browser does not support text-to-speech.',true);return;}speechSynthesis.cancel();const lang=$('voice-language').value.trim()||'en-US';const voices=speechSynthesis.getVoices();const voice=voices.find(v=>v.lang.toLowerCase()===lang.toLowerCase())||voices.find(v=>v.lang.split('-')[0]===lang.split('-')[0]);if(!voice){notice(`No installed voice found for ${lang}. Choose a supported voice language.`,true);return;}const utterance=new SpeechSynthesisUtterance(text.replace(/\[S\d+\]/g,''));utterance.lang=lang;utterance.voice=voice;speechSynthesis.speak(utterance);notice('Playing answer. Click Listen again to restart.');}
const Recognition=window.SpeechRecognition||window.webkitSpeechRecognition;
$('mic').onclick=()=>{if(!Recognition){notice('Browser dictation is unavailable. Type your question or upload audio if server transcription is enabled.',true);return;}if(recording){recognition.stop();return;}recognition=new Recognition();recognition.lang=$('voice-language').value||'en-US';recognition.interimResults=false;recognition.onresult=e=>{$('question').value+=($('question').value?' ':'')+e.results[0][0].transcript;};recognition.onerror=e=>notice(`Dictation: ${e.error}. Check microphone permissions and language support.`,true);recognition.onend=()=>{recording=false;$('mic').textContent='◉ Dictate';};recognition.start();recording=true;$('mic').textContent='■ Stop';notice('Listening. Browser dictation may send audio to your browser’s speech provider.');};
$('audio').onchange=async e=>{const file=e.target.files[0];if(!file)return;const form=new FormData();form.append('file',file);form.append('language',$('voice-language').value.split('-')[0]||'auto');notice('Transcribing audio…');try{const result=await(await api('/api/transcribe',{method:'POST',body:form})).json();$('question').value=result.text;notice(`Transcribed ${result.language} audio.`);}catch(err){notice(err.message,true);}finally{$('audio').value='';}};
$('new-chat').onclick=newChat;$('chat-search').oninput=renderChats;$('mode').onchange=modeChanged;
$('sources-toggle').onclick=()=>sourcePanel($('source-panel').hidden);$('attach').onclick=()=>sourcePanel(true);$('sources-close').onclick=()=>sourcePanel(false);$('source-backdrop').onclick=()=>sourcePanel(false);
$('menu-toggle').onclick=()=>sidebar(!$('sidebar').classList.contains('open'));$('sidebar-backdrop').onclick=()=>sidebar(false);
document.addEventListener('keydown',e=>{if(e.key==='Escape'){sourcePanel(false);sidebar(false);}});
$('rename-cancel').onclick=()=>$('rename-dialog').close();$('rename-form').onsubmit=async e=>{e.preventDefault();try{await api(`/api/conversations/${renameId}`,{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify({title:$('rename-title').value.trim()})});$('rename-dialog').close();await loadChats();}catch(err){notice(err.message,true);}};
async function start(){try{await api('/api/session',{method:'POST'});const health=await(await api('/api/health')).json();document.querySelector('.audio-upload').hidden=!health.server_stt;if(health.mcp)mcp=health.mcp;$('connection').textContent=health.configured?'Ready to chat':'AI setup needed';if(!health.configured)notice('Add a Gemini API key on the server or configure a local Ollama model.');await loadChats();const saved=recalledChat();if(conversations.length)await switchChat(conversations.some(c=>c.id===saved)?saved:conversations[0].id);else await newChat();setInterval(()=>{if(!document.hidden)loadSources().catch(()=>{});},4000);}catch(e){notice(e.message,true);$('connection').textContent='Disconnected';}}
start();
