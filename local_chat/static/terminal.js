'use strict';
const $ = id => document.getElementById(id);
const question = $('question'), prompt = $('prompt'), transcript = $('transcript');
let session = null, busy = false;
const status = (message, kind='') => { const el=$('status'); el.textContent=message; el.hidden=kind==='ready'||message==='processing question...'; el.classList.toggle('error',kind==='error'); };
const scroll = () => { const box = $('console'); box.scrollTop = box.scrollHeight; };
function controls() {
  question.disabled = busy || !session;
  $('send').disabled = busy || !session;
  $('clear').disabled = busy;
  $('pending').hidden = !busy || !session;
  prompt.hidden = busy || !session;
}
function resize() { question.style.height = 'auto'; question.style.height = Math.min(question.scrollHeight,180) + 'px'; }
async function request(path, data) {
  const options = data === undefined ? {headers: session ? {'X-Chat-Session':session} : {}} : { method:'POST', headers:{'Content-Type':'application/json', ...(session ? {'X-Chat-Session':session} : {})}, body:JSON.stringify(data) };
  const response = await fetch(path, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof payload.error === 'string' ? payload.error : 'Local server request failed.');
  return payload;
}
function node(tag, className, text) { const el=document.createElement(tag); el.className=className; if(text!==undefined)el.textContent=text;return el; }
function appendText(parent, text) {
  // Only DOM text nodes, strong elements and safe HTTPS links. Never HTML parsing.
  const tokens = text.split(/(https:\/\/[^\s<>]+|\*\*[^*\n]+\*\*|_General information only, not medical advice\._)/g);
  for (const token of tokens) {
    if (token.startsWith('https://')) {
      try {
        const url=new URL(token);
        if(url.protocol==='https:' && !url.username && !url.password) {
          const a=node('a','',token);a.href=url.href;a.target='_blank';a.rel='noopener noreferrer';parent.append(a);continue;
        }
      } catch (_) { /* display malformed URLs as plain text */ }
    }
    if(token === '_General information only, not medical advice._') parent.append(node('em','medical-disclaimer',token.slice(1,-1)));
    else if(token.startsWith('**') && token.endsWith('**') && token.length>4) parent.append(node('strong','',token.slice(2,-2)));
    else parent.append(document.createTextNode(token));
  }
}
function showAnswer(turn, action, text) {
  const safe = ['answer','redirect','refuse','emergency','no_support','error'].includes(action) ? action : 'error';
  const answer=node('div',`answer ${safe}`);answer.append(node('span',`action ${safe}`,'medbot>'));
  const content=node('div','response-text');appendText(content,text);answer.append(content);turn.append(answer);
}
async function initialize() {
  busy=true;controls();
  try {
    await request('/api/status');
    const result=await request('/api/session',{});session=result.session;
    void refreshUsage();
    status('ready — guarded medical pipeline online','ready');
  } catch (_) {status('Unable to connect. Check the server terminal, then clear to retry.','error');}
  finally {busy=false;controls();if(session)question.focus();}
}
prompt.addEventListener('submit',async event=>{
  event.preventDefault();if(busy||!session)return;
  const text=question.value.trim();if(!text)return;
  const turn=node('article','turn');const line=node('div','user-line');line.append(node('span','user-prefix','you>'),node('span','',text));turn.append(line);transcript.append(turn);
  question.value='';resize();busy=true;controls();status('processing question...');scroll();
  try {
    const data=await request('/api/chat',{question:text});
    showAnswer(turn,data.action,data.text);status('ready — guarded medical pipeline online','ready');
  } catch (error) {
    showAnswer(turn,'error',error instanceof Error ? error.message : 'Request failed.');
    status('ready','ready');
  } finally {busy=false;controls();question.focus();scroll();void refreshUsage();}
});
question.addEventListener('input',resize);
question.addEventListener('keydown',event=>{if(event.key==='Enter'&&!event.shiftKey&&!event.isComposing){event.preventDefault();prompt.requestSubmit();}});
$('clear').addEventListener('click',async()=>{
  if(busy)return;busy=true;controls();
  try {
    if(session)await request('/api/clear',{});
    session=null;transcript.replaceChildren();question.value='';resize();
    await request('/api/status');
    session=(await request('/api/session',{})).session;status('ready — new session','ready');void refreshUsage();
  } catch (_) {status('Could not clear session. Try again or reload this tab.','error');}
  finally {busy=false;controls();if(session)question.focus();scroll();}
});
let usagePending=false, retryDeadline=null;
const panel=$('usage-panel'), toggle=$('usage-toggle');
function setUsageOpen(open, restoreFocus=false) {
  panel.hidden=!open; toggle.setAttribute('aria-expanded',String(open));
  try { localStorage.setItem('medbot-usage-open',open?'1':'0'); } catch (_) {}
  if(restoreFocus)toggle.focus();
  if(open)void refreshUsage();
}
try {if(localStorage.getItem('medbot-usage-open')==='0')setUsageOpen(false);} catch (_) {}
toggle.addEventListener('click',()=>setUsageOpen(panel.hidden));
$('usage-close').addEventListener('click',()=>setUsageOpen(false,true));
function tickRetry(){
  if(retryDeadline===null)return;
  const n=Math.max(0,Math.ceil((retryDeadline-performance.now())/1000));
  $('provider-retry').textContent=n?'Retry in '+Math.floor(n/60)+':'+String(n%60).padStart(2,'0'):'Retry window elapsed; quota unconfirmed';
  if(!n){retryDeadline=null;$('provider-age').textContent=$('provider-age').textContent.replace('Last reported','Historical reading');}
}
function renderProvider(p){
  retryDeadline=null;
  const valid=Number.isSafeInteger(p.limit)&&p.limit>0&&Number.isSafeInteger(p.used)&&p.used>=0;
  const pct=valid?100*p.used/p.limit:0,level=valid?(pct>=90?'high':pct>=70?'warn':''):'';
  $('provider-percent').textContent=valid?pct.toFixed(2)+'%':'--';
  $('provider-percent').dataset.level=level;$('provider-bar').value=Math.min(100,pct);$('provider-bar').dataset.level=level;
  $('provider-count').textContent=valid?fmt(p.used)+' / '+fmt(p.limit)+' tokens; '+fmt(Math.max(0,p.limit-p.used))+' left at reading':'No provider reading yet';
  $('provider-age').textContent=valid&&Number.isSafeInteger(p.observed_at)?(p.stale?'Historical reading':'Last reported')+': '+new Date(p.observed_at*1000).toLocaleString():'';
  $('provider-retry').textContent='';
  if(valid&&Number.isSafeInteger(p.retry_after_seconds)&&p.retry_after_seconds>0){retryDeadline=performance.now()+p.retry_after_seconds*1000;tickRetry();}
  else if(valid&&p.retry_after_seconds===0)$('provider-retry').textContent='Retry window elapsed; quota unconfirmed';
}
setInterval(tickRetry,1000);
const fmt = n => Number.isSafeInteger(n) && n>=0 ? n.toLocaleString() : '--';
function unknownUsage(message) {
  renderProvider({});
  $('usage-percent').textContent='--'; $('usage-bar').value=0; $('usage-bar').dataset.level='';
  $('usage-count').textContent=message; $('minute-count').textContent='No current reading'; $('process-count').textContent='--';
}
async function refreshUsage() {
  if (!session || usagePending) return;
  usagePending=true;
  const key=session;
  try {
    const d=await request('/api/usage');
    if(key!==session)return;
    if(!d.available){unknownUsage('Usage unavailable');return;}
    const b=d.budget||{}, m=d.minute||{};
    renderProvider(d.provider_daily||{});
    const cap=b.limit, used=b.used;
    if(Number.isSafeInteger(cap)&&cap>0&&Number.isSafeInteger(used)&&used>=0){
      const pct=100*used/cap;
      $('usage-percent').textContent=pct.toFixed(1)+'%';
      $('usage-bar').value=Math.min(100,pct); $('usage-bar').dataset.level=pct>=90?'high':pct>=70?'warn':'';
      $('usage-count').textContent=fmt(used)+' / '+fmt(cap)+' tokens';
    } else {
      $('usage-percent').textContent='--'; $('usage-bar').value=0; $('usage-bar').dataset.level='';
      $('usage-count').textContent=cap?'Ledger unavailable':'Daily budget disabled';
    }
    $('minute-count').textContent=Number.isSafeInteger(m.limit)&&m.limit>0&&Number.isSafeInteger(m.remaining)
      ? fmt(m.remaining)+' / '+fmt(m.limit)+' left ('+(m.stale?'stale':fmt(m.age_seconds)+'s ago')+')' : 'No current reading';
    $('process-count').textContent=Number.isSafeInteger(d.process_tokens)?fmt(d.process_tokens)+' tokens'+(d.unknown_usage_requests?' + unknown':''):'Pending / unavailable';
  } catch (_) {if(key===session)unknownUsage('Usage unavailable');}
  finally {usagePending=false;}
}
initialize();
setInterval(refreshUsage,10000);
