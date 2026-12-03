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
  const options = data === undefined ? {} : { method:'POST', headers:{'Content-Type':'application/json', ...(session ? {'X-Chat-Session':session} : {})}, body:JSON.stringify(data) };
  const response = await fetch(path, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof payload.error === 'string' ? payload.error : 'Local server request failed.');
  return payload;
}
function node(tag, className, text) { const el=document.createElement(tag); el.className=className; if(text!==undefined)el.textContent=text;return el; }
function appendText(parent, text) {
  // Only DOM text nodes, strong elements and safe HTTPS links. Never HTML parsing.
  const tokens = text.split(/(https:\/\/[^\s<>]+|\*\*[^*\n]+\*\*)/g);
  for (const token of tokens) {
    if (token.startsWith('https://')) {
      try {
        const url=new URL(token);
        if(url.protocol==='https:' && !url.username && !url.password) {
          const a=node('a','',token);a.href=url.href;a.target='_blank';a.rel='noopener noreferrer';parent.append(a);continue;
        }
      } catch (_) { /* display malformed URLs as plain text */ }
    }
    if(token.startsWith('**') && token.endsWith('**') && token.length>4) parent.append(node('strong','',token.slice(2,-2)));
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
  } finally {busy=false;controls();question.focus();scroll();}
});
question.addEventListener('input',resize);
question.addEventListener('keydown',event=>{if(event.key==='Enter'&&!event.shiftKey&&!event.isComposing){event.preventDefault();prompt.requestSubmit();}});
$('clear').addEventListener('click',async()=>{
  if(busy)return;busy=true;controls();
  try {
    if(session)await request('/api/clear',{});
    session=null;transcript.replaceChildren();question.value='';resize();
    await request('/api/status');
    session=(await request('/api/session',{})).session;status('ready — new session','ready');
  } catch (_) {status('Could not clear session. Try again or reload this tab.','error');}
  finally {busy=false;controls();if(session)question.focus();scroll();}
});
initialize();
