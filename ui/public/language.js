'use strict';
(() => {
  const storageKey='tela.studio.language';
  const words=new Map(), rules=[];
  let phrases=null;
  let lang='zh-CN';
  try{if(localStorage.getItem(storageKey)==='en')lang='en'}catch{}
  const isEn=()=>lang==='en';
  const titles={图片:'image',视频:'video',音频:'audio'};
  const enTags=text=>text.replace(/@(图片|视频|音频)(\d+)/g,(_,k,n)=>'@'+titles[k]+n);
  const add=(table,patterns=[])=>{
    for(const [raw,label] of Object.entries(table))if(raw)words.set(raw,label);
    rules.push(...patterns);phrases=null;
  };
  function parts(){
    // Prefer a complete sentence or a template to the shorter fragments
    // used in resource summaries, validation messages and the live log.
    if(!phrases){
      const keys=[...words.keys()].filter(k=>/[\u3400-\u9fff]/.test(k)&&k.length>1)
        .sort((a,b)=>b.length-a.length).map(k=>(/^\d/.test(k)?'(?<![0-9])':'')+k.replace(/[.*+?^$()|[\]{}\\]/g,'\\$&'));
      phrases=keys.length?new RegExp(keys.join('|'),'g'):/[^\s\S]/g;
    }
    return phrases;
  }
  function phrase(raw){
    if(words.has(raw))return words.get(raw);
    for(const [re,output] of rules){
      re.lastIndex=0;
      if(re.test(raw)){re.lastIndex=0;return raw.replace(re,output)}
    }
    if(!/[\u3400-\u9fff]/.test(raw))return raw;
    const converted=raw.replace(parts(),(key,i,src)=>{
      const replacement=words.get(key);
      if(replacement==='')return '';
      const left=/[A-Za-z\d%)]/.test(src[i-1]||'')&&/^[A-Za-z]/.test(replacement)?' ':'';
      const right=/[A-Za-z.:,!?)]$/.test(replacement)&&/[A-Za-z0-9@]/.test(src[i+key.length]||'')?' ':'';
      return left+replacement+right;
    });
    return converted.replace(/「/g,'“').replace(/」/g,'”').replace(/（/g,' (').replace(/）/g,')')
      .replace(/[，、]/g,', ').replace(/。/g,'. ').replace(/：/g,': ').replace(/？/g,'? ')
      .replace(/！/g,'! ').replace(/；/g,'. ').replace(/[ \t]+([,.!?])/g,'$1')
      .replace(/ {2,}/g,' ').trimEnd();
  }
  function translateLine(value){
    const raw=value.trim();
    if(!raw||!/[、。，：！？\u3400-\u9fff]/.test(raw))return value;
    if(/^(?:[A-Za-z]:[\\/]|\\\\|https?:\/\/)/.test(raw))return value;
    const start=value.indexOf(raw);
    let translated;
    if(words.has(raw))translated=words.get(raw);
    else{
      // Keep real file names, paths and commands out of phrase substitution.
      const frozen=[];
      const temp=raw.replace(/(?:[a-z]:[\\/]|\\\\)[^"<>|\r\n，。；」]+|[^\s\\/:*?"<>|，。；：「」、·]+\.(?:safetensors|gguf|mp4|wav|webm|png|webp|jpe?g|mov|mp3|json|mjs|cmd|exe|dll)\b/gi,
        value=>'\uE001'+(frozen.push(value)-1)+'\uE002');
      translated=phrase(temp).replace(/\uE001(\d+)\uE002/g,(_,i)=>frozen[i]??'');
    }
    return value.slice(0,start)+enTags(translated)+value.slice(start+raw.length);
  }
  function t(text){
    if(!isEn()||typeof text!=='string')return text;
    if(words.has(text))return enTags(words.get(text));
    return text.split('\n').map(translateLine).join('\n');
  }
  globalThis.studioLexicon=Object.freeze({add,t,isEn,get language(){return lang}});
  const labels=['title','aria-label','placeholder','alt','aria-description','aria-valuetext','aria-placeholder'];
  const originals=new WeakMap();
  const ignore='[translate="no"],script,style,code,[contenteditable=true]';
  function apply(node,key,value,write){
    if(value===null)return;
    let entries=originals.get(node);
    const prev=entries?.[key];
    const source=prev&&prev.shown===value?prev.source:value;
    const label=source.trim();
    const close=label==='关闭'&&(node.parentElement?.tagName==='BUTTON'||node.tagName==='BUTTON'||key==='aria-label');
    const next=isEn()&&close?'Close':t(source);
    if(next!==source){
      if(!entries){entries=Object.create(null);originals.set(node,entries)}
      entries[key]={source,shown:next};
    }else if(entries)delete entries[key];
    if(next!==value)write(next);
  }
  function render(node){
    if(node.nodeType===3){
      if(!node.parentElement||node.parentElement.tagName==='TEXTAREA'||node.parentElement.closest(ignore))return;
      apply(node,'text',node.data,x=>{node.data=x});
      return;
    }
    if(node.nodeType!==1||node.closest(ignore))return;
    for(const a of labels)if(node.hasAttribute(a)){
      const value=node.getAttribute(a);
      if(a==='title'&&(/^[A-Za-z]:[\\/]/.test(value)||node.closest('#history')))continue;
      apply(node,a,value,x=>node.setAttribute(a,x));
    }
    for(const child of node.childNodes)render(child);
  }
  function bind(){
    const root=document.getElementById('languages'),toggle=document.getElementById('languageButton');
    const menu=document.getElementById('languageMenu');
    if(!root||!menu||!toggle)return;
    const items=[...menu.querySelectorAll('[data-lang]')];
    const monitor=new MutationObserver(records=>{
      if(!isEn())return;
      const added=new Set();
      for(const record of records){
        if(record.type==='childList')for(const n of record.addedNodes)added.add(n);
        else added.add(record.target);
      }
      for(const n of added)if(n.isConnected)render(n);
    });
    const repaint=()=>{
      monitor.disconnect();
      document.documentElement.lang=lang;
      toggle.title=isEn()?'Change language':'切换语言';
      for(const button of items)button.setAttribute('aria-checked',String(button.dataset.lang===lang));
      render(document.documentElement);
      if(isEn())monitor.observe(document.documentElement,{subtree:true,childList:true,characterData:true,
        attributes:true,attributeFilter:labels});
    };
    function close(returnFocus){
      menu.hidden=true;toggle.setAttribute('aria-expanded','false');
      if(returnFocus)toggle.focus({preventScroll:true});
    }
    function open(index=items.findIndex(x=>x.dataset.lang===lang)){
      toggle.setAttribute('aria-expanded','true');menu.hidden=false;
      items[Math.max(index,0)].focus({preventScroll:true});
    }
    toggle.addEventListener('click',()=>menu.hidden?open():close(true));
    toggle.addEventListener('keydown',e=>{
      if(e.key==='ArrowDown'||e.key==='ArrowUp'){e.preventDefault();open(e.key==='ArrowUp'?items.length-1:0)}
    });
    for(const item of items)item.addEventListener('click',()=>{
      lang=item.dataset.lang;
      try{localStorage.setItem(storageKey,lang)}catch{}
      close(true);repaint();
    });
    menu.addEventListener('keydown',e=>{
      const index=items.indexOf(document.activeElement);
      const next={ArrowDown:(index+1)%items.length,ArrowUp:(index+items.length-1)%items.length,Home:0,End:items.length-1}[e.key];
      if(typeof next==='number'){e.preventDefault();items[next].focus()}
    });
    root.addEventListener('keydown',e=>{
      if(e.key==='Escape'&&!menu.hidden){e.preventDefault();close(true)}
    });
    document.addEventListener('pointerdown',e=>{if(!menu.hidden&&!root.contains(e.target))close(false)});
    document.addEventListener('focusin',e=>{if(!menu.hidden&&!root.contains(e.target))close(false)});
    repaint();
  }
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',bind,{once:true});else bind();
})();
