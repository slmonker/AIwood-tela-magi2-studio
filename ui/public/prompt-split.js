// Text only. Window planning remains in the engine, and only the user can
// change the sampling mode. Native multi-window prompts expect spaced pipes.
globalThis.studioPromptSplit=(()=>{
  'use strict';
  const boundaries=/[。！？；!?;]/u;
  const pairs=new Map(Object.entries({'“':'”','‘':'’','「':'」','『':'』','"':'"','（':'）','(':')','[':']','【':'】'}));
  const stops=/[。！？；!?;.]/u;
  function sentences(text){
    const parts=[],close=[];
    let begin=0;
    for(let i=0;i<text.length;i++){
      const ch=text[i];
      if(close.length&&ch===close[close.length-1]){close.pop();continue}
      if(pairs.has(ch)){close.push(pairs.get(ch));continue}
      if(close.length)continue;
      if(ch==='.'){
        // A decimal, filename, URL or abbreviation is not a sentence boundary.
        if(!/\s/.test(text[i+1]||'')||/\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|e\.g|i\.e|[a-z])$/i.test(text.slice(Math.max(0,i-10),i)))continue;
      }else if(!boundaries.test(ch))continue;
      while(stops.test(text[i+1]||''))i++;
      const part=text.slice(begin,i+1).trim();
      if(part)parts.push(part);
      begin=i+1;
    }
    const tail=text.slice(begin).trim();
    if(tail)parts.push(tail);
    return parts;
  }
  function convert(source,limit=12000){
    const raw=source.trim();
    if(!raw)return {error:'请先填写提示词。'};
    // Leave structured timelines, even partially edited ones, untouched.
    if(/^(?:\{|\[\s*[\{"\[]|\x60{3})/u.test(raw))return {error:'已保留结构化提示词，请直接编辑时间轴。'};
    const lines=raw.split(/\r\n?|\n/).map(s=>s.trim()).filter(Boolean);
    const explicit=/\|{2,}|｜{2,}/u.test(raw)||(lines.length===1&&raw.includes(' | '));
    let reason='按换行';
    let parts=lines;
    if(explicit){
      reason='按已有分隔符';
      const separator=lines.length===1?/\|{2,}|｜{2,}| \| /u:/\|{2,}|｜{2,}/u;
      parts=lines.flatMap(line=>line.split(separator)).map(s=>s.trim()).filter(Boolean);
    }else if(lines.length===1){
      reason='按标点';
      parts=sentences(raw);
    }
    if(parts.length<2)return {error:'没有找到分段位置。请在希望分段的地方换行。'};
    const text=parts.join(' || ');
    if(text.length>limit)return {error:'分段后会超过 12000 字符，原文已保留。'};
    return {text,count:parts.length,reason};
  }
  function bind({field,button,undo,row,feedback,windowMode}){
    let original=null,message='',tracked='',count=0;
    function sync(){
      if(tracked!==field.value){
        original=null;message='';tracked=field.value;
        const parts=/(?:^|\s)\|\|\s/u.test(tracked)?convert(tracked):null;
        count=parts?.text===tracked?parts.count:0;
      }
      button.disabled=field.disabled||field.readOnly;
      undo.disabled=button.disabled;
      undo.hidden=!original;
      row.hidden=!message&&!count;
      if(row.hidden){feedback.textContent='';return}
      const hint=count?windowMode():'';
      const label=message||'共 '+count+' 段。';
      const text=label+hint;
      if(feedback.textContent!==text)feedback.textContent=text;
    }
    function update(text){
      tracked=text;
      field.value=text;
      // Preserve the ordinary draft, character counter and reference validation.
      field.dispatchEvent(new Event('input',{bubbles:true}));
      sync();
    }
    button.onclick=()=>{
      sync();
      if(button.disabled)return;
      const result=convert(field.value,field.maxLength);
      if(result.error){message=result.error;count=0;sync();return}
      count=result.count;
      if(result.text===field.value){message='已分为 '+count+' 段。';sync();return}
      original={value:field.value,start:field.selectionStart,end:field.selectionEnd,
        direction:field.selectionDirection,scroll:field.scrollTop};
      message=result.reason+'分为 '+count+' 段。';
      update(result.text);
      field.scrollTop=0;
    };
    undo.onclick=()=>{
      sync();
      if(!original||undo.disabled)return;
      const prior=original;
      original=null;count=0;message='';
      update(prior.value);
      field.setSelectionRange(prior.start,prior.end,prior.direction);
      field.scrollTop=prior.scroll;
    };
    field.addEventListener('input',sync);
    sync();
    return sync;
  }
  return {convert,bind};
})();
