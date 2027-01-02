const $ = selector => document.querySelector(selector);
const player = $('#viewer video');
const play = $('#play');
const language = $('#language');
const share = $('#share');
const pageTitle = document.title;
const films = [...document.querySelectorAll('.film')];
const shareIcon = share.innerHTML;
let current;
let timer;
function requested() {
  const url = new URL(location.href);
  if (['dojo', 'street-arena', 'sparring'].includes(url.searchParams.get('film'))) {
    url.searchParams.set('film', 'close-combat');
    history.replaceState(history.state, '', url);
  }
  return films.find(film => film.dataset.id === url.searchParams.get('film')) || films[0];
}

function resetShare() {
  clearTimeout(timer);
  share.innerHTML = shareIcon;
  share.classList.remove('copied');
}

function start() {
  play.hidden = true;
  player.controls = true;
  player.play().catch(error => {
    if (error.name === 'AbortError') return;
    if (player.error) $('#error').hidden = false;
  });
}

function select(film, autoplay = false) {
  if (film !== current) {
    current = film;
    const {id, description, info} = film.dataset;
    const name = film.querySelector('strong').textContent;
    films.forEach(row => row.removeAttribute('aria-current'));
    film.setAttribute('aria-current', 'true');
    $('#compare-current').hidden = !['dojo-two-windows','dojo-single-window'].includes(id);
    $('#title').textContent = name;
    $('#kind').textContent = film.querySelector('small').textContent;
    $('#description').textContent = description;
    $('#duration').textContent = film.querySelector('.time').textContent;
    $('#info').textContent = info;
    document.title = name + ' · ' + pageTitle;
    language.search = '?film=' + id;
    player.pause();
    player.controls = false;
    player.poster = film.querySelector('img').src;
    player.src = 'media/' + id + '.mp4';
    player.setAttribute('aria-label', name);
    player.load();
    play.hidden = false;
    $('#error').hidden = true;
    $('#error a').href = player.src;
    resetShare();
  }
  if (autoplay) {
    if (player.paused) start();
    else player.pause();
  }
}
films.forEach(film => film.addEventListener('click', event => {
  if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button !== 0) return;
  event.preventDefault();
  if (film !== current) history.pushState(null, '', film.href);
  select(film, true);
  if (matchMedia('(max-width:890px)').matches) {
    $('#viewer').scrollIntoView({block:'start', behavior:matchMedia('(prefers-reduced-motion:reduce)').matches ? 'instant' : 'smooth'});
  }
}));
window.addEventListener('popstate', () => select(requested()));
player.addEventListener('error', () => { $('#error').hidden = false; });
player.addEventListener('playing', () => document.body.classList.add('playing'));
player.addEventListener('pause', () => document.body.classList.remove('playing'));
play.addEventListener('click', () => { start(); player.focus({preventScroll:true}); });
share.hidden = false;
share.addEventListener('click', async () => {
  const url = current.href;
  try {
    await navigator.clipboard.writeText(url);
    resetShare();
    share.textContent = share.dataset.success;
    share.classList.add('copied');
    timer = setTimeout(resetShare,1800);
  } catch {
    window.prompt(share.title, url);
  }
});
const duo=$('#duo');
const isCompare=new URLSearchParams(location.search).get('compare')==='720p';
if (isCompare) {
  $('.stage').hidden=true;
  duo.hidden=false;
  $('h1').textContent=duo.dataset.title;
  document.title=duo.dataset.title+' · '+pageTitle;
  const back=$('.compare-link');
  back.textContent='← '+back.dataset.back;
  back.href='?film=dojo-two-windows';
  language.search='?compare=720p';
  const videos=[...duo.querySelectorAll('video')];
  const [lead,peer]=videos;
  const roll=$('#roll'), slider=$('#timeline'), clock=$('#elapsed'), sound=$('#sound');
  const error=$('.duo-error');
  $('.counter').textContent='25 fps · 250 '+(document.documentElement.lang==='en'?'frames':'帧');
  let running=false, tick=0, revision=0;
  function audioTrack() {
    videos.forEach((v,i)=>{v.muted=i!==Number(sound.value);});
  }
  function display(t) {
    slider.value=String(t);
    clock.textContent=t.toFixed(2)+' / 10.00 s';
  }
  function stop() {
    revision++;
    running=false;
    cancelAnimationFrame(tick);
    videos.forEach(v=>v.pause());
    roll.textContent=roll.dataset.play;
  }
  function fail() {stop();error.hidden=false;}
  function frame() {
    if(!running)return;
    const t=lead.currentTime;
    display(t);
    const drift=peer.currentTime-t;
    if(!peer.seeking && Math.abs(drift)>.08 && lead.readyState>=2 && peer.readyState>=2)
      peer.currentTime=t;
    tick=requestAnimationFrame(frame);
  }
  function jump(time) {
    display(time);
    for(const v of videos) {
      if(v.readyState>0)v.currentTime=time;
      else v.preload='auto';
    }
  }
  function toggle() {
    if(running){stop();return;}
    if(+slider.value>=9.99 || lead.ended || peer.ended)jump(0);
    audioTrack();
    error.hidden=true;
    running=true;
    const active=++revision;
    roll.textContent=roll.dataset.pause;
    Promise.all(videos.map(v=>v.play())).then(()=>{
      if(active!==revision)return;
      if(Math.abs(lead.currentTime-peer.currentTime)>.1)jump(Math.min(lead.currentTime,peer.currentTime));
      frame();
    }).catch(()=>{if(active===revision)fail();});
  }
  for(const v of videos) {
    v.preload='auto';
    v.src=v.dataset.src;
    v.addEventListener('loadedmetadata',()=>{if(+slider.value>0)v.currentTime=+slider.value;});
    v.addEventListener('error',fail);
    v.addEventListener('ended',()=>{stop();display(10);});
    v.addEventListener('click',toggle);
  }
  sound.addEventListener('change',audioTrack);
  slider.addEventListener('input',()=>jump(+slider.value));
  roll.addEventListener('click',toggle);
  window.addEventListener('pagehide',stop);
} else {
  select(requested());
}
