const $ = selector => document.querySelector(selector);
const player = $('video');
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
select(requested());
