// SourceRoom public pages: navigation, scroll animations, demo typing, sign-in state.
(() => {
  document.documentElement.classList.add('js');
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const $ = id => document.getElementById(id);

  // Sticky nav gets a border once the page scrolls.
  const nav = $('nav');
  if (nav) {
    const onScroll = () => nav.classList.toggle('scrolled', window.scrollY > 8);
    window.addEventListener('scroll', onScroll, {passive: true});
    onScroll();
  }

  // Mobile menu.
  const menu = $('menu-button');
  const links = $('nav-links');
  if (menu && links) {
    menu.addEventListener('click', () => {
      const open = links.classList.toggle('open');
      menu.setAttribute('aria-expanded', String(open));
      menu.textContent = open ? '✕' : '☰';
    });
    links.addEventListener('click', e => {
      if (e.target.closest('a')) {
        links.classList.remove('open');
        menu.setAttribute('aria-expanded', 'false');
        menu.textContent = '☰';
      }
    });
  }

  // Reveal sections as they scroll into view.
  const revealed = document.querySelectorAll('.reveal');
  if ('IntersectionObserver' in window && !reduced) {
    const observer = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          entry.target.classList.add('in');
          observer.unobserve(entry.target);
        }
      }
    }, {threshold: 0.12, rootMargin: '0px 0px -40px 0px'});
    revealed.forEach(el => observer.observe(el));
  } else {
    revealed.forEach(el => el.classList.add('in'));
  }

  // A soft light follows the pointer over feature cards.
  document.querySelectorAll('.card').forEach(card => {
    card.addEventListener('pointermove', e => {
      const box = card.getBoundingClientRect();
      card.style.setProperty('--x', `${e.clientX - box.left}px`);
      card.style.setProperty('--y', `${e.clientY - box.top}px`);
    });
  });

  // Hero demo: type a question, then reveal the cited answer, on a loop.
  const typed = $('typed');
  const answer = $('mock-answer');
  if (typed && answer) {
    const questions = [
      'Does the warranty cover power surges?',
      'वारंटी कितने साल की है?',
      'Summarise page 3 in two lines.',
    ];
    const lines = [...answer.querySelectorAll('.line')];
    const wait = ms => new Promise(r => setTimeout(r, ms));
    const play = async () => {
      if (reduced) {
        lines.forEach(l => l.classList.add('show'));
        return;
      }
      for (let round = 0; ; round = (round + 1) % questions.length) {
        lines.forEach(l => l.classList.remove('show'));
        typed.textContent = '';
        await wait(500);
        for (const ch of questions[round]) {
          typed.textContent += ch;
          await wait(38 + Math.random() * 40);
        }
        await wait(450);
        for (const line of lines) {
          line.classList.add('show');
          await wait(650);
        }
        await wait(4200);
      }
    };
    play();
  }

  const year = $('year');
  if (year) year.textContent = String(new Date().getFullYear());

  // Sign-in state: signed-in visitors go straight to the app.
  fetch('/api/me', {credentials: 'same-origin'})
    .then(r => (r.ok ? r.json() : null))
    .then(me => {
      if (!me) return;
      if (me.signed_in || (me.workspace && me.guest_allowed)) {
        document.querySelectorAll('[data-primary-link]').forEach(a => {
          a.href = '/app';
          a.firstChild.textContent = me.signed_in ? 'Open SourceRoom ' : 'Open app ';
        });
        document.querySelectorAll('[data-signed-out]').forEach(el => { el.hidden = true; });
      }
      const google = $('google-button');
      if (!google) return;
      if (me.signed_in) {
        window.location.replace('/app');
        return;
      }
      $('guest-area').hidden = !me.guest_allowed;
      if (!me.google_enabled) {
        google.setAttribute('aria-disabled', 'true');
        google.removeAttribute('href');
        const info = $('auth-info');
        info.textContent = me.guest_allowed
          ? 'Google sign-in isn’t set up on this server yet. You can continue as a guest. Guest chats are kept for 7 days.'
          : 'Google sign-in isn’t set up on this server yet.';
        info.hidden = false;
      }
    })
    .catch(() => {});

  // Login errors come back from the server as ?error=...
  const error = $('auth-error');
  if (error) {
    const message = new URLSearchParams(window.location.search).get('error');
    if (message) {
      error.textContent = message.slice(0, 200);
      error.hidden = false;
    }
  }
})();
