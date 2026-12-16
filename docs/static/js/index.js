'use strict';

function makePlaceholder(el, path) {
  const box = document.createElement('div');
  box.className = 'media-placeholder';
  box.textContent = 'Placeholder: ' + path;
  box.hidden = el.hidden;
  if (el.dataset.label) box.dataset.label = el.dataset.label;
  el.replaceWith(box);
}

function initPlaceholders() {
  document.querySelectorAll('img').forEach((img) => {
    const path = img.getAttribute('src');
    if (img.complete && img.naturalWidth === 0) {
      makePlaceholder(img, path);
    } else {
      img.addEventListener('error', () => makePlaceholder(img, path), { once: true });
    }
  });

  document.querySelectorAll('video').forEach((video) => {
    const sources = video.querySelectorAll('source');
    const last = sources[sources.length - 1];
    const path = last ? last.getAttribute('src') : video.getAttribute('src');
    const fail = () => { if (video.isConnected) makePlaceholder(video, path); };
    if (last) {
      // Source errors don't bubble to the <video>, and only the last one means all failed.
      last.addEventListener('error', fail, { once: true });
    }
    if (video.networkState === HTMLMediaElement.NETWORK_NO_SOURCE) {
      // iOS reports NO_SOURCE until the user taps play, so check the server before giving up.
      fetch(path, { method: 'HEAD' }).then((r) => { if (!r.ok) fail(); }).catch(fail);
    }
  });
}

function initCarousel(root) {
  // Only elements belonging to this carousel, not to a nested one.
  const own = (selector) => Array.from(root.querySelectorAll(selector))
    .filter((el) => el.parentElement.closest('[data-carousel]') === root);
  const slides = own('.carousel-slide');
  const [dotsNav] = own('.carousel-dots');
  const [prev] = own('.carousel-prev');
  const [next] = own('.carousel-next');
  const dotClass = dotsNav.dataset.buttonClass || 'button is-small is-rounded';
  let current = 0;

  const dots = slides.map((slide, i) => {
    const dot = document.createElement('button');
    dot.type = 'button';
    dot.className = dotClass;
    dot.textContent = slide.dataset.title || String(i + 1);
    dot.addEventListener('click', () => show(i));
    dotsNav.appendChild(dot);
    slide.setAttribute('aria-label', (i + 1) + ' of ' + slides.length);
    return dot;
  });

  function show(index) {
    current = (index + slides.length) % slides.length;
    slides.forEach((slide, i) => {
      const active = i === current;
      slide.hidden = !active;
      if (!active) {
        slide.querySelectorAll('video').forEach((v) => v.pause());
      }
      dots[i].classList.toggle('is-dark', active);
      dots[i].setAttribute('aria-current', active ? 'true' : 'false');
    });
  }

  if (prev) prev.addEventListener('click', () => show(current - 1));
  if (next) next.addEventListener('click', () => show(current + 1));
  root.addEventListener('keydown', (e) => {
    if (e.target.closest('video') || e.target.closest('[data-carousel]') !== root) return;
    if (e.key === 'ArrowLeft') show(current - 1);
    else if (e.key === 'ArrowRight') show(current + 1);
  });

  show(0);
}

function initCompare(root) {
  // Queried on demand because placeholders may replace a video after init.
  const panes = () => Array.from(root.children).filter((el) => el.dataset.label);
  const nav = document.createElement('div');
  nav.className = 'compare-switch buttons has-addons is-centered';
  nav.setAttribute('role', 'group');
  nav.setAttribute('aria-label', 'Select model');

  const buttons = panes().map((pane, i) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'button is-small';
    button.textContent = pane.dataset.label;
    button.addEventListener('click', () => select(i));
    nav.appendChild(button);
    return button;
  });
  root.prepend(nav);

  function select(index) {
    const all = panes();
    const from = all.find((pane) => !pane.hidden);
    const to = all[index];
    if (from && from !== to) {
      if (from instanceof HTMLVideoElement) {
        if (to instanceof HTMLVideoElement) {
          to.currentTime = from.currentTime;
          if (!from.paused) to.play().catch(() => {});
        }
        from.pause();
      }
    }
    all.forEach((pane, i) => { pane.hidden = i !== index; });
    buttons.forEach((button, i) => {
      button.classList.toggle('is-dark', i === index);
      button.setAttribute('aria-pressed', i === index ? 'true' : 'false');
    });
  }

  select(0);
}

function initCopyButtons() {
  document.querySelectorAll('.copy-bibtex').forEach((button) => {
    const label = button.querySelector('span:last-child');
    button.addEventListener('click', async () => {
      const code = document.getElementById(button.dataset.target);
      try {
        await navigator.clipboard.writeText(code.textContent);
        label.textContent = 'Copied!';
      } catch {
        label.textContent = 'Copy failed';
      }
      setTimeout(() => { label.textContent = 'Copy'; }, 2000);
    });
  });
}

document.addEventListener('DOMContentLoaded', () => {
  initPlaceholders();
  document.querySelectorAll('[data-compare]').forEach(initCompare);
  document.querySelectorAll('[data-carousel]').forEach(initCarousel);
  initCopyButtons();
});
