const statusMessage = document.getElementById('share-status');
let clearStatus;

function showLink(url) {
  const dialog = document.createElement('dialog');
  dialog.className = 'share-dialog';
  dialog.setAttribute('aria-labelledby', 'share-title');
  dialog.innerHTML = '<h2 id="share-title">Copy this link</h2><input aria-label="Share link" readonly><form method="dialog"><button class="button">Done</button></form>';
  document.body.append(dialog);
  const input = dialog.querySelector('input');
  input.value = url;
  dialog.addEventListener('close', () => dialog.remove(), { once: true });
  dialog.showModal();
  input.focus();
  input.select();
}

async function shareLink(link) {
  const url = link.href;
  const title = link.closest('article')?.querySelector('.paper-title')?.textContent || document.title;
  if (navigator.share) {
    try {
      await navigator.share({ title, url });
      return;
    } catch (error) {
      if (error.name === 'AbortError') return;
    }
  }
  try {
    await navigator.clipboard.writeText(url);
    statusMessage.textContent = 'Link copied';
    window.clearTimeout(clearStatus);
    clearStatus = window.setTimeout(() => { statusMessage.textContent = ''; }, 2400);
  } catch {
    showLink(url);
  }
}

for (const link of document.querySelectorAll('a[data-share]')) {
  link.addEventListener('click', (event) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    shareLink(link);
  });
}
