const statusMessage = document.getElementById('share-status');
let clearStatus;

function showCopyDialog(value, label) {
  const dialog = document.createElement('dialog');
  dialog.className = 'share-dialog';
  dialog.setAttribute('aria-labelledby', 'share-title');
  dialog.innerHTML = '<h2 id="share-title"></h2><input readonly aria-labelledby="share-title"><form method="dialog"><button class="button">Done</button></form>';
  document.body.append(dialog);
  const input = dialog.querySelector('input');
  dialog.querySelector('h2').textContent = label;
  input.value = value;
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
  await copyValue(url, 'Link copied', 'Copy this link');
}

async function copyValue(value, confirmation, label) {
  try {
    await navigator.clipboard.writeText(value);
    statusMessage.textContent = confirmation;
    window.clearTimeout(clearStatus);
    clearStatus = window.setTimeout(() => { statusMessage.textContent = ''; }, 2400);
  } catch {
    showCopyDialog(value, label);
  }
}

for (const link of document.querySelectorAll('a[data-share]')) {
  link.addEventListener('click', (event) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    shareLink(link);
  });
}

const contactActions = document.querySelector('[data-contact-actions]');
if (contactActions) {
  const address = document.querySelector('.email-address').textContent.replace(' [at] ', '@').trim();
  document.getElementById('compose-email').href = 'mailto:' + address;
  document.getElementById('copy-email').addEventListener('click', () => {
    copyValue(address, 'Email address copied', 'Copy this email address');
  });
  contactActions.hidden = false;
}
