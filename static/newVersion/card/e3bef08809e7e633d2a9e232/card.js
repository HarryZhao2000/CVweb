(() => {
  const messages = {
    zh: {
      cardTitle: '联系卡',
      role: '墨尔本大学 · 计算机科学博士生',
      saveContact: '保存到通讯录',
      sendEmail: '发送邮件',
      label: '微信号',
      copy: '复制微信号',
      home: '访问学术主页',
      addWechat: '加微信',
      addDiscord: '加 Discord 好友',
      qrAlt: '赵浩然的微信个人二维码',
      qrHint: '在微信里长按图片识别二维码，也可以用另一台设备扫码。',
      discordLabel: 'Discord 用户名',
      openDiscord: '打开 Discord 个人资料',
      copyDiscord: '复制 Discord 用户名',
      discordCopied: '已复制。在 Discord 的「添加好友」中粘贴用户名即可。',
      discordManual: '请长按上方用户名复制，再到 Discord 添加好友。',
      copied: '已复制。打开微信，在「添加朋友」中粘贴即可。',
      manual: '请长按上方微信号复制，再到微信「添加朋友」中搜索。'
    },
    en: {
      cardTitle: 'Contact card',
      role: 'PhD student in Computer Science at the University of Melbourne',
      saveContact: 'Save to Contacts',
      sendEmail: 'Send Email',
      label: 'WeChat ID',
      copy: 'Copy WeChat ID',
      home: 'Visit my academic homepage',
      addWechat: 'Add on WeChat',
      addDiscord: 'Add on Discord',
      qrAlt: 'Haoran Zhao’s personal WeChat QR code',
      qrHint: 'In WeChat, press and hold the image to recognize the QR code, or scan it with another device.',
      discordLabel: 'Discord username',
      openDiscord: 'Open Discord profile',
      copyDiscord: 'Copy Discord username',
      discordCopied: 'Copied. Paste the username in Add Friend on Discord.',
      discordManual: 'Press and hold the username to copy it, then use Add Friend on Discord.',
      copied: 'Copied. Open Add Contacts in WeChat and paste the ID.',
      manual: 'Press and hold the ID to copy it, then search for it in WeChat.'
    }
  };
  const preferences = navigator.languages?.length ? navigator.languages : [navigator.language];
  const browserLanguage = preferences.map(tag => (tag || '').toLowerCase().split('-')[0])
    .find(code => code === 'zh' || code === 'en') || 'en';
  const preferenceKey = 'contact-card-language';
  let language = browserLanguage;
  try {
    const saved = localStorage.getItem(preferenceKey);
    if (saved === 'zh' || saved === 'en') language = saved;
  } catch { /* Storage may be disabled in an in-app browser. */ }

  const languageButtons = document.querySelectorAll('[data-language]');
  function renderLanguage() {
    document.documentElement.lang = language === 'zh' ? 'zh-Hans' : 'en';
    for (const element of document.querySelectorAll('[data-text]')) {
      element.textContent = messages[language][element.dataset.text];
    }
    document.title = messages[language].cardTitle + ' · Haoran Zhao';
    document.querySelector('#qr').alt = messages[language].qrAlt;
    for (const button of languageButtons) {
      button.setAttribute('aria-pressed', String(button.dataset.language === language));
    }
  }
  for (const button of languageButtons) {
    button.addEventListener('click', () => {
      language = button.dataset.language;
      renderLanguage();
      try { localStorage.setItem(preferenceKey, language); }
      catch { /* The selection still applies to this visit. */ }
    });
  }
  renderLanguage();

  // Only the QR contains the AES-GCM key. Its URL fragment stays in the browser.
  const decode = text => Uint8Array.from(atob(text), char => char.charCodeAt(0));
  async function openCard() {
    const fragment = location.hash.slice(1);
    if (!/^[A-Za-z0-9_-]{43}$/.test(fragment)) return location.replace('../../');
    try {
      const rawKey = decode(fragment.replace(/-/g, '+').replace(/_/g, '/'));
      const key = await crypto.subtle.importKey('raw', rawKey, 'AES-GCM', false, ['decrypt']);
      const response = await fetch('./contact.bin', { credentials: 'omit', referrerPolicy: 'no-referrer' });
      if (!response.ok) throw new Error('Contact card unavailable');
      const payload = new Uint8Array(await response.arrayBuffer());
      const plaintext = await crypto.subtle.decrypt(
        { name: 'AES-GCM', iv: payload.slice(0, 12) }, key, payload.slice(12)
      );
      if (location.hash.slice(1) !== fragment) return;
      const contact = JSON.parse(new TextDecoder().decode(plaintext));
      document.querySelector('#email').href = 'mailto:' + contact.email;
      const vcard = [
        'BEGIN:VCARD', 'VERSION:3.0', 'N:Zhao;Haoran;;;', 'FN:Haoran Zhao',
        'ORG:The University of Melbourne', 'TITLE:PhD Student in Computer Science',
        'EMAIL;TYPE=INTERNET,WORK:' + contact.email, 'URL:https://haoranzhao.com/newVersion/',
        'END:VCARD', ''
      ].join('\r\n');
      document.querySelector('#save-contact').href = URL.createObjectURL(
        new Blob([vcard], { type: 'text/vcard;charset=utf-8' })
      );
      document.querySelector('#wechat').textContent = contact.wechat;
      document.querySelector('#discord').textContent = contact.discord;
      document.querySelector('#discord-profile').href = 'https://discord.com/users/' + contact.discordId;
      const qr = document.querySelector('#qr');
      qr.src = contact.qr;
      document.querySelector('main').hidden = false;
      document.documentElement.setAttribute('data-card-unlocked', '');
    } catch {
      location.replace('../../');
    }
  }
  async function copyContact(event) {
    const service = event.currentTarget.dataset.copy;
    const handle = document.getElementById(service);
    const status = document.getElementById(service + '-status');
    try {
      await navigator.clipboard.writeText(handle.textContent);
      status.dataset.text = service === 'discord' ? 'discordCopied' : 'copied';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(handle);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      status.dataset.text = service === 'discord' ? 'discordManual' : 'manual';
    }
    status.textContent = messages[language][status.dataset.text];
  }
  for (const button of document.querySelectorAll('[data-copy]')) {
    button.addEventListener('click', copyContact);
  }
  // A second card link can change only the fragment in an already open tab.
  window.addEventListener('hashchange', () => {
    document.querySelector('main').hidden = true;
    document.documentElement.removeAttribute('data-card-unlocked');
    location.reload();
  });
  openCard();
})();
