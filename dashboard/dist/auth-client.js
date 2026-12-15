export const AUTH_BASE =
  window.location.port === '5173' || window.location.port === '5176'
    ? 'http://127.0.0.1:4001'
    : '';

export const NITJSR_EMAIL_RE = /^[a-z0-9._%+-]+@nitjsr\.ac\.in$/i;

export function showAlert(element, message, type) {
  if (!message) {
    element.className = 'alert';
    element.textContent = '';
    return;
  }
  element.textContent = message;
  element.className = `alert ${type}`;
}

export async function postAuthJson(path, body) {
  const response = await fetch(`${AUTH_BASE}${path}`, {
    method: 'POST',
    credentials: 'include',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || `Request failed (${response.status})`);
  }
  return data;
}

export function bindPasswordToggles() {
  document.querySelectorAll('[data-toggle-password]').forEach((button) => {
    button.addEventListener('click', () => {
      const targetId = button.getAttribute('data-toggle-password');
      const input = document.getElementById(targetId);
      if (!input) return;
      const show = input.type === 'password';
      input.type = show ? 'text' : 'password';
      button.textContent = show ? 'Hide' : 'Show';
    });
  });
}
