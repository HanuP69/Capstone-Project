import { bindPasswordToggles, postAuthJson, showAlert } from './auth-client.js';

const form = document.getElementById('signin-form');
const submitBtn = document.getElementById('submit-btn');
const statusBox = document.getElementById('status-box');

bindPasswordToggles();

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const username = document.getElementById('username').value.trim();
  const password = document.getElementById('password').value;
  if (!username || !password) return;

  submitBtn.disabled = true;
  showAlert(statusBox, '', '');
  try {
    const data = await postAuthJson('/api/auth/login', { username, password });
    showAlert(
      statusBox,
      `Signed in as ${data.user.username} (${data.user.role}). Redirecting…`,
      'ok'
    );
    setTimeout(() => {
      window.location.href = 'index.html';
    }, 450);
  } catch (err) {
    showAlert(statusBox, err.message, 'error');
    submitBtn.disabled = false;
  }
});
