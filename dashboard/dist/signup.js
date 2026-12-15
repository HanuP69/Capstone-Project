import {
  bindPasswordToggles,
  NITJSR_EMAIL_RE,
  postAuthJson,
  showAlert,
} from './auth-client.js';

const form = document.getElementById('signup-form');
const sendOtpBtn = document.getElementById('send-otp-btn');
const submitBtn = document.getElementById('submit-btn');
const otpSection = document.getElementById('otp-section');
const otpInput = document.getElementById('otp');
const statusBox = document.getElementById('status-box');
const step1Pill = document.getElementById('step-1');
const step2Pill = document.getElementById('step-2');

bindPasswordToggles();

function validateBaseFields() {
  const username = document.getElementById('username').value.trim();
  const email = document.getElementById('email').value.trim().toLowerCase();
  const password = document.getElementById('password').value;
  const confirm = document.getElementById('confirm-password').value;

  if (username.length < 3) {
    showAlert(statusBox, 'Username must be at least 3 characters.', 'error');
    return null;
  }
  if (!NITJSR_EMAIL_RE.test(email)) {
    showAlert(statusBox, 'Only official @nitjsr.ac.in email addresses are allowed.', 'error');
    return null;
  }
  if (password.length < 6) {
    showAlert(statusBox, 'Password must be at least 6 characters.', 'error');
    return null;
  }
  if (password !== confirm) {
    showAlert(statusBox, 'Passwords do not match.', 'error');
    return null;
  }
  return { username, email, password };
}

sendOtpBtn.addEventListener('click', async () => {
  const fields = validateBaseFields();
  if (!fields) return;

  sendOtpBtn.disabled = true;
  showAlert(statusBox, '', '');
  try {
    const data = await postAuthJson('/api/auth/send-otp', fields);
    otpSection.hidden = false;
    otpInput.required = true;
    submitBtn.hidden = false;
    sendOtpBtn.textContent = 'Resend OTP';
    sendOtpBtn.className = 'btn btn-secondary';
    step1Pill.classList.remove('active');
    step2Pill.classList.add('active');
    const devHint = data.devOtp ? ` (Dev OTP: ${data.devOtp})` : '';
    showAlert(statusBox, `${data.message}${devHint}`, 'ok');
    otpInput.focus();
  } catch (err) {
    showAlert(statusBox, err.message, 'error');
  } finally {
    sendOtpBtn.disabled = false;
  }
});

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const fields = validateBaseFields();
  if (!fields) return;

  const otp = otpInput.value.trim();
  if (!/^\d{6}$/.test(otp)) {
    showAlert(statusBox, 'Please enter the 6-digit OTP sent to your @nitjsr.ac.in email.', 'error');
    return;
  }

  submitBtn.disabled = true;
  showAlert(statusBox, '', '');
  try {
    await postAuthJson('/api/auth/register', { ...fields, otp });
    await postAuthJson('/api/auth/login', {
      username: fields.username,
      password: fields.password,
    });
    showAlert(statusBox, `Email verified & account created for ${fields.username}. Redirecting…`, 'ok');
    setTimeout(() => {
      window.location.href = 'index.html';
    }, 550);
  } catch (err) {
    showAlert(statusBox, err.message, 'error');
    submitBtn.disabled = false;
  }
});
