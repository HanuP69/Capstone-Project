import crypto from 'node:crypto';
import express from 'express';
import { AUTH_COOKIE_NAME, authenticateJWT, requireRole, signAccessToken } from '../middleware/auth.js';
import { hashOtp, Otp, verifyOtpHash } from '../models/Otp.js';
import { hashPassword, User, VALID_ROLES } from '../models/User.js';
import { sendOtpEmail } from '../utils/mailer.js';

const router = express.Router();

const NITJSR_EMAIL_RE = /^[a-zA-Z0-9._%+-]+@nitjsr\.ac\.in$/i;
const OTP_TTL_MS = 10 * 60 * 1000;
const MAX_OTP_ATTEMPTS = 5;

const COOKIE_OPTIONS = {
  httpOnly: true,
  sameSite: 'lax',
  secure: process.env.NODE_ENV === 'production',
  path: '/',
  maxAge: 60 * 60 * 1000,
};

export function isOfficialCollegeEmail(email) {
  return typeof email === 'string' && NITJSR_EMAIL_RE.test(email.trim());
}

// POST /api/auth/send-otp
router.post('/send-otp', async (req, res) => {
  try {
    const { username, email, password } = req.body || {};
    if (!username || username.trim().length < 3) {
      return res.status(400).json({ detail: 'Username must be at least 3 characters' });
    }
    if (!isOfficialCollegeEmail(email)) {
      return res.status(400).json({ detail: 'Only official @nitjsr.ac.in email addresses are allowed' });
    }
    if (!password || password.length < 6) {
      return res.status(400).json({ detail: 'Password must be at least 6 characters' });
    }

    const cleanUsername = username.trim();
    const cleanEmail = email.trim().toLowerCase();

    const existing = await User.findOne({ $or: [{ username: cleanUsername }, { email: cleanEmail }] });
    if (existing) {
      return res.status(409).json({ detail: 'Username or email is already registered' });
    }

    const otp = String(crypto.randomInt(100000, 1000000));
    const otpHash = hashOtp(cleanEmail, otp);
    const expiresAt = new Date(Date.now() + OTP_TTL_MS);

    await Otp.findOneAndUpdate(
      { email: cleanEmail },
      { email: cleanEmail, otpHash, attempts: 0, expiresAt },
      { upsert: true, new: true }
    );

    const mailResult = await sendOtpEmail(cleanEmail, otp);
    const body = {
      ok: true,
      message: mailResult.delivered
        ? `OTP sent to ${cleanEmail}`
        : `SMTP not configured — dev OTP generated for ${cleanEmail}`,
    };
    if (!mailResult.delivered && process.env.NODE_ENV !== 'production') {
      body.devOtp = mailResult.devOtp;
    }
    return res.json(body);
  } catch (err) {
    console.error('send-otp error:', err);
    return res.status(500).json({ detail: 'Failed to send OTP' });
  }
});

// POST /api/auth/register
router.post('/register', async (req, res) => {
  try {
    const { username, email, password, otp } = req.body || {};
    if (!username || username.trim().length < 3) {
      return res.status(400).json({ detail: 'Username must be at least 3 characters' });
    }
    if (!isOfficialCollegeEmail(email)) {
      return res.status(400).json({ detail: 'Only official @nitjsr.ac.in email addresses are allowed' });
    }
    if (!password || password.length < 6) {
      return res.status(400).json({ detail: 'Password must be at least 6 characters' });
    }
    if (!otp || !/^\d{6}$/.test(String(otp).trim())) {
      return res.status(400).json({ detail: 'Valid 6-digit OTP is required' });
    }

    const cleanUsername = username.trim();
    const cleanEmail = email.trim().toLowerCase();
    const cleanOtp = String(otp).trim();

    const otpRecord = await Otp.findOne({ email: cleanEmail });
    if (!otpRecord || otpRecord.expiresAt <= new Date()) {
      if (otpRecord) await Otp.deleteOne({ _id: otpRecord._id });
      return res.status(400).json({ detail: 'OTP expired or not requested. Please request a new OTP.' });
    }

    if (otpRecord.attempts >= MAX_OTP_ATTEMPTS) {
      await Otp.deleteOne({ _id: otpRecord._id });
      return res.status(429).json({ detail: 'Too many invalid OTP attempts. Please request a new OTP.' });
    }

    if (!verifyOtpHash(cleanEmail, cleanOtp, otpRecord.otpHash)) {
      otpRecord.attempts += 1;
      await otpRecord.save();
      return res.status(400).json({ detail: 'Invalid OTP' });
    }

    const existing = await User.findOne({ $or: [{ username: cleanUsername }, { email: cleanEmail }] });
    if (existing) {
      return res.status(409).json({ detail: 'Username or email already exists' });
    }

    await Otp.deleteOne({ _id: otpRecord._id });

    const passwordHash = await hashPassword(password);
    const user = await User.create({
      username: cleanUsername,
      email: cleanEmail,
      passwordHash,
      role: 'viewer',
    });

    return res.status(201).json({ user: user.toSafeJSON() });
  } catch (err) {
    if (err.code === 11000) {
      return res.status(409).json({ detail: 'Username or email already exists' });
    }
    return res.status(500).json({ detail: 'Registration failed' });
  }
});

// POST /api/auth/login
router.post('/login', async (req, res) => {
  try {
    const { username, password } = req.body || {};
    if (!username || !password) {
      return res.status(400).json({ detail: 'Username and password are required' });
    }

    const identifier = username.trim();
    const user = await User.findOne({
      $or: [{ username: identifier }, { email: identifier.toLowerCase() }],
    });
    if (!user || !user.isActive) {
      return res.status(401).json({ detail: 'Invalid username or password' });
    }

    const valid = await user.verifyPassword(password);
    if (!valid) {
      return res.status(401).json({ detail: 'Invalid username or password' });
    }

    const token = signAccessToken(user);
    res.cookie(AUTH_COOKIE_NAME, token, COOKIE_OPTIONS);
    return res.json({
      token_type: 'cookie',
      user: user.toSafeJSON(),
    });
  } catch (err) {
    return res.status(500).json({ detail: 'Login failed' });
  }
});

// POST /api/auth/logout
router.post('/logout', (_req, res) => {
  res.clearCookie(AUTH_COOKIE_NAME, {
    httpOnly: true,
    sameSite: 'lax',
    secure: process.env.NODE_ENV === 'production',
    path: '/',
  });
  return res.json({ ok: true });
});

// GET /api/auth/me
router.get('/me', authenticateJWT, async (req, res) => {
  const user = await User.findById(req.user.id);
  if (!user || !user.isActive) {
    return res.status(401).json({ detail: 'User not found or inactive' });
  }
  return res.json({ user: user.toSafeJSON() });
});

// GET /api/auth/users (admin only)
router.get('/users', authenticateJWT, requireRole('admin'), async (req, res) => {
  const users = await User.find().sort({ createdAt: 1 });
  return res.json({ users: users.map((u) => u.toSafeJSON()) });
});

// POST /api/auth/users (admin only)
router.post('/users', authenticateJWT, requireRole('admin'), async (req, res) => {
  try {
    const { username, email, password, role = 'viewer' } = req.body || {};
    if (!VALID_ROLES.includes(role)) {
      return res.status(400).json({ detail: `Role must be one of: ${VALID_ROLES.join(', ')}` });
    }
    if (!username || username.trim().length < 3 || !password || password.length < 6) {
      return res.status(400).json({ detail: 'Valid username (3+) and password (6+) required' });
    }

    const passwordHash = await hashPassword(password);
    const user = await User.create({
      username: username.trim(),
      email: email ? email.trim().toLowerCase() : undefined,
      passwordHash,
      role,
    });
    return res.status(201).json({ user: user.toSafeJSON() });
  } catch (err) {
    if (err.code === 11000) {
      return res.status(409).json({ detail: 'Username or email already exists' });
    }
    return res.status(500).json({ detail: 'Failed to create user' });
  }
});

export default router;
