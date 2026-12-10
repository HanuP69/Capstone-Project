import express from 'express';
import { authenticateJWT, requireRole, signAccessToken } from '../middleware/auth.js';
import { hashPassword, User, VALID_ROLES } from '../models/User.js';

const router = express.Router();

// POST /api/auth/register
router.post('/register', async (req, res) => {
  try {
    const { username, email, password } = req.body || {};
    if (!username || username.trim().length < 3) {
      return res.status(400).json({ detail: 'Username must be at least 3 characters' });
    }
    if (!password || password.length < 6) {
      return res.status(400).json({ detail: 'Password must be at least 6 characters' });
    }

    const cleanUsername = username.trim();
    const existing = await User.findOne({ username: cleanUsername });
    if (existing) {
      return res.status(409).json({ detail: 'Username already exists' });
    }

    const passwordHash = await hashPassword(password);
    const user = await User.create({
      username: cleanUsername,
      email: email ? email.trim().toLowerCase() : undefined,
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

    const user = await User.findOne({ username: username.trim() });
    if (!user || !user.isActive) {
      return res.status(401).json({ detail: 'Invalid username or password' });
    }

    const valid = await user.verifyPassword(password);
    if (!valid) {
      return res.status(401).json({ detail: 'Invalid username or password' });
    }

    const token = signAccessToken(user);
    return res.json({
      access_token: token,
      token_type: 'bearer',
      user: user.toSafeJSON(),
    });
  } catch (err) {
    return res.status(500).json({ detail: 'Login failed' });
  }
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
