import { AUTH_COOKIE_NAME, CLEAR_COOKIE_OPTIONS, COOKIE_OPTIONS } from '../config/env.js';
import {
  createManagedUser,
  getUserProfile,
  listAllUsers,
  loginUser,
  registerWithOtp,
  requestSignupOtp,
} from '../services/authService.js';
import { HttpError } from '../utils/validators.js';

function handleError(res, err, fallbackMessage) {
  if (err instanceof HttpError) {
    return res.status(err.statusCode).json({ detail: err.detail });
  }
  if (err?.code === 11000) {
    return res.status(409).json({ detail: 'Username or email already exists' });
  }
  console.error(fallbackMessage, err);
  return res.status(500).json({ detail: fallbackMessage });
}

export async function sendOtp(req, res) {
  try {
    const result = await requestSignupOtp(req.body || {});
    return res.json(result);
  } catch (err) {
    return handleError(res, err, 'Failed to send OTP');
  }
}

export async function register(req, res) {
  try {
    const user = await registerWithOtp(req.body || {});
    return res.status(201).json({ user });
  } catch (err) {
    return handleError(res, err, 'Registration failed');
  }
}

export async function login(req, res) {
  try {
    const { token, user } = await loginUser(req.body || {});
    res.cookie(AUTH_COOKIE_NAME, token, COOKIE_OPTIONS);
    return res.json({ token_type: 'cookie', user });
  } catch (err) {
    return handleError(res, err, 'Login failed');
  }
}

export function logout(_req, res) {
  res.clearCookie(AUTH_COOKIE_NAME, CLEAR_COOKIE_OPTIONS);
  return res.json({ ok: true });
}

export async function me(req, res) {
  try {
    const user = await getUserProfile(req.user.id);
    return res.json({ user });
  } catch (err) {
    return handleError(res, err, 'Failed to load profile');
  }
}

export async function listUsers(_req, res) {
  try {
    const users = await listAllUsers();
    return res.json({ users });
  } catch (err) {
    return handleError(res, err, 'Failed to list users');
  }
}

export async function createUser(req, res) {
  try {
    const user = await createManagedUser(req.body || {});
    return res.status(201).json({ user });
  } catch (err) {
    return handleError(res, err, 'Failed to create user');
  }
}
