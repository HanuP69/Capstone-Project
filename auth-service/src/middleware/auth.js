import jwt from 'jsonwebtoken';
import {
  AUTH_COOKIE_NAME,
  getJwtSecret,
  JWT_ALGORITHM,
  JWT_EXPIRES_IN,
} from '../config/env.js';

export { AUTH_COOKIE_NAME, getJwtSecret };

export function signAccessToken(user) {
  const payload = {
    sub: user.username,
    uid: user._id ? user._id.toString() : user.id,
    role: user.role,
  };
  return jwt.sign(payload, getJwtSecret(), {
    expiresIn: JWT_EXPIRES_IN,
    algorithm: JWT_ALGORITHM,
  });
}

function parseCookie(cookieHeader, name) {
  if (!cookieHeader) return '';
  for (const part of cookieHeader.split(';')) {
    const idx = part.indexOf('=');
    if (idx === -1) continue;
    const key = part.slice(0, idx).trim();
    if (key === name) {
      return decodeURIComponent(part.slice(idx + 1).trim());
    }
  }
  return '';
}

export function authenticateJWT(req, res, next) {
  const header = req.headers.authorization || '';
  const token = header.startsWith('Bearer ')
    ? header.slice(7).trim()
    : parseCookie(req.headers.cookie || '', AUTH_COOKIE_NAME);

  if (!token) {
    return res.status(401).json({ detail: 'Authentication required' });
  }
  try {
    const decoded = jwt.verify(token, getJwtSecret(), { algorithms: [JWT_ALGORITHM] });
    req.user = {
      id: decoded.uid,
      username: decoded.sub,
      role: decoded.role,
    };
    return next();
  } catch {
    return res.status(401).json({ detail: 'Invalid or expired token' });
  }
}

export function requireRole(...allowedRoles) {
  return (req, res, next) => {
    if (!req.user) {
      return res.status(401).json({ detail: 'Authentication required' });
    }
    if (!allowedRoles.includes(req.user.role)) {
      return res.status(403).json({
        detail: `Requires role: ${allowedRoles.join(', ')}`,
      });
    }
    return next();
  };
}
