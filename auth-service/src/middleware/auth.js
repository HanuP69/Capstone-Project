import jwt from 'jsonwebtoken';

export const AUTH_COOKIE_NAME = 'access_token';

export function getJwtSecret() {
  return process.env.JWT_SECRET || 'dev-only-change-in-env';
}

export function signAccessToken(user) {
  const payload = {
    sub: user.username,
    uid: user._id ? user._id.toString() : user.id,
    role: user.role,
  };
  return jwt.sign(payload, getJwtSecret(), {
    expiresIn: process.env.JWT_EXPIRES_IN || '1h',
    algorithm: 'HS256',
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
  let token = '';
  if (header.startsWith('Bearer ')) {
    token = header.slice(7).trim();
  } else {
    token = parseCookie(req.headers.cookie || '', AUTH_COOKIE_NAME);
  }
  if (!token) {
    return res.status(401).json({ detail: 'Authentication required' });
  }
  try {
    const decoded = jwt.verify(token, getJwtSecret(), { algorithms: ['HS256'] });
    req.user = {
      id: decoded.uid,
      username: decoded.sub,
      role: decoded.role,
    };
    return next();
  } catch (err) {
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
