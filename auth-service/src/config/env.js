export const PORT = Number(process.env.PORT || 4000);
export const MONGO_URI = process.env.MONGO_URI || 'mongodb://127.0.0.1:27017/nitj_auth';
export const CORS_ORIGINS = (
  process.env.CORS_ORIGIN || 'http://127.0.0.1:5173,http://127.0.0.1:8000'
).split(',');

export const AUTH_COOKIE_NAME = 'access_token';
export const JWT_ALGORITHM = 'HS256';
export const JWT_EXPIRES_IN = process.env.JWT_EXPIRES_IN || '1h';

export function getJwtSecret() {
  return process.env.JWT_SECRET || 'dev-only-change-in-env';
}

export const COOKIE_OPTIONS = {
  httpOnly: true,
  sameSite: 'lax',
  secure: process.env.NODE_ENV === 'production',
  path: '/',
  maxAge: 60 * 60 * 1000,
};

export const CLEAR_COOKIE_OPTIONS = {
  httpOnly: true,
  sameSite: 'lax',
  secure: process.env.NODE_ENV === 'production',
  path: '/',
};

export const OTP_TTL_MS = 10 * 60 * 1000;
export const MAX_OTP_ATTEMPTS = 5;
export const NITJSR_EMAIL_RE = /^[a-zA-Z0-9._%+-]+@nitjsr\.ac\.in$/i;
