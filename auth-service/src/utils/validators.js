import { NITJSR_EMAIL_RE } from '../config/env.js';

export class HttpError extends Error {
  constructor(statusCode, detail) {
    super(detail);
    this.statusCode = statusCode;
    this.detail = detail;
  }
}

export function isOfficialCollegeEmail(email) {
  return typeof email === 'string' && NITJSR_EMAIL_RE.test(email.trim());
}

export function validateSignupFields({ username, email, password }) {
  if (!username || username.trim().length < 3) {
    throw new HttpError(400, 'Username must be at least 3 characters');
  }
  if (!isOfficialCollegeEmail(email)) {
    throw new HttpError(400, 'Only official @nitjsr.ac.in email addresses are allowed');
  }
  if (!password || password.length < 6) {
    throw new HttpError(400, 'Password must be at least 6 characters');
  }
  return {
    username: username.trim(),
    email: email.trim().toLowerCase(),
    password,
  };
}
