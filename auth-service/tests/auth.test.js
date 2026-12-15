import assert from 'node:assert/strict';
import test from 'node:test';
import { authenticateJWT, requireRole, signAccessToken } from '../src/middleware/auth.js';
import { hashOtp, verifyOtpHash } from '../src/models/Otp.js';
import { hashPassword, User } from '../src/models/User.js';
import { isOfficialCollegeEmail } from '../src/utils/validators.js';

function mockRes() {
  const res = { statusCode: 200, body: null };
  res.status = (code) => {
    res.statusCode = code;
    return res;
  };
  res.json = (data) => {
    res.body = data;
    return res;
  };
  return res;
}

test('bcrypt hashes and verifies password', async () => {
  const hash = await hashPassword('MySecret123!');
  assert.ok(hash.startsWith('$2'));
  const user = new User({ username: 'alice', passwordHash: hash, role: 'viewer' });
  assert.equal(await user.verifyPassword('MySecret123!'), true);
  assert.equal(await user.verifyPassword('WrongPass'), false);
});

test('JWT signs, authenticates, and enforces RBAC roles', () => {
  process.env.JWT_SECRET = 'unit-test-secret';
  const token = signAccessToken({ id: '507f1f77bcf86cd799439011', username: 'bob', role: 'viewer' });

  const req = { headers: { authorization: `Bearer ${token}` } };
  const res = mockRes();
  let nextCalled = false;
  authenticateJWT(req, res, () => { nextCalled = true; });
  assert.equal(nextCalled, true);
  assert.equal(req.user.username, 'bob');
  assert.equal(req.user.role, 'viewer');

  const resForbidden = mockRes();
  let adminNext = false;
  requireRole('admin')(req, resForbidden, () => { adminNext = true; });
  assert.equal(adminNext, false);
  assert.equal(resForbidden.statusCode, 403);

  const resAllowed = mockRes();
  let viewerNext = false;
  requireRole('viewer', 'admin')(req, resAllowed, () => { viewerNext = true; });
  assert.equal(viewerNext, true);
});

test('authenticateJWT accepts HttpOnly cookie and rejects missing/invalid token', () => {
  process.env.JWT_SECRET = 'unit-test-secret';
  const token = signAccessToken({ id: '507f1f77bcf86cd799439011', username: 'cookieuser', role: 'admin' });
  const reqCookie = { headers: { cookie: `foo=bar; access_token=${encodeURIComponent(token)}` } };
  const resCookie = mockRes();
  let cookieNext = false;
  authenticateJWT(reqCookie, resCookie, () => { cookieNext = true; });
  assert.equal(cookieNext, true);
  assert.equal(reqCookie.user.username, 'cookieuser');
  assert.equal(reqCookie.user.role, 'admin');

  const reqMissing = { headers: {} };
  const resMissing = mockRes();
  authenticateJWT(reqMissing, resMissing, () => {});
  assert.equal(resMissing.statusCode, 401);

  const reqBad = { headers: { authorization: 'Bearer invalid.jwt.token' } };
  const resBad = mockRes();
  authenticateJWT(reqBad, resBad, () => {});
  assert.equal(resBad.statusCode, 401);
});

test('only @nitjsr.ac.in emails are accepted and OTP hashes verify', () => {
  assert.equal(isOfficialCollegeEmail('student@nitjsr.ac.in'), true);
  assert.equal(isOfficialCollegeEmail('2023UGCS001@NITJSR.AC.IN'), true);
  assert.equal(isOfficialCollegeEmail('user@gmail.com'), false);
  assert.equal(isOfficialCollegeEmail('user@nitjsr.ac.in.evil.com'), false);

  const otpHash = hashOtp('student@nitjsr.ac.in', '482910');
  assert.equal(verifyOtpHash('student@nitjsr.ac.in', '482910', otpHash), true);
  assert.equal(verifyOtpHash('student@nitjsr.ac.in', '000000', otpHash), false);
});
