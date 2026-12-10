import assert from 'node:assert/strict';
import test from 'node:test';
import { authenticateJWT, requireRole, signAccessToken } from '../src/middleware/auth.js';
import { hashPassword, User } from '../src/models/User.js';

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

test('authenticateJWT rejects missing or invalid token', () => {
  const reqMissing = { headers: {} };
  const resMissing = mockRes();
  authenticateJWT(reqMissing, resMissing, () => {});
  assert.equal(resMissing.statusCode, 401);

  const reqBad = { headers: { authorization: 'Bearer invalid.jwt.token' } };
  const resBad = mockRes();
  authenticateJWT(reqBad, resBad, () => {});
  assert.equal(resBad.statusCode, 401);
});
