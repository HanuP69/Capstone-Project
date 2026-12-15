import crypto from 'node:crypto';
import { MAX_OTP_ATTEMPTS, OTP_TTL_MS } from '../config/env.js';
import { signAccessToken } from '../middleware/auth.js';
import { hashOtp, Otp, verifyOtpHash } from '../models/Otp.js';
import { hashPassword, User, VALID_ROLES } from '../models/User.js';
import { sendOtpEmail } from '../utils/mailer.js';
import { HttpError, validateSignupFields } from '../utils/validators.js';

export async function requestSignupOtp(input) {
  const { username, email } = validateSignupFields(input);

  const existing = await User.findOne({ $or: [{ username }, { email }] });
  if (existing) {
    throw new HttpError(409, 'Username or email is already registered');
  }

  const otp = String(crypto.randomInt(100000, 1000000));
  const otpHash = hashOtp(email, otp);
  const expiresAt = new Date(Date.now() + OTP_TTL_MS);

  await Otp.findOneAndUpdate(
    { email },
    { email, otpHash, attempts: 0, expiresAt },
    { upsert: true, new: true }
  );

  const mailResult = await sendOtpEmail(email, otp);
  const response = {
    ok: true,
    message: mailResult.delivered
      ? `OTP sent to ${email}`
      : `SMTP not configured — dev OTP generated for ${email}`,
  };
  if (!mailResult.delivered && process.env.NODE_ENV !== 'production') {
    response.devOtp = mailResult.devOtp;
  }
  return response;
}

export async function registerWithOtp(input) {
  const { username, email, password } = validateSignupFields(input);
  const otp = input?.otp ? String(input.otp).trim() : '';
  if (!/^\d{6}$/.test(otp)) {
    throw new HttpError(400, 'Valid 6-digit OTP is required');
  }

  const otpRecord = await Otp.findOne({ email });
  if (!otpRecord || otpRecord.expiresAt <= new Date()) {
    if (otpRecord) await Otp.deleteOne({ _id: otpRecord._id });
    throw new HttpError(400, 'OTP expired or not requested. Please request a new OTP.');
  }

  if (otpRecord.attempts >= MAX_OTP_ATTEMPTS) {
    await Otp.deleteOne({ _id: otpRecord._id });
    throw new HttpError(429, 'Too many invalid OTP attempts. Please request a new OTP.');
  }

  if (!verifyOtpHash(email, otp, otpRecord.otpHash)) {
    otpRecord.attempts += 1;
    await otpRecord.save();
    throw new HttpError(400, 'Invalid OTP');
  }

  const existing = await User.findOne({ $or: [{ username }, { email }] });
  if (existing) {
    throw new HttpError(409, 'Username or email already exists');
  }

  await Otp.deleteOne({ _id: otpRecord._id });

  const passwordHash = await hashPassword(password);
  const user = await User.create({
    username,
    email,
    passwordHash,
    role: 'viewer',
  });
  return user.toSafeJSON();
}

export async function loginUser({ username, password }) {
  if (!username || !password) {
    throw new HttpError(400, 'Username and password are required');
  }

  const identifier = username.trim();
  const user = await User.findOne({
    $or: [{ username: identifier }, { email: identifier.toLowerCase() }],
  });
  if (!user || !user.isActive || !(await user.verifyPassword(password))) {
    throw new HttpError(401, 'Invalid username or password');
  }

  return {
    token: signAccessToken(user),
    user: user.toSafeJSON(),
  };
}

export async function getUserProfile(userId) {
  const user = await User.findById(userId);
  if (!user || !user.isActive) {
    throw new HttpError(401, 'User not found or inactive');
  }
  return user.toSafeJSON();
}

export async function listAllUsers() {
  const users = await User.find().sort({ createdAt: 1 });
  return users.map((u) => u.toSafeJSON());
}

export async function createManagedUser({ username, email, password, role = 'viewer' }) {
  if (!VALID_ROLES.includes(role)) {
    throw new HttpError(400, `Role must be one of: ${VALID_ROLES.join(', ')}`);
  }
  if (!username || username.trim().length < 3 || !password || password.length < 6) {
    throw new HttpError(400, 'Valid username (3+) and password (6+) required');
  }

  const passwordHash = await hashPassword(password);
  const user = await User.create({
    username: username.trim(),
    email: email ? email.trim().toLowerCase() : undefined,
    passwordHash,
    role,
  });
  return user.toSafeJSON();
}

export async function seedDefaultUsers() {
  if (process.env.SEED_DEFAULT_USERS === '0') return;
  const count = await User.countDocuments();
  if (count > 0) return;

  const defaults = [
    { username: 'admin', password: process.env.DEFAULT_ADMIN_PASSWORD || 'admin123', role: 'admin' },
    { username: 'researcher', password: process.env.DEFAULT_RESEARCHER_PASSWORD || 'researcher123', role: 'researcher' },
    { username: 'viewer', password: process.env.DEFAULT_VIEWER_PASSWORD || 'viewer123', role: 'viewer' },
  ];

  for (const item of defaults) {
    const passwordHash = await hashPassword(item.password);
    await User.create({ username: item.username, passwordHash, role: item.role });
  }
  console.log('Seeded default MongoDB users (admin, researcher, viewer)');
}
