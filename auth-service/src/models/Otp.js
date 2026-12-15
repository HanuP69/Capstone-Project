import crypto from 'node:crypto';
import mongoose from 'mongoose';

const otpSchema = new mongoose.Schema(
  {
    email: {
      type: String,
      required: true,
      unique: true,
      lowercase: true,
      trim: true,
    },
    otpHash: {
      type: String,
      required: true,
    },
    attempts: {
      type: Number,
      default: 0,
    },
    expiresAt: {
      type: Date,
      required: true,
      index: { expires: 0 },
    },
  },
  { timestamps: true }
);

export function hashOtp(email, otp) {
  const secret = process.env.JWT_SECRET || 'otp-dev-secret';
  return crypto.createHmac('sha256', secret).update(`${email.toLowerCase()}:${otp}`).digest('hex');
}

export function verifyOtpHash(email, otp, expectedHash) {
  const actual = hashOtp(email, otp);
  if (actual.length !== expectedHash.length) return false;
  return crypto.timingSafeEqual(Buffer.from(actual, 'hex'), Buffer.from(expectedHash, 'hex'));
}

export const Otp = mongoose.models.Otp || mongoose.model('Otp', otpSchema);
