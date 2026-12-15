import express from 'express';
import {
  createUser,
  listUsers,
  login,
  logout,
  me,
  register,
  sendOtp,
} from '../controllers/authController.js';
import { authenticateJWT, requireRole } from '../middleware/auth.js';

const router = express.Router();

router.post('/send-otp', sendOtp);
router.post('/register', register);
router.post('/login', login);
router.post('/logout', logout);
router.get('/me', authenticateJWT, me);
router.get('/users', authenticateJWT, requireRole('admin'), listUsers);
router.post('/users', authenticateJWT, requireRole('admin'), createUser);

export default router;
