import cors from 'cors';
import 'dotenv/config';
import express from 'express';
import mongoose from 'mongoose';

import { CORS_ORIGINS, MONGO_URI, PORT } from './config/env.js';
import authRoutes from './routes/auth.js';
import { seedDefaultUsers } from './services/authService.js';

const app = express();
app.use(
  cors({
    origin: CORS_ORIGINS,
    credentials: true,
    allowedHeaders: ['Content-Type', 'Authorization'],
  })
);
app.use(express.json());

app.get('/', (_req, res) => {
  res.json({
    service: 'NITJ Auth Service',
    status: 'ok',
    endpoints: ['/api/health', '/api/auth/send-otp', '/api/auth/register', '/api/auth/login', '/api/auth/logout', '/api/auth/me'],
  });
});

app.get('/api/health', (_req, res) => {
  res.json({
    status: 'ok',
    dbState: mongoose.connection.readyState === 1 ? 'connected' : 'disconnected',
  });
});

app.use('/api/auth', authRoutes);

async function start() {
  await mongoose.connect(MONGO_URI);
  console.log(`Connected to MongoDB: ${MONGO_URI}`);
  await seedDefaultUsers();
  app.listen(PORT, () => {
    console.log(`Auth service running on http://127.0.0.1:${PORT}`);
  });
}

start().catch((err) => {
  console.error('Failed to start auth service:', err);
  process.exit(1);
});
