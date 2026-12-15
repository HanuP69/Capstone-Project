import cors from 'cors';
import 'dotenv/config';
import express from 'express';
import mongoose from 'mongoose';

import { hashPassword, User } from './models/User.js';
import authRoutes from './routes/auth.js';

const PORT = Number(process.env.PORT || 4000);
const MONGO_URI = process.env.MONGO_URI || 'mongodb://127.0.0.1:27017/nitj_auth';
const CORS_ORIGINS = (process.env.CORS_ORIGIN || 'http://127.0.0.1:5173,http://127.0.0.1:8000').split(',');

const app = express();
app.use(cors({
  origin: CORS_ORIGINS,
  credentials: true,
  allowedHeaders: ['Content-Type', 'Authorization'],
}));
app.use(express.json());

app.get('/', (_req, res) => {
  res.type('html').send(`<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>NITJ Auth Service (MongoDB + bcrypt + JWT)</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 560px; margin: 40px auto; padding: 0 16px; color: #1a1a1a; }
    .card { border: 1px solid #ddd; border-radius: 10px; padding: 16px; margin-bottom: 16px; }
    input, button { padding: 8px 10px; margin: 4px 0; font: inherit; }
    input { width: 100%; box-sizing: border-box; border: 1px solid #ccc; border-radius: 6px; }
    button { cursor: pointer; border: 0; border-radius: 6px; background: #1f5eff; color: #fff; font-weight: 600; }
    button.sec { background: #eee; color: #111; }
    pre { background: #f6f8fa; padding: 10px; border-radius: 6px; overflow-x: auto; font-size: 12px; }
  </style>
</head>
<body>
  <h2>NITJ Auth Service</h2>
  <p>MongoDB + bcrypt + JWT running on port ${PORT}. <a href="/api/health">/api/health</a></p>
  <div class="card">
    <input id="u" placeholder="Username (e.g. admin / researcher / viewer)">
    <input id="p" type="password" placeholder="Password (e.g. admin123)">
    <div style="display:flex;gap:8px;margin-top:8px;">
      <button onclick="callAuth('/api/auth/login')">Login</button>
      <button class="sec" onclick="callAuth('/api/auth/register')">Register</button>
      <button class="sec" onclick="callMe()">GET /api/auth/me</button>
    </div>
  </div>
  <pre id="out">Response will appear here...</pre>
  <script>
    let token = '';
    async function callAuth(path) {
      const res = await fetch(path, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username: u.value, password: p.value })
      });
      const data = await res.json();
      if (data.access_token) token = data.access_token;
      out.textContent = JSON.stringify({ status: res.status, data }, null, 2);
    }
    async function callMe() {
      const res = await fetch('/api/auth/me', {
        headers: token ? { Authorization: 'Bearer ' + token } : {}
      });
      out.textContent = JSON.stringify({ status: res.status, data: await res.json() }, null, 2);
    }
  </script>
</body>
</html>`);
});

app.get('/api/health', (_req, res) => {
  res.json({
    status: 'ok',
    dbState: mongoose.connection.readyState === 1 ? 'connected' : 'disconnected',
  });
});

app.use('/api/auth', authRoutes);

async function seedDefaultUsers() {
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
