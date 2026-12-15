import nodemailer from 'nodemailer';

export function isSmtpConfigured() {
  return Boolean(process.env.SMTP_HOST && process.env.SMTP_USER && process.env.SMTP_PASS);
}

export async function sendOtpEmail(toEmail, otp) {
  if (!isSmtpConfigured()) {
    console.log(`[DEV OTP] ${toEmail} -> ${otp} (set SMTP_HOST, SMTP_USER, SMTP_PASS in .env to send real emails)`);
    return { delivered: false, devOtp: otp };
  }

  const transporter = nodemailer.createTransport({
    host: process.env.SMTP_HOST,
    port: Number(process.env.SMTP_PORT || 587),
    secure: Number(process.env.SMTP_PORT || 587) === 465,
    auth: {
      user: process.env.SMTP_USER,
      pass: process.env.SMTP_PASS,
    },
  });

  await transporter.sendMail({
    from: process.env.SMTP_FROM || process.env.SMTP_USER,
    to: toEmail,
    subject: 'NITJ Groundedness Verification · Your Signup OTP',
    text: `Your verification OTP is: ${otp}\n\nThis code expires in 10 minutes.`,
    html: `<p>Your verification OTP is: <strong style="font-size:20px;letter-spacing:2px;">${otp}</strong></p><p>This code expires in 10 minutes.</p>`,
  });

  return { delivered: true };
}
