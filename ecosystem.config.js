module.exports = {
  apps: [
    {
      name: "tron",
      script: "harness.py",
      interpreter: process.env.TRON_PYTHON || "python",
      cwd: __dirname,
      autorestart: true,
      max_restarts: 20,
      min_uptime: "10s",
      restart_delay: 4000,
      watch: false,
      time: true,
      merge_logs: true,
      out_file: "./state/tron-out.log",
      error_file: "./state/tron-err.log",
      env: { PYTHONUNBUFFERED: "1" }
    }
  ]
};
