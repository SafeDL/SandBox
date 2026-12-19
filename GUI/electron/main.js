const { app, BrowserWindow, Menu } = require('electron');
const path = require('path');
const { spawn } = require('child_process');

let mainWindow = null;
let backendInfo = null;

const FRONTEND_ENTRY = path.join(__dirname, '..', 'frontend', 'index.html');
const BACKEND_SCRIPT = path.join(__dirname, '..', 'backend', 'backend_core.py');

function startBackend() {
  const py = process.env.PYTHON || 'python3';
  // 以进程组方式拉起，便于统一清理
  const proc = spawn(py, [BACKEND_SCRIPT], {
    cwd: path.join(__dirname, '..'),
    env: { ...process.env },
    detached: true,
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  proc.on('exit', (code, signal) => {
    process.stdout.write(`[backend] exited code=${code} signal=${signal}\n`);
  });
  if (proc.stdout) proc.stdout.on('data', d => process.stdout.write(`[backend] ${d}`));
  if (proc.stderr) proc.stderr.on('data', d => process.stderr.write(`[backend-err] ${d}`));

  return { proc, pgid: proc.pid };
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1280,
    height: 800,
    minWidth: 1024,
    minHeight: 600,
    show: true,
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      nodeIntegration: false,
      contextIsolation: true,
      sandbox: true,
      devTools: process.env.NODE_ENV !== 'production',
    },
  });

  // 加载本地 HTML（前端无需改动）
  mainWindow.loadFile(FRONTEND_ENTRY);

  // 阻止新窗口在应用内打开，外链交给系统浏览器
  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    require('electron').shell.openExternal(url);
    return { action: 'deny' };
  });

  mainWindow.on('closed', () => { mainWindow = null; });
}

async function gracefulShutdown() {
  if (gracefulShutdown._running) return;
  gracefulShutdown._running = true;

  // 关闭窗口以触发渲染进程卸载
  if (mainWindow) {
    try { mainWindow.destroy(); } catch {}
    mainWindow = null;
  }

  // 结束后端及其子进程（向进程组发信号）
  if (backendInfo && backendInfo.pgid) {
    try { process.kill(-backendInfo.pgid, 'SIGTERM'); } catch {}
    const start = Date.now();
    while (Date.now() - start < 6000) {
      await new Promise(r => setTimeout(r, 200));
      try {
        process.kill(-backendInfo.pgid, 0);
      } catch {
        // 进程组不存在，说明已退出
        backendInfo = null;
        break;
      }
    }
    if (backendInfo) {
      try { process.kill(-backendInfo.pgid, 'SIGKILL'); } catch {}
      backendInfo = null;
    }
  }

  app.exit(0);
}

app.whenReady().then(() => {
  // 可选：等待后端打印“Server started ...”再 createWindow，这里为简洁直接创建窗口
  backendInfo = startBackend();
  createWindow();
});

// Linux/Windows：全部窗口关闭后退出
app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});

app.on('before-quit', (e) => {
  e.preventDefault();
  gracefulShutdown();
});

// 捕获信号与异常，确保清理
process.on('SIGINT', () => gracefulShutdown());
process.on('SIGTERM', () => gracefulShutdown());
process.on('uncaughtException', (err) => {
  console.error('Uncaught:', err);
  gracefulShutdown();
});
process.on('unhandledRejection', (err) => {
  console.error('UnhandledRejection:', err);
  gracefulShutdown();
});