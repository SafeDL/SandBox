const { contextBridge } = require('electron');

// 如果未来需要与主进程通信，可在这里暴露白名单 API。
// 目前前端不需要任何 Electron 特权，保持空即可，安全。
contextBridge.exposeInMainWorld('appAPI', {});