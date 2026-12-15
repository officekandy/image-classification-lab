const { app, BrowserWindow, net, protocol, session, shell } = require('electron')
const { resolve, sep } = require('node:path')
const { pathToFileURL } = require('node:url')

const APP_ORIGIN = 'app://bundle'
const DIST_DIRECTORY = resolve(__dirname, '..', 'dist')

function isAppUrl(value) {
  try {
    const url = new URL(value)
    return url.protocol === 'app:' && url.host === 'bundle'
  } catch {
    return false
  }
}

protocol.registerSchemesAsPrivileged([
  {
    scheme: 'app',
    privileges: {
      standard: true,
      secure: true,
      supportFetchAPI: true,
      corsEnabled: true,
    },
  },
])

function registerAppProtocol() {
  protocol.handle('app', (request) => {
    let pathname
    try {
      pathname = decodeURIComponent(new URL(request.url).pathname)
    } catch {
      return new Response('Invalid asset path', { status: 400 })
    }

    const relativePath = pathname.replace(/^\/+/, '') || 'index.html'
    const filePath = resolve(DIST_DIRECTORY, relativePath)
    if (filePath !== DIST_DIRECTORY && !filePath.startsWith(`${DIST_DIRECTORY}${sep}`)) {
      return new Response('Asset not found', { status: 404 })
    }

    return net.fetch(pathToFileURL(filePath).href)
  })
}

function openExternalUrl(value) {
  const url = new URL(value)
  if (url.protocol === 'https:' || url.protocol === 'http:') {
    void shell.openExternal(url.href).catch((error) => {
      console.error('Could not open external link:', error)
    })
  }
}

function createWindow() {
  const window = new BrowserWindow({
    width: 1180,
    height: 820,
    minWidth: 760,
    minHeight: 600,
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  })

  window.webContents.setWindowOpenHandler(({ url }) => {
    openExternalUrl(url)
    return { action: 'deny' }
  })
  window.webContents.on('will-navigate', (event, url) => {
    if (!isAppUrl(url)) {
      event.preventDefault()
      openExternalUrl(url)
    }
  })

  void window.loadURL(`${APP_ORIGIN}/index.html`)
}

app.whenReady().then(() => {
  registerAppProtocol()
  session.defaultSession.setPermissionRequestHandler((webContents, permission, callback, details) => {
    const allowsCamera = permission === 'media'
      && details.mediaTypes?.includes('video') === true
      && details.mediaTypes.includes('audio') === false
      && isAppUrl(webContents.getURL())
    callback(allowsCamera)
  })
  session.defaultSession.setPermissionCheckHandler((_webContents, permission, requestingOrigin, details) => {
    return permission === 'media'
      && details.mediaType === 'video'
      && isAppUrl(details.securityOrigin ?? requestingOrigin)
  })
  createWindow()

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow()
  })
})

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit()
})
