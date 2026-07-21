import { defineConfig } from 'vite';
import { createActionMiddleware } from './lib/action-library.js';

function actionLibraryPlugin() {
  const middleware = createActionMiddleware();

  return {
    name: 'bangboo-action-library',
    configureServer(server) {
      server.middlewares.use(middleware);
    },
    configurePreviewServer(server) {
      server.middlewares.use(middleware);
    },
  };
}

export default defineConfig({
  plugins: [actionLibraryPlugin()],
  server: {
    host: '127.0.0.1',
    port: 5173,
  },
  preview: {
    host: '127.0.0.1',
    port: 4173,
  },
});
