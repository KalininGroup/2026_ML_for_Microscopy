// Dev server on port 5173. /api is forwarded to the backend, so the client always uses relative URLs
// (the same code works when the server serves client/dist itself).
export default {
  server: {
    port: 5173,
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
};
