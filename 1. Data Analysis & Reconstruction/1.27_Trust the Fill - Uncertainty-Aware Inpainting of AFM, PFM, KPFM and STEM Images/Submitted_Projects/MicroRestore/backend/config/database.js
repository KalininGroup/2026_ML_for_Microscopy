// Nunca envíes DATABASE_URL al navegador. El cliente usa consultas HTTP a Neon.
let cachedUrl;
let client;

export async function getSql() {
  const url = process.env.DATABASE_URL?.trim();
  if (!url) {
    if (process.env.VERCEL || process.env.VERCEL_ENV || process.env.NODE_ENV === 'production') {
      const error = new Error('Configura DATABASE_URL en las variables del servidor.');
      error.code = 'DATABASE_NOT_CONFIGURED';
      error.status = 503;
      throw error;
    }
    return null; // Prueba local sin claves.
  }
  if (!client || cachedUrl !== url) {
    const { neon } = await import('@neondatabase/serverless');
    client = neon(url);
    cachedUrl = url;
  }
  return client;
}
