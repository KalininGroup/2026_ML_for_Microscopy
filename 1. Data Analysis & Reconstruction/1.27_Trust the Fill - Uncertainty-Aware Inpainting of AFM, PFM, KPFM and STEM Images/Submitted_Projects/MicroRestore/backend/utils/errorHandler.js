export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

export function requireValue(condition, message, status = 400) {
  if (!condition) throw new ApiError(status, message);
}

export function errorResponse(error) {
  if (error instanceof ApiError) return Response.json({error:error.message}, {status:error.status});
  if (error?.code === 'DATABASE_NOT_CONFIGURED') {
    return Response.json({error:'Configura DATABASE_URL en Vercel.'}, {status:503});
  }
  if (error?.code === '23503') {
    return Response.json({error:'La imagen o máscara ya no está disponible.'}, {status:409});
  }
  // Los mensajes del controlador SQL y de los proveedores podrían contener datos privados.
  if (error?.code === '42P01') {
    return Response.json({error:'Inicializa el esquema con database/schema.sql en Neon.'}, {status:503});
  }
  if (error?.name === 'NeonDbError' || error?.name === 'DatabaseError') {
    return Response.json({error:'No se pudo consultar Neon. Revisa conexión, permisos y esquema.'}, {status:503});
  }
  return Response.json({error:'No se pudo completar el análisis. Revisa la configuración del servidor.'}, {status:500});
}
