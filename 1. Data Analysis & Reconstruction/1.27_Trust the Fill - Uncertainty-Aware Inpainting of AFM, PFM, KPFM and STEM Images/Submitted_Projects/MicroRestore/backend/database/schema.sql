-- Ejecuta este archivo una vez en el editor SQL de tu base de Neon.
-- Los píxeles, las medias y las desviaciones usan Float64 LE, fila por fila.
-- Cada matriz tiene 256 × 256 valores. En la máscara 1 significa faltante.
CREATE TABLE IF NOT EXISTS images (
    id UUID PRIMARY KEY,
    name TEXT NOT NULL,
    source TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    pixels BYTEA NOT NULL CHECK (octet_length(pixels) = 524288)
);

CREATE TABLE IF NOT EXISTS masks (
    id UUID PRIMARY KEY,
    image_id UUID NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    type TEXT NOT NULL,
    fraction DOUBLE PRECISION NOT NULL CHECK (fraction > 0 AND fraction < 1),
    seed BIGINT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    mask BYTEA NOT NULL CHECK (octet_length(mask) = 65536),
    UNIQUE (image_id, id)
);

CREATE TABLE IF NOT EXISTS reconstructions (
    id UUID PRIMARY KEY,
    image_id UUID NOT NULL,
    mask_id UUID NOT NULL,
    method TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    mean BYTEA NOT NULL CHECK (octet_length(mean) = 524288),
    sigma BYTEA NOT NULL CHECK (octet_length(sigma) = 524288),
    -- Evita combinar una imagen con una máscara de otra.
    FOREIGN KEY (image_id, mask_id) REFERENCES masks(image_id, id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS metrics (
    reconstruction_id UUID PRIMARY KEY REFERENCES reconstructions(id) ON DELETE CASCADE,
    data JSONB NOT NULL CHECK (jsonb_typeof(data) = 'object')
);

CREATE INDEX IF NOT EXISTS idx_images_recent ON images(created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_reconstructions_recent ON reconstructions(created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_reconstructions_origin ON reconstructions(image_id, mask_id);
