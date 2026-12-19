# Cómo subir tus avances
**Regla principal:** trabaja dentro de tu carpeta en `archive/contributions/` (`ErikaCA99`, `SaulCr0c0` o `coordinacion`). Así nadie pisa el trabajo de otro.

## Opción fácil (sin usar la terminal)
1. Acepta la invitación que te llega de GitHub (o por correo).
2. Entra a tu carpeta en la web → **Add file → Upload files** → arrastra tus archivos.
3. Abajo escribe qué subiste y pulsa **Commit changes**.

## Con git
```bash
git clone https://github.com/IEQ369/TrustSEM.git
cd TrustSEM
# ...trabaja en tu carpeta...
git pull --rebase
git add archive/contributions/TU_CARPETA
git commit -m "avance: hoja de imágenes"
git push
```

## En cada entrega, anota en un `NOTAS.md`
- Qué hiciste y qué encontraste.
- Qué dudas te quedan.
- Qué herramientas de IA usaste.

## No subas
Claves o contraseñas, chats privados, datos personales, ni el dataset completo de 4 GB.
