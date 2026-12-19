# The tool as a container, for amd64 and arm64. Build it from the folder shared/, as the judge's checker lives beside the app:
#   docker build -f shared/app/server/Dockerfile -t grounded shared
FROM python:3.13.18-slim-trixie

# No package newer than this day, so the same source gives the same container next year. Move the day when you update
RUN --mount=from=ghcr.io/astral-sh/uv:0.13.16,source=/uv,target=/bin/uv --mount=target=/src,rw \
  uv pip install --system --no-cache --exclude-newer 2026-12-16 /src/app

# One folder to keep: images, masks, results. Also .config, with the lab's address and the secret that signs messages to it
RUN useradd --uid 1000 --create-home grounded && install -d -o grounded -g grounded /data
USER grounded
# No VOLUME line on purpose. With one, "docker run" without a folder would keep everything in a hidden place that "--rm" deletes. So the tool
# sees that nothing is mounted, and refuses to start

# Every option of "grounded serve" can be set like this: --object is GROUNDED_OBJECT. GROUNDED_HOST lets Docker reach the page.
# The page has no sign-in, so publish the port to your own computer only: -p 127.0.0.1:8321:8321
ENV PYTHONUNBUFFERED=1 XDG_CONFIG_HOME=/data/.config GROUNDED_HOST=0.0.0.0 GROUNDED_PORT=8321 GROUNDED_NO_BROWSER=1
EXPOSE 8321 8400
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --start-interval=2s \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8321/healthz', timeout=4)"]
ENTRYPOINT ["grounded"]
CMD ["serve", "/data"]
