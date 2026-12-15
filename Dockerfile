FROM node:22.19.0-bookworm-slim@sha256:4a4884e8a44826194dff92ba316264f392056cbe243dcc9fd3551e71cea02b90 AS frontend

WORKDIR /build
COPY dashboard/frontend/package.json dashboard/frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY dashboard/frontend/index.html dashboard/frontend/tsconfig.json dashboard/frontend/vite.config.ts ./
COPY dashboard/frontend/src ./src
COPY dashboard/frontend/public ./public
RUN npm run build

FROM python:3.14.6-slim-bookworm@sha256:4c92ffcde4dd6f1ff72a24518f49fd4990b27134987dfa31a733badde66df9f8 AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMBA_NUM_THREADS=1 \
    NUMBA_CACHE_DIR=/app/cache/numba \
    NUMBA_CPU_NAME=generic \
    RESPIRATRACK_HOST=0.0.0.0

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libsndfile1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 respiratrack \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin respiratrack \
    && install -d -o 10001 -g 10001 /app/cache

COPY dashboard/backend/requirements.txt dashboard/backend/requirements-linux.txt /tmp/dependencies/
RUN pip install --no-cache-dir --only-binary=:all: \
    -r /tmp/dependencies/requirements.txt -c /tmp/dependencies/requirements-linux.txt

COPY dashboard/backend/app /app/dashboard/backend/app
COPY --from=frontend /build/dist /app/dashboard/frontend/dist
COPY src/streaming.py src/detector.py src/features.py src/paths.py /app/src/
COPY out/clip_model.joblib out/detector_config.json /app/out/

USER 10001:10001
WORKDIR /app/dashboard/backend
# Compile portable feature kernels during the build and verify the frozen model loads.
RUN python -B -c "from app.inference import Model; Model()"
EXPOSE 10000
CMD ["python", "-B", "-m", "app"]
