# syntax=docker/dockerfile:1
FROM python:3.12-slim@sha256:46cb7cc2877e60fbd5e21a9ae6115c30ace7a077b9f8772da879e4590c18c2e3 AS base
ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /opt/test-worker
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --require-hashes --only-binary=:all: -r requirements.txt

FROM base AS build
COPY runtime.py .
# Only the pinned interpreter enters the native compiler. No Project data is present.
RUN python -I -B - <<'PY'
import hashlib, io, urllib.request, zipfile
url = "https://github.com/brettcannon/cpython-wasi-build/releases/download/v3.14.11/python-3.14.11-wasi_sdk-24.zip"
with urllib.request.urlopen(url, timeout=90) as response:
    data = response.read(20_000_000)
if hashlib.sha256(data).hexdigest() != "b14b2a33a64ab8b48cc21ab0fcc87d6164de8b60edb174d75a031ccea5112a81":
    raise ValueError("Unexpected CPython archive")
with zipfile.ZipFile(io.BytesIO(data)) as bundle:
    bundle.extractall("cpython")
PY
RUN python -I -B runtime.py --compile

FROM base
COPY --from=build /opt/test-worker/cpython/lib ./cpython/lib
COPY --from=build /opt/test-worker/cpython/LICENSE /opt/test-worker/cpython/module.sha256 /opt/test-worker/cpython/python.cwasm ./cpython/
COPY broker.py runtime.py preset.py ./
RUN install -d -m 0750 -o 10001 -g 100 /run/audrey-tests
USER 10001:100
COPY verify.py ./
RUN --network=none python -B verify.py
CMD ["python", "-I", "-B", "/opt/test-worker/broker.py"]
