"""Container reproducibility and non-root ownership contracts."""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
AUDREY_DOCKERFILE = ROOT / "docker" / "audrey.Dockerfile"
AUDREY_MAIN = ROOT / "src" / "audrey" / "main.py"
PROJECT = ROOT / "pyproject.toml"
UI_DOCKERFILE = ROOT / "web" / "Dockerfile"
UI_NGINX_TEMPLATE = ROOT / "web" / "docker" / "default.conf.template"
UI_VITE_CONFIG = ROOT / "web" / "vite.config.ts"
UI_INDEX = ROOT / "web" / "index.html"
UI_FAVICON = ROOT / "web" / "src" / "assets" / "brand" / "builtryte-favicon.png"
TOOLS_DOCKERFILE = ROOT / "docker" / "custom-tools.Dockerfile"
FETCHER_DOCKERFILE = ROOT / "docker" / "media-fetcher.Dockerfile"
WORKER_DOCKERFILE = ROOT / "docker" / "media-worker.Dockerfile"
WHISPER_BAKE_SCRIPT = ROOT / "docker" / "bake_whisper.py"
COMPOSE = ROOT / "compose.yaml"
CONFIG = ROOT / "config.yaml"


def _text(path: Path) -> str:
    return path.read_text()


def _arg_default(text: str, name: str) -> str:
    match = re.search(rf"^ARG {name}=(\d+)$", text, re.MULTILINE)
    assert match, f"{name} must have an explicit numeric default"
    return match.group(1)


def test_coding_worker_has_only_a_private_socket_and_bounded_disposable_storage():
    services = yaml.safe_load(_text(COMPOSE))["services"]
    worker = services["audrey-code-worker"]
    assert worker["build"] == "./code-worker"
    assert worker["network_mode"] == "none" and worker["read_only"] is True
    assert not {"networks", "ports", "environment", "env_file", "privileged", "devices"} & worker.keys()
    assert worker["user"] == "10001:100" and worker["cap_drop"] == ["ALL"]
    assert worker["security_opt"] == ["no-new-privileges:true"]
    assert worker["mem_limit"] == worker["memswap_limit"] == "512m"
    assert worker["pids_limit"] == 32 and worker["cpus"] == 1
    assert "size=16m" in worker["tmpfs"][0]
    assert worker["volumes"] == ["test-socket:/run/audrey-tests"]
    socket, = [v for v in services["audrey"]["volumes"] if isinstance(v, dict) and v["source"] == "test-socket"]
    assert socket["read_only"] and socket["target"] == "/run/audrey-tests"
    image = _text(ROOT / "code-worker" / "Dockerfile")
    assert "--require-hashes" in image and "USER 10001:100" in image
    assert "RUN --network=none python -B verify.py" in image


def test_python_services_install_from_the_workspace_lock():
    expected_packages = {
        AUDREY_DOCKERFILE: "audrey",
        TOOLS_DOCKERFILE: "audrey-custom-tools",
    }
    for path, package in expected_packages.items():
        text = _text(path)
        assert "COPY pyproject.toml uv.lock /app/" in text
        assert "COPY tools-server/pyproject.toml /app/tools-server/pyproject.toml" in text
        assert f"uv sync --locked --no-dev --package {package}" in text
        assert "--no-install-workspace --no-cache" in text
        assert "uv pip compile" not in text


def test_native_ui_build_is_self_contained_and_not_duplicated_in_backend():
    audrey = _text(AUDREY_DOCKERFILE)
    main = _text(AUDREY_MAIN)
    project = _text(PROJECT)
    ui = _text(UI_DOCKERFILE)
    vite = _text(UI_VITE_CONFIG)
    compose = yaml.safe_load(COMPOSE.read_text())

    assert "COPY images /workspace/images" not in audrey
    assert "FROM node:" not in audrey
    assert "web-build" not in audrey
    assert "src/audrey/static/app" not in audrey
    assert "native_ui_router" not in main
    assert "upload_ui_router" not in main
    assert "src/audrey/static/app" not in project
    assert "COPY --from=build --chown=101:101 /workspace/dist" in ui
    assert (
        "nginxinc/nginx-unprivileged:1.30.4-alpine3.24@"
        "sha256:442753882674b49ae2c1de83ed67896131c0777f56df5005e356e62bc3f7e7ce"
        in ui
    )
    assert "USER 101" in ui
    assert 'outDir: "dist"' in vite
    assert "../src/audrey/static/app" not in vite
    for asset in (
        "audrey2.png",
        "audrey3.png",
        "audrey7.png",
        "audrey8.png",
        "cloudModel.png",
        "localModel.png",
        "search.png",
    ):
        assert (ROOT / "web" / "src" / "assets" / "models" / asset).is_file()

    service = compose["services"]["audrey-ui"]
    backend = compose["services"]["audrey"]
    assert "audrey-ai" not in compose["services"]
    assert backend["container_name"] == "audrey"
    assert backend["image"] == "audrey:latest"
    assert set(backend["networks"]) == {"ollama-net", "media-net", "fetch-net"}
    assert all(config is None for config in backend["networks"].values())
    assert service["build"] == {"context": "./web", "dockerfile": "Dockerfile"}
    assert service["depends_on"]["audrey"]["condition"] == "service_healthy"
    assert service["networks"] == ["ollama-net"]
    assert service["ports"] == ["127.0.0.1:${AUDREY_UI_PORT:-8090}:8080"]
    assert service["environment"]["AUDREY_UPSTREAM"] == (
        "${AUDREY_UI_UPSTREAM:-http://audrey:8000}"
    )
    assert service["cap_drop"] == ["ALL"]
    assert service["security_opt"] == ["no-new-privileges:true"]
    assert "AUDREY_NATIVE_UI_ENABLED" not in backend["environment"]
    assert compose["services"]["custom-tools"]["environment"]["AUDREY_URL"] == (
        "${AUDREY_URL:-http://audrey:8000}"
    )
    for sidecar in ("media-worker", "media-fetcher"):
        assert compose["services"][sidecar]["depends_on"]["audrey"] == {
            "condition": "service_healthy"
        }
        assert (
            compose["services"][sidecar]["environment"]["AUDREY_ENDPOINT"]
            == "http://audrey:8000"
        )
    assert compose["services"]["audrey"]["labels"] == {
        "net.unraid.docker.icon": (
            "${AUDREY_REPO_DIR:-/mnt/user/appdata/audrey_ai_2.0}/"
            "web/src/assets/models/audrey2.png"
        )
    }
    icon_prefix = "${AUDREY_REPO_DIR:-/mnt/user/appdata/audrey_ai_2.0}/"
    for service in ("audrey", "audrey-ui", "custom-tools"):
        icon = compose["services"][service]["labels"]["net.unraid.docker.icon"]
        assert icon.startswith(icon_prefix)
        assert (ROOT / icon.removeprefix(icon_prefix)).is_file(), icon


def test_native_ui_proxy_preserves_auth_streams_uploads_and_static_boundaries():
    template = _text(UI_NGINX_TEMPLATE)

    assert "location ~ ^/(api|v1)(/|$)" in template
    assert "proxy_set_header Cf-Access-Jwt-Assertion" in template
    assert "proxy_buffering off;" in template
    assert "proxy_request_buffering off;" in template
    assert "proxy_read_timeout 3600s;" in template
    assert "resolver 127.0.0.11 valid=10s ipv6=off;" in template
    assert "set $audrey_upstream ${AUDREY_UPSTREAM};" in template
    assert template.count("proxy_pass $audrey_upstream;") == 2
    assert "client_max_body_size ${AUDREY_UI_MAX_BODY_SIZE};" in template
    assert "location ^~ /assets/" in template
    assert "try_files $uri =404;" in template
    assert "try_files $uri $uri/ /index.html;" in template
    assert "default-src 'self'" in template


def test_native_ui_proxy_keeps_upstream_cache_policy_and_error_security_headers():
    template = _text(UI_NGINX_TEMPLATE)

    # API streams/downloads choose their own policy. The proxy only supplies
    # no-store when the backend omitted one, including on an error response.
    assert 'map $upstream_http_cache_control $audrey_api_cache_control' in template
    assert re.search(
        r'map \$upstream_http_cache_control \$audrey_api_cache_control \{'
        r'\s*default "";\s*"" "no-store";\s*\}', template,
    )
    assert '~^/(api|v1)(/|$) $audrey_api_cache_control;' in template
    assert '/openapi.json $audrey_api_cache_control;' in template
    assert 'add_header Cache-Control $audrey_cache_control always;' in template
    assert 'proxy_hide_header Cache-Control' not in template

    # Successful content-addressed assets keep the long cache lifetime; failed
    # asset requests do not acquire that policy. Static HTML stays no-store.
    assert 'map $status $audrey_asset_cache_control' in template
    assert re.search(
        r'map \$status \$audrey_asset_cache_control \{\s*default "no-store";',
        template,
    )
    for status in (200, 206, 304):
        assert f'{status} "public, max-age=31536000, immutable";' in template
    assert '~^/assets/ $audrey_asset_cache_control;' in template
    assert re.search(r'map \$uri \$audrey_cache_control \{\s*default "no-store";', template)

    # A location-level add_header would suppress these inherited security
    # headers. Keep the entire policy at server scope rather than duplicating
    # it for static/API/error locations.
    server_header_block = template.split('location = /healthz', 1)[0]
    assert len(re.findall(r'^\s*add_header ', template, re.MULTILINE)) == 5
    for name in (
        'Content-Security-Policy', 'Permissions-Policy',
        'Referrer-Policy', 'X-Content-Type-Options',
    ):
        assert re.search(rf'add_header {name} [^\n]+ always;', server_header_block)


def test_native_ui_uses_a_small_transparent_branded_favicon():
    assert 'href="/src/assets/brand/builtryte-favicon.png"' in _text(UI_INDEX)
    assert UI_FAVICON.stat().st_size < 100_000
    with Image.open(UI_FAVICON) as favicon:
        assert favicon.size == (256, 256)
        assert favicon.mode == "RGBA"
        assert favicon.getpixel((0, 0))[3] == 0
        assert favicon.getchannel("A").getbbox() is not None


def test_every_shared_writer_uses_unraids_numeric_identity():
    texts = [
        _text(path)
        for path in (AUDREY_DOCKERFILE, TOOLS_DOCKERFILE, FETCHER_DOCKERFILE)
    ]
    assert {_arg_default(text, "APP_UID") for text in texts} == {"99"}
    assert {_arg_default(text, "APP_GID") for text in texts} == {"100"}
    assert "USER audrey" in texts[0]
    assert "USER tools" in texts[1]
    assert "USER fetcher" in texts[2]


def test_media_worker_bakes_the_scanned_pdf_ocr_runtime():
    worker = _text(WORKER_DOCKERFILE)

    assert "poppler-utils" in worker
    assert "tesseract-ocr" in worker
    assert "tesseract-ocr-eng" in worker
    assert "COPY src/audrey/media" in worker
    assert "USER worker" in worker


def test_media_worker_rejects_an_incompatible_whisper_decoder_during_build():
    worker = _text(WORKER_DOCKERFILE)
    bake = _text(WHISPER_BAKE_SCRIPT)

    assert '"av<19"' in worker
    assert "verify_audio_decoder()" in bake
    assert "decode_audio(str(wav))" in bake


def test_bind_mounts_match_the_non_root_cache_and_read_only_dataset_contract():
    compose = yaml.safe_load(COMPOSE.read_text())
    volumes = compose["services"]["audrey"]["volumes"]
    assert "/mnt/user/appdata/clip-cache:/home/audrey/.cache/clip" in volumes
    assert "/mnt/user/knowledge:/datasets:ro" in volumes
    assert "./skills:/app/skills:ro" in volumes
    assert (ROOT / "skills" / ".gitignore").read_text() == (
        "*\n"
        "!.gitignore\n"
        "!grounded-document-analysis/\n"
        "!grounded-document-analysis/SKILL.md\n"
        "!video-analysis/\n"
        "!video-analysis/SKILL.md\n"
    )

    config = yaml.safe_load(CONFIG.read_text())
    assert config["kb"]["image_cache_folder"] == "/home/audrey/.cache/clip"
    assert config["skills"]["roots"] == ["/app/skills"]


def test_root_only_clip_cache_path_is_gone_from_runtime_files():
    paths = (
        AUDREY_DOCKERFILE,
        COMPOSE,
        CONFIG,
        ROOT / "src/audrey/main.py",
        ROOT / "src/audrey/kb/cli.py",
    )
    offenders = [
        str(path.relative_to(ROOT))
        for path in paths
        if "/root/.cache/clip" in _text(path)
    ]
    assert not offenders, f"root-only CLIP cache path remains in: {offenders}"
