"""
Hosting under a path prefix behind a shared tunnel, and the built web app.

The tunnel forwards https://host/thirdwheel/... unchanged, so every route must
answer under the prefix (and still without it, for local health checks),
redirects must keep it, and WebSockets must connect through it.
"""

from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient

from app.main import BasePathMiddleware, WebApp


def _app(web_dir=None) -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.get("/api/things/")
    async def things():
        return {"things": []}

    @app.websocket("/ws/echo")
    async def echo(ws: WebSocket):
        await ws.accept()
        await ws.send_text("hello")
        await ws.close()

    app.add_middleware(BasePathMiddleware, base_path="/thirdwheel")
    if web_dir:
        app.mount("/", WebApp(directory=str(web_dir), html=True), name="web")
    return app


def test_routes_answer_under_the_prefix_and_without_it():
    client = TestClient(_app())
    assert client.get("/thirdwheel/health").json() == {"ok": True}
    assert client.get("/health").json() == {"ok": True}
    assert client.get("/thirdwheelx/health").status_code == 404
    # FastAPI's trailing-slash redirect keeps the prefix.
    moved = client.get("/thirdwheel/api/things", follow_redirects=False)
    assert moved.status_code == 307 and moved.headers["location"].endswith("/thirdwheel/api/things/")
    # The bare prefix goes to the app's front page.
    bare = client.get("/thirdwheel?x=1", follow_redirects=False)
    assert bare.status_code == 308 and bare.headers["location"] == "/thirdwheel/?x=1"
    with client.websocket_connect("/thirdwheel/ws/echo") as ws:
        assert ws.receive_text() == "hello"


def test_the_web_app_serves_its_files_and_screens_but_not_unknown_api_paths(tmp_path):
    (tmp_path / "index.html").write_text("<html>thirdwheel</html>")
    (tmp_path / "_expo").mkdir()
    (tmp_path / "_expo" / "app.js").write_text("console.log(1)")
    client = TestClient(_app(tmp_path))

    assert client.get("/thirdwheel/").text == "<html>thirdwheel</html>"
    assert client.get("/thirdwheel/_expo/app.js").text == "console.log(1)"
    # The app's own screens (client-side routes) get its page.
    assert client.get("/thirdwheel/sessions/123").text == "<html>thirdwheel</html>"
    # Missing files and API paths keep their 404.
    assert client.get("/thirdwheel/_expo/missing.js").status_code == 404
    assert client.get("/thirdwheel/api/nothing-here").status_code == 404
    # Routes still win over the web app.
    assert client.get("/thirdwheel/health").json() == {"ok": True}


def test_home_screen_manifest_keeps_its_json_keys(tmp_path):
    (tmp_path / "manifest.webmanifest").write_text('{"start_url":"/","short_name":"Thirdwheel"}')
    client = TestClient(_app(tmp_path))
    response = client.get("/manifest.webmanifest")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/manifest+json"
    assert response.json() == {"start_url": "/", "short_name": "Thirdwheel"}


def test_worker_and_every_app_entry_revalidate(tmp_path):
    (tmp_path / "index.html").write_text("<html>Thirdwheel</html>")
    (tmp_path / "sw.js").write_text("self.skipWaiting()")
    client = TestClient(_app(tmp_path))
    for path in ("/", "/index.html", "/thirdwheel/onboarding?mode=invite", "/sw.js"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.text.startswith("self" if path == "/sw.js" else "<html>")
        assert response.headers["cache-control"] == "no-cache"
        unchanged = client.get(path, headers={"If-None-Match": response.headers["etag"]})
        assert unchanged.status_code == 304
        assert unchanged.headers["cache-control"] == "no-cache"


def test_only_hashed_expo_files_are_immutable(tmp_path):
    client = TestClient(_app(tmp_path))
    for name in ("_expo/static/js/web/index-abcdef012345.js", "_expo/static/css/web-01234567.css",
                 "_expo/static/app.js", "icon-512.png", "other-abcdef012345.js"):
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("asset")
        response = client.get("/thirdwheel/" + name)
        assert response.status_code == 200
        if name.endswith((".js", ".css")) and name.startswith("_expo/") and "-" in name:
            assert response.headers["cache-control"] == "public, max-age=31536000, immutable"
        else:
            assert "immutable" not in response.headers.get("cache-control", "")


def test_missing_home_screen_files_never_return_the_app(tmp_path):
    (tmp_path / "index.html").write_text("<html>Thirdwheel</html>")
    client = TestClient(_app(tmp_path))
    for name in ("sw.js", "manifest.webmanifest", "apple-touch-icon.png", "icon-192.png", "icon-512.png",
                 "icon-maskable-512.png", "favicon.ico", "ws/missing", "api/missing"):
        response = client.get("/" + name)
        assert response.status_code == 404
        assert "<html>" not in response.text
    assert client.get("/apiary").text == "<html>Thirdwheel</html>"
