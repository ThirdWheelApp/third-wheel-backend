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
