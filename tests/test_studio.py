import json
import threading
import urllib.request

from halation.studio import create_server


def test_studio_serves_html_and_preview_png():
    server = create_server("127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    base = f"http://{host}:{port}"
    try:
        with urllib.request.urlopen(f"{base}/", timeout=10) as response:
            html = response.read()
            assert response.status == 200
            assert "text/html" in response.headers.get("Content-Type", "")
            assert b"halation studio" in html
            assert b"Copy CLI Command" in html

        payload = json.dumps(
            {
                "stock": "kodak-2383",
                "exposure": 0.1,
                "halation": 0.4,
                "grain": 0.2,
                "scopes": False,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{base}/api/preview",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=20) as response:
            png = response.read()
            assert response.status == 200
            assert response.headers.get("Content-Type") == "image/png"
            assert png.startswith(b"\x89PNG\r\n\x1a\n")
            assert len(png) > 1000

        scopes_payload = json.dumps({"stock": "kodak-2383", "scopes": True}).encode("utf-8")
        scopes_request = urllib.request.Request(
            f"{base}/api/preview",
            data=scopes_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(scopes_request, timeout=20) as response:
            scoped = response.read()
            assert response.status == 200
            assert scoped.startswith(b"\x89PNG\r\n\x1a\n")
            assert len(scoped) > 1000
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
        assert not thread.is_alive()
