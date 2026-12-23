"""./mapnav models (``mapnav_runner.models_cli``): the listing of a configuration's model files on this machine, and
the fetch of its file-store files, checked by sha256 before they take their place. No network: the downloads are
stand-ins, or a server on the loopback interface run by the test (plain http: the redirect check does not depend on
the scheme of the URL it leaves)."""
import hashlib
import http.server
import json
import os
from pathlib import Path
import stat
import threading
import urllib.request

import pytest

from mapnav_runner import inputs, machine, models_cli
from mapnav_runner.exits import EXIT_FAILED, EXIT_OK, EXIT_REFUSED

SEG = "org/seg-model"
REV = "a" * 40
CONTENT = {"weights.pt": b"the checkpoint bytes", "encoder.pt": b"the text encoder bytes"}
DIGEST = {name: hashlib.sha256(data).hexdigest() for name, data in CONTENT.items()}
URLS = {"weights.pt": "https://example.org/releases/v1.0/weights.pt",
        "encoder.pt": f"https://cdn.example.org/models/{DIGEST['encoder.pt']}/encoder.pt"}


class Response:
    """A stand-in for urlopen's response: its bytes in chunks."""

    def __init__(self, data: bytes):
        self.data, self.offset = data, 0

    def read(self, size):
        chunk = self.data[self.offset:self.offset + min(size, 4)]
        self.offset += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def opener(served, calls):
    def open_url(url, timeout):
        calls.append(url)
        return Response(served[url])
    return open_url


@pytest.fixture
def config(tmp_path, hub_model):
    """A configuration whose detection files have sources and whose segmentation files are in the model cache."""
    seg = hub_model(tmp_path / "hub", SEG, {"config.json": "{}"})
    path = tmp_path / "semantics.json"
    path.write_text(json.dumps({
        "device": "cpu",
        "segmentation": {"name": f"{SEG}@{REV}", "architecture": "segformer", "files_sha256": seg,
                         "label_map": {"road": "vehicle_roadway"}, "minimum_probability": 0.5},
        "detection": {"name": "publisher/model@v1.0", "architecture": "owlvit", "files_sha256": dict(DIGEST),
                      "sources": dict(URLS), "queries": [{"text": "a person", "category": "person"}],
                      "minimum_score": 0.2, "nms_iou": 0.5, "maximum_objects": 8}}))
    return path


def _args(config, fetch=False):
    return type("Args", (), {"semantics": str(config), "fetch": fetch, "machine": None})()


def _machine(tmp_path):
    return machine.Machine(model_cache=tmp_path / "hub", file_store=tmp_path / "files")


def test_the_listing_names_each_files_source_and_downloads_nothing(tmp_path, config):
    lines, calls = [], []
    assert models_cli.run(_args(config), _machine(tmp_path), open_url=opener({}, calls), log=lines.append) == EXIT_OK
    out = json.loads(lines[-1])
    assert calls == [] and out["semantics"] == str(config)
    rows = {row["file"]: row for row in out["files"]}
    assert rows["config.json"]["source"] == "hub_snapshot" and rows["config.json"]["present"] is True
    for name in CONTENT:
        assert rows[name] == {"role": "detection", "file": name, "source": "file_store", "sha256": DIGEST[name],
                              "path": str(inputs.store_path(tmp_path / "files", DIGEST[name], name)),
                              "present": False, "url": URLS[name]}
    assert [row["what"] for row in out["missing"]] == [
        "the perception model files {'detection': ['encoder.pt', 'weights.pt']} in the file store"]


def test_fetch_puts_each_checked_file_in_its_place(tmp_path, config):
    lines, calls = [], []
    served = {URLS[name]: data for name, data in CONTENT.items()}
    assert models_cli.run(_args(config, fetch=True), _machine(tmp_path), open_url=opener(served, calls),
                          log=lines.append) == EXIT_OK
    assert sorted(calls) == sorted(URLS.values())
    for name, data in CONTENT.items():
        place = tmp_path / "files" / "sha256" / DIGEST[name] / name          # the store's layout, as documented
        assert inputs.store_path(tmp_path / "files", DIGEST[name], name) == place
        assert place.read_bytes() == data and sorted(p.name for p in place.parent.iterdir()) == [name]
    assert json.loads(lines[-1])["missing"] == []
    calls.clear()                                                      # all there: nothing is downloaded again
    assert models_cli.run(_args(config, fetch=True), _machine(tmp_path), open_url=opener(served, calls),
                          log=lines.append) == EXIT_OK
    assert calls == []
    record = inputs.build("C", _machine(tmp_path), root=tmp_path / "C", semantics=config)
    assert record["missing_method_inputs"] == [] and record["models"]["detection"]["encoder.pt"]["url"] == \
        URLS["encoder.pt"]


def test_a_download_that_is_not_the_manifests_file_is_left_nowhere(tmp_path, config):
    lines, calls = [], []
    served = {URLS["weights.pt"]: b"other bytes", URLS["encoder.pt"]: CONTENT["encoder.pt"]}
    status = models_cli.run(_args(config, fetch=True), _machine(tmp_path), open_url=opener(served, calls),
                            log=lines.append)
    assert status == EXIT_FAILED
    assert any(line.startswith("failed: detection weights.pt: ") and "gave sha256" in line for line in lines), lines
    folder = inputs.store_path(tmp_path / "files", DIGEST["weights.pt"], "weights.pt").parent
    assert list(folder.iterdir()) == []                               # neither the file nor its temporary copy
    assert URLS["weights.pt"] in calls


@pytest.fixture
def loopback(monkeypatch):
    """An http server on 127.0.0.1 for the test, and the paths it was asked for: /start redirects to /hop on plain
    http, /hop to /file/weights.pt, /file/<name> serves the file's bytes, /cut/<name> starts a chunked body of them
    and closes the connection after 8 bytes. No proxy is used for it."""
    for name in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    asked = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            asked.append(self.path)
            base = f"http://127.0.0.1:{self.server.server_address[1]}"
            kind, _, name = self.path[1:].partition("/")
            if self.path in ("/start", "/hop"):
                self.send_response(302)
                self.send_header("Location", base + {"/start": "/hop", "/hop": "/file/weights.pt"}[self.path])
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif kind == "file":
                self.send_response(200)
                self.send_header("Content-Length", str(len(CONTENT[name])))
                self.end_headers()
                self.wfile.write(CONTENT[name])
            elif kind == "cut":
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"%x\r\n" % len(CONTENT[name]) + CONTENT[name][:8])
                self.wfile.flush()
                self.close_connection = True

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.socket.settimeout(1.0)       # an accept that finds its connection gone returns, so serve_forever always sees a shutdown
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", asked
    server.shutdown()
    server.server_close()


def test_a_redirect_to_anything_but_https_is_refused_at_its_hop(loopback):
    base, asked = loopback
    with pytest.raises(ValueError, match=f"{base}/start redirects to {base}/hop, which is not https"):
        models_cli.open_https(f"{base}/start", timeout=10)
    assert asked == ["/start"]                                        # /hop was never requested
    request = urllib.request.Request("https://example.org/weights.pt")      # an https hop is followed
    followed = models_cli.HttpsRedirects().redirect_request(request, None, 302, "Found", {},
                                                            "https://mirror.example.org/weights.pt")
    assert followed.full_url == "https://mirror.example.org/weights.pt"


def test_a_cut_download_fails_that_file_and_the_other_files_are_still_fetched(tmp_path, config, loopback):
    """A chunked body cut short raises http.client.IncompleteRead while it is read: that file fails, without a
    trace, the next one is fetched, and the command exits EXIT_FAILED."""
    base, asked = loopback
    path = {URLS["weights.pt"]: "/cut/weights.pt", URLS["encoder.pt"]: "/file/encoder.pt"}
    lines = []
    status = models_cli.run(_args(config, fetch=True), _machine(tmp_path), log=lines.append,
                            open_url=lambda url, timeout: models_cli.open_https(base + path[url], timeout))
    assert status == EXIT_FAILED and asked == ["/cut/weights.pt", "/file/encoder.pt"]
    assert any(line.startswith("failed: detection weights.pt: IncompleteRead(") for line in lines), lines
    files = sorted(p.relative_to(tmp_path / "files").as_posix() for p in (tmp_path / "files").rglob("*") if p.is_file())
    assert files == [f"sha256/{DIGEST['encoder.pt']}/encoder.pt"]


@pytest.mark.parametrize("umask, mode", [(0o022, 0o644), (0o002, 0o664), (0o077, 0o600)])
def test_a_fetched_file_has_the_mode_of_any_new_file_under_the_umask(tmp_path, umask, mode):
    target = inputs.store_path(tmp_path / "files", DIGEST["weights.pt"], "weights.pt")
    before = os.umask(umask)
    try:
        models_cli.fetch(URLS["weights.pt"], target, DIGEST["weights.pt"],
                         open_url=opener({URLS["weights.pt"]: CONTENT["weights.pt"]}, []))
    finally:
        os.umask(before)
    assert stat.S_IMODE(target.stat().st_mode) == mode


def test_fetch_opens_its_url_with_the_https_only_opener(tmp_path, monkeypatch):
    opened = []

    def recording(url, timeout):
        opened.append(url)
        return Response(CONTENT["weights.pt"])
    monkeypatch.setattr(models_cli, "open_https", recording)
    target = inputs.store_path(tmp_path / "files", DIGEST["weights.pt"], "weights.pt")
    models_cli.fetch(URLS["weights.pt"], target, DIGEST["weights.pt"])
    assert opened == [URLS["weights.pt"]] and target.read_bytes() == CONTENT["weights.pt"]


def test_fetch_refuses_a_url_that_is_not_https(tmp_path):
    target = inputs.store_path(tmp_path / "files", DIGEST["weights.pt"], "weights.pt")
    with pytest.raises(ValueError, match="is not https"):
        models_cli.fetch("http://example.org/weights.pt", target, DIGEST["weights.pt"],
                         open_url=lambda *a, **k: pytest.fail("requested"))
    assert not (tmp_path / "files").exists()


def test_a_url_that_names_another_sha256_is_refused_before_downloading(tmp_path, config):
    doc = json.loads(config.read_text())
    doc["detection"]["sources"]["encoder.pt"] = f"https://cdn.example.org/models/{'b' * 64}/encoder.pt"
    config.write_text(json.dumps(doc))
    lines, calls = [], []
    served = {URLS["weights.pt"]: CONTENT["weights.pt"]}
    assert models_cli.run(_args(config, fetch=True), _machine(tmp_path), open_url=opener(served, calls),
                          log=lines.append) == EXIT_FAILED
    assert any(f"names sha256 {'b' * 64}, not the manifest's {DIGEST['encoder.pt']}" in line for line in lines)
    assert calls == [URLS["weights.pt"]]                              # the other file is fetched; this one never
    assert models_cli.url_digest(URLS["encoder.pt"]) == DIGEST["encoder.pt"]
    assert models_cli.url_digest(URLS["weights.pt"]) is None


def test_a_configuration_the_inputs_refuse_is_refused(tmp_path, config, capsys):
    assert models_cli.run(_args(tmp_path / "absent.json"), _machine(tmp_path)) == EXIT_REFUSED
    assert "--semantics" in capsys.readouterr().err
    doc = json.loads(config.read_text())
    doc["detection"]["sources"]["weights.pt"] = "http://example.org/weights.pt"
    config.write_text(json.dumps(doc))
    assert models_cli.run(_args(config, fetch=True), _machine(tmp_path),
                          open_url=lambda *a, **k: pytest.fail("downloaded")) == EXIT_REFUSED
    assert "must be https URLs: ['weights.pt']" in capsys.readouterr().err


def test_the_command_is_wired(tmp_path, config, capsys):
    from mapnav_runner.__main__ import main
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"model_cache": str(tmp_path / "hub"), "file_store": str(tmp_path / "files")}))
    assert main(["models", "--semantics", str(config), "--machine", str(profile)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["file_store"] == str(tmp_path / "files") and len(out["files"]) == 3
    assert machine.load(profile).file_store_dir() == tmp_path / "files"
    assert machine.Machine().file_store_dir() == Path("~/.cache/mapnav/files").expanduser()
    assert main(["machine", "--machine", str(profile)]) == 0
    assert json.loads(capsys.readouterr().out)["file_store"] == {"path": str(tmp_path / "files"), "exists": False}
