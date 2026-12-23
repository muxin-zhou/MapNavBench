"""Local stub HTTP only: wire bytes, cache, ranking, priors, errors and total deadline."""
import base64
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import struct
import threading
import time
import zlib

import pytest
from PIL import Image

from mip_nav.mip_code.mip.tools.map2world.localizers import map_visual_localizer as M

FALLBACK = {"places": [], "reason": "localizer unavailable"}


@pytest.fixture
def server():
    state = {"requests": [], "delay": 0, "status": 200, "reply": {"places": [
        {"xy":[2,3], "heading_deg": None, "sd_px":2, "score":.1, "cue":"layout"},
        {"xy":[5,6], "heading_deg":90, "sd_px":3, "score":.9, "cue":"labels: cafe"},
        {"xy":[4,5], "heading_deg":0, "sd_px":1, "score":.5, "cue":"layout"}], "map_size":[20,10]}}
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/locate"
            state["requests"].append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            if state.get("hold") is not None:       # held until the test lets it go (a test of calls in flight)
                state["hold"].wait(60)
            time.sleep(state["delay"])
            self.send_response(state["status"])
            self.end_headers()
            try:
                self.wfile.write(json.dumps(state["reply"]).encode())
            except BrokenPipeError:
                pass
        def log_message(self, *_):
            pass
    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=http.serve_forever, kwargs={"poll_interval":.01}, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{http.server_port}", state
    http.shutdown()
    http.server_close()
    thread.join()


@pytest.fixture
def images(tmp_path):
    map_path, rgb, depth = tmp_path / "map.jpg", tmp_path / "view.png", tmp_path / "depth.f32"
    Image.new("RGB", (20,10), "white").save(map_path)
    Image.new("RGB", (4,2), "green").save(rgb)
    depth.write_bytes(struct.pack("<8f", *([2.0]*8)))
    calibration = {"width":4, "height":2, "fx":2., "fy":2., "cx":2., "cy":1., "T_base_cam":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
                   "private_metadata":"must not travel"}
    return str(map_path), [{"rgb_path":str(rgb), "depth_path":str(depth), "bearing_deg":0., "calibration":calibration,
                            "truth":"must not travel"}]


def test_ranked_hypotheses_prior_passthrough_and_wire_data(server, images):
    url, state = server
    localizer = M.VisualLocalizer(url)
    value = {"k":2, "prior":{"xy":[7,8], "sd_px":5}, "m_per_px":.2}
    answer = localizer.map_match(value, *images)
    assert [p["score"] for p in answer["places"]] == [.9,.5] and answer["map_size"] == [20,10]
    sent = state["requests"][-1]
    assert sent["prior"] == value["prior"] and sent["m_per_px"] == .2 and sent["k"] == 2
    assert base64.b64decode(sent["map_png_b64"]).startswith(b"\x89PNG")
    assert zlib.decompress(base64.b64decode(sent["views"][0]["depth_b64"])) == struct.pack("<8f", *([2.0]*8))
    assert "must not travel" not in json.dumps(sent) and "_path" not in json.dumps(sent)
    assert set(sent["views"][0]) == {"rgb_b64", "depth_b64", "bearing_deg", "calibration"}
    second = localizer.map_match({}, *images)
    assert len(second["places"]) == 3
    assert "map_png_b64" not in state["requests"][-1]
    assert state["requests"][-1]["map_sha256"] == sent["map_sha256"]


def test_empty_answer_and_backend_failure_clear_cache(server, images):
    url, state = server
    localizer = M.VisualLocalizer(url)
    state["reply"] = {"places":[], "map_size":[20,10], "why":"no label seen"}
    assert localizer.map_match({}, *images) == state["reply"]
    state["status"] = 503
    assert localizer.map_match({}, *images) == FALLBACK
    state["status"] = 200
    localizer.map_match({}, *images)
    assert "map_png_b64" in state["requests"][-1]


@pytest.mark.parametrize("value", [{"k":0},{"k":6},{"k":True},{"k":2.0},{"k":"3"},{"prior":{"xy":[0,1]}},
    {"prior":{"xy":[1,2],"sd_px":0}}, {"prior":{"xy":[True,2],"sd_px":1}},
    {"prior":{"xy":[1,2],"sd_px":1,"truth":0}}, {"truth":1}, {"m_per_px":0}, {"m_per_px":float("nan")}, []])
def test_strict_value_schema_even_when_offline(value):
    with pytest.raises(ValueError):
        M.VisualLocalizer("").map_match(value, "unused", [])


@pytest.mark.parametrize("bad", [{"places":[]}, {"places":[],"map_size":[2,2],"why":"no label seen"},
    {"places":[{"xy":[1,2]}],"map_size":[20,10]}, {"places":[],"map_size":[20,10],"why":"secret backend error"}])
def test_invalid_backend_responses_fail_gracefully(server, images, bad):
    url, state = server
    state["reply"] = bad
    assert M.VisualLocalizer(url).map_match({}, *images) == FALLBACK


@pytest.mark.parametrize("field,value", [("score",1.1),("score",True),("sd_px",-1),("heading_deg",float("nan")),
                                         ("xy",[99,2]),("cue","unknown")])
def test_hypothesis_schema_enforced(server, images, field, value):
    url, state = server
    state["reply"]["places"][0][field] = value
    assert M.VisualLocalizer(url).map_match({}, *images) == FALLBACK


def test_timeout_is_a_total_deadline_and_late_reply_cannot_seed_cache(server, images, monkeypatch):
    url, state = server
    assert M.TIMEOUT_S == 60
    monkeypatch.setattr(M, "TIMEOUT_S", .05)
    state["delay"] = .3
    localizer = M.VisualLocalizer(url)
    began = time.monotonic()
    assert localizer.map_match({}, *images) == FALLBACK
    assert time.monotonic() - began < .25
    localizer._active.join(timeout=1)
    assert localizer._sent == set()


def test_unconfigured_offline_and_missing_files_are_unavailable(images, monkeypatch):
    monkeypatch.delenv("MVL_BACKEND_URL", raising=False)
    assert M.VisualLocalizer().map_match({}, *images) == FALLBACK
    assert M.VisualLocalizer("http://127.0.0.1:1").map_match({}, *images) == FALLBACK
    assert M.VisualLocalizer("file:///tmp/x").map_match({}, *images) == FALLBACK
    monkeypatch.setenv("MVL_BACKEND_URL", "http://127.0.0.1:1/")
    assert M.VisualLocalizer().url == "http://127.0.0.1:1"
    assert M.VisualLocalizer().map_match({}, "absent.png", []) == FALLBACK


def test_concurrent_call_does_not_wait_for_first_deadline(server, images, monkeypatch):
    """A second call while the first is in flight answers the fallback at once, without waiting for the first's
    deadline. The server holds the first request until the second call has answered, so the first is still in flight
    when it does: no clock decides it (it read "within 80 ms" before, which a loaded machine missed). A call that waited
    would answer only after the first's deadline, with the first gone."""
    url, state = server
    state["hold"] = threading.Event()
    monkeypatch.setattr(M, "TIMEOUT_S", 30)
    localizer = M.VisualLocalizer(url)
    first = threading.Thread(target=localizer.map_match, args=({}, *images))
    first.start()
    try:
        deadline = time.monotonic() + 30
        while not state["requests"] and time.monotonic() < deadline:     # the first request has reached the server
            time.sleep(.001)
        assert state["requests"]
        assert localizer.map_match({}, *images) == FALLBACK
        assert first.is_alive() and not state["hold"].is_set()          # answered while the first was held
    finally:
        state["hold"].set()
        first.join(timeout=30)
    assert not first.is_alive() and len(state["requests"]) == 1
