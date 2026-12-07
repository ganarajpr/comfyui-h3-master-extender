from unittest import mock
import contextlib
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import prompt_rewriter as pr  # noqa: E402
import strata_backend as sb  # noqa: E402


class FakeStrata:
    """A loopback server with the four routes of Strata that the extender uses."""

    def __init__(self, busy_first=0, vision=True):
        self.requests = []
        self.modalities = ["text", "image"] if vision else ["text"]
        self.busy = busy_first
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _reply(self, code, payload, kind="application/json"):
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                owner.requests.append(("GET", self.path, None))
                if self.path == "/health":
                    self._reply(200, {"status": "ok"})
                elif self.path == "/v1/models":
                    self._reply(200, {"object": "list", "data": [{"id": "qwen3.8-flash-next-iq3_s", "architecture": {
                        "input_modalities": owner.modalities, "output_modalities": ["text"]}}]})
                else:
                    self._reply(404, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                owner.requests.append(("POST", self.path, body))
                if self.path == "/v1/unload":
                    return self._reply(200, {"status": "unloaded"})
                if owner.busy > 0:
                    owner.busy -= 1
                    return self._reply(503, {"error": {"message": "the engine is starting (a minute or two); try again shortly"}})
                frames = [{"choices": [{"delta": {"reasoning_content": "hmm "}}]},
                          {"choices": [{"delta": {"reasoning_content": "ok"}}]},
                          {"choices": [{"delta": {"content": "shot_1: "}}]},
                          {"choices": [{"delta": {"content": "a door."}}]},
                          {"choices": [{"delta": {}, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 2400, "completion_tokens": 9, "total_tokens": 2409,
                                     "prompt_tokens_details": {"cached_tokens": 2000}}}]
                text = "".join(f"data: {json.dumps(f)}\n\n" for f in frames) + "data: [DONE]\n\n"
                self._reply(200, text.encode(), "text/event-stream")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def posts(self, path):
        return [body for method, p, body in self.requests if method == "POST" and p == path]


MSGS = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "go"}]


class BodyTests(unittest.TestCase):
    def test_body_carries_budget_model_and_thinking_flag(self):
        body = sb.request_body(MSGS, seed=7, greedy=True, max_new_tokens=8192, thinking=True, budget=4096)
        self.assertEqual(body, {
            "model": "qwen3.8-flash-next-iq3_s", "messages": MSGS, "max_tokens": 8192, "seed": 7, "stream": True,
            "reasoning_budget_tokens": 4096, "chat_template_kwargs": {"enable_thinking": True}, "temperature": 0.0})

    def test_budget_is_never_zero_or_unlimited(self):
        for bad in (0, -1):
            body = sb.request_body(MSGS, seed=1, greedy=True, max_new_tokens=10, thinking=False, budget=bad)
            self.assertEqual(body["reasoning_budget_tokens"], sb.DEFAULT_BUDGET)
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})

    def test_sampling_and_no_repeat_penalty(self):
        body = sb.request_body(MSGS, seed=1, greedy=False, max_new_tokens=10, temperature=0.6, top_p=0.8, top_k=20,
                               thinking=False, budget=4096)
        self.assertEqual((body["temperature"], body["top_p"], body["top_k"]), (0.6, 0.8, 20))
        self.assertNotIn("repeat_penalty", body)


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeStrata()
        self.addCleanup(self.fake.close)

    def test_chat_posts_to_the_endpoint_and_streams_both_channels(self):
        server = sb.StrataServer(self.fake.url, budget=4096)
        thoughts, answers = [], []
        text = server.chat(MSGS, seed=42, greedy=True, max_new_tokens=100 + 4096, repeat_penalty=1.05,
                           enable_thinking=True, on_text=lambda t: answers.append(t) and False,
                           on_reasoning=thoughts.append)
        self.assertEqual(text, "shot_1: a door.")
        self.assertEqual(thoughts[-1], "hmm ok")
        sent = self.fake.posts("/v1/chat/completions")[0]
        self.assertEqual(sent["model"], "qwen3.8-flash-next-iq3_s")
        self.assertEqual(sent["max_tokens"], 4196)
        self.assertEqual(sent["reasoning_budget_tokens"], 4096)
        self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": True})
        self.assertNotIn("repeat_penalty", sent)
        self.assertTrue(sent["stream"])

    def test_image_parts_reach_strata_with_the_budget_and_its_usage_is_kept(self):
        uri = "data:image/png;base64,AAAA"
        messages = [{"role": "system", "content": "SYS"},
                    {"role": "user", "content": [{"type": "text", "text": "Picture 1:"},
                                                 {"type": "image_url", "image_url": {"url": uri}},
                                                 {"type": "text", "text": "go"}]}]
        server = sb.StrataServer(self.fake.url, budget=2048)
        self.assertIsNone(server.last_usage)
        server.chat(messages, max_new_tokens=100 + 2048, enable_thinking=True)
        sent = self.fake.posts("/v1/chat/completions")[0]
        self.assertEqual(sent["messages"][1]["content"][1], {"type": "image_url", "image_url": {"url": uri}})
        self.assertEqual(sent["reasoning_budget_tokens"], 2048)
        self.assertEqual(sent["max_tokens"], 2148)
        self.assertEqual(server.last_usage["prompt_tokens"], 2400)
        self.assertEqual(server.last_usage["prompt_tokens_details"]["cached_tokens"], 2000)

    def test_a_503_starting_is_retried(self):
        fake = FakeStrata(busy_first=2)
        self.addCleanup(fake.close)
        saved = sb.RETRY_SECONDS
        sb.RETRY_SECONDS = 0.01
        self.addCleanup(setattr, sb, "RETRY_SECONDS", saved)
        text = sb.StrataServer(fake.url).chat(MSGS, enable_thinking=False)
        self.assertEqual(text, "shot_1: a door.")
        self.assertEqual(len(fake.posts("/v1/chat/completions")), 3)


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.env = {k: os.environ.pop(k, None) for k in (sb.URL_ENV, sb.GATEWAY_CONFIG_ENV)}
        self.default_url = sb.DEFAULT_URL
        self.dir = tempfile.mkdtemp()
        self.addCleanup(self.restore)

    def restore(self):
        sb.DEFAULT_URL = self.default_url
        for key, value in self.env.items():
            os.environ.pop(key, None)
            if value is not None:
                os.environ[key] = value

    def touch(self, name):
        path = os.path.join(self.dir, name)
        Path(path).write_bytes(b"x")
        return path

    def gateway(self, *, flag=True, mmproj=True, section=True):
        config = {"args": ["--native", "m.gguf"] + (["--vision", "--vram-reserve-mib", "700"] if flag else [])}
        if section:
            config["vision"] = {"exe": self.touch("strata-vision.exe"),
                                "mmproj": self.touch("mmproj.gguf") if mmproj else os.path.join(self.dir, "missing.gguf"),
                                "gpu": True, "max_tokens": 1024}
        cfg = os.path.join(self.dir, "lane.json")
        Path(cfg).write_text(json.dumps(config), encoding="utf-8")
        backends = os.path.join(self.dir, "backends.json")
        Path(backends).write_text(json.dumps({"backends": {"strata": {"cmd": ["python", "server.py", "--engine", "strata",
                                                                               "--config", cfg, "--port", "8095"]}}}))
        os.environ[sb.GATEWAY_CONFIG_ENV] = backends
        sb.DEFAULT_URL = "http://127.0.0.1:9"

    def test_a_running_strata_is_asked_what_it_can_read(self):
        for vision in (True, False):
            fake = FakeStrata(vision=vision)
            self.addCleanup(fake.close)
            sb.DEFAULT_URL = fake.url
            self.assertEqual(sb.vision_available(), vision)

    def test_a_strata_that_would_be_started_has_vision_when_its_config_says_so(self):
        self.gateway()
        self.assertTrue(sb.vision_available())

    def test_no_vision_when_the_flag_the_section_or_the_mmproj_file_is_missing(self):
        for kw in ({"flag": False}, {"section": False}, {"mmproj": False}):
            self.gateway(**kw)
            self.assertFalse(sb.vision_available(), kw)

    def test_no_vision_without_a_gateway_config_or_with_an_explicit_url_that_is_down(self):
        sb.DEFAULT_URL = "http://127.0.0.1:9"
        os.environ[sb.GATEWAY_CONFIG_ENV] = os.path.join(self.dir, "none.json")
        self.assertFalse(sb.vision_available())
        self.gateway()
        os.environ[sb.URL_ENV] = "http://127.0.0.1:9"
        self.assertFalse(sb.vision_available())


class OpenTests(unittest.TestCase):
    def setUp(self):
        self.spawned = []
        self.env = {k: os.environ.pop(k, None) for k in (sb.URL_ENV, sb.GATEWAY_CONFIG_ENV)}
        self.addCleanup(self.restore)

        def no_spawn(spec, adopt=None):
            self.spawned.append(spec)
            raise AssertionError("attach mode must not start a process")

        self.patched = {name: getattr(sb, name) for name in ("_spawn", "DEFAULT_URL", "_stop", "free_comfy_vram", "_free_port")}
        sb._spawn = no_spawn
        sb.free_comfy_vram = lambda: None
        self.addCleanup(self.unpatch)

    def restore(self):
        for key, value in self.env.items():
            os.environ.pop(key, None)
            if value is not None:
                os.environ[key] = value

    def unpatch(self):
        for name, value in self.patched.items():
            setattr(sb, name, value)

    def test_attach_does_not_spawn_unloads_and_never_kills(self):
        fake = FakeStrata()
        self.addCleanup(fake.close)
        sb.DEFAULT_URL = fake.url
        killed = []
        sb._stop = killed.append
        with sb.open_strata(4096) as server:
            self.assertEqual(server.base, fake.url)
            self.assertIsNone(server.process)
            self.assertEqual(server.chat(MSGS, enable_thinking=False), "shot_1: a door.")
        self.assertEqual(self.spawned, [])
        self.assertEqual(killed, [])
        self.assertEqual(len(fake.posts("/v1/unload")), 1)
        self.assertTrue(sb._healthy(fake.url))

    def test_explicit_url_that_is_down_raises_and_never_spawns(self):
        os.environ[sb.URL_ENV] = "http://127.0.0.1:9"
        with self.assertRaises(sb.StrataUnavailable):
            with sb.open_strata(4096):
                pass
        self.assertEqual(self.spawned, [])

    def test_down_without_gateway_config_raises_clearly(self):
        sb.DEFAULT_URL = "http://127.0.0.1:9"
        os.environ[sb.GATEWAY_CONFIG_ENV] = os.path.join(tempfile.gettempdir(), "no-such-backends.json")
        with self.assertRaises(sb.StrataUnavailable) as caught:
            with sb.open_strata(4096):
                pass
        self.assertIn("no GPU gateway config", str(caught.exception))

    def test_down_starts_gateway_command_on_private_port_and_kills_it(self):
        sb.DEFAULT_URL = "http://127.0.0.1:9"
        lane = {"cmd": ["python", "server.py", "--engine", "strata", "--port", "8095", "--host", "127.0.0.1"],
                "cwd": "C:\\Strata", "env": {"A": "1"}}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump({"backends": {"strata": lane}}, handle)
        self.addCleanup(os.unlink, handle.name)
        os.environ[sb.GATEWAY_CONFIG_ENV] = handle.name

        fake = FakeStrata()
        self.addCleanup(fake.close)
        fake_port = fake.url.rsplit(":", 1)[1]
        sb._free_port = lambda: int(fake_port)
        proc = types.SimpleNamespace(poll=lambda: None, returncode=None, pid=1)
        started, killed = [], []
        sb._spawn = lambda spec, adopt=None: started.append(spec) or proc
        sb._stop = killed.append

        with sb.open_strata(4096) as server:
            self.assertEqual(server.base, fake.url)
            self.assertIs(server.process, proc)
        cmd = started[0]["cmd"]
        self.assertEqual(cmd[cmd.index("--port") + 1], fake_port)
        self.assertEqual(started[0]["cwd"], "C:\\Strata")
        self.assertEqual(killed, [proc])
        self.assertEqual(fake.posts("/v1/unload"), [])


class Qwen4Tests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.folder, True)
        self.files = {}
        for name in ("python.exe", "fastserve.py"):
            path = os.path.join(self.folder, name)
            open(path, "w").close()
            self.files[name] = path
        self.config = os.path.join(self.folder, "S1.json")
        self.original = {"exe": "strata.exe", "args": ["--kv", "int8"], "model_name": "qwen4-35b-a3b-uncensored",
                         "log": "C:\\logs\\S1.log", "port": 8099, "reasoning_budget_tokens": 4096}
        with open(self.config, "w") as handle:
            json.dump(self.original, handle)
        self.env = {k: os.environ.get(k) for k in (sb.QWEN4_CONFIG_ENV, sb.QWEN4_PYTHON_ENV, sb.QWEN4_FASTSERVE_ENV, sb.URL_ENV)}
        os.environ[sb.QWEN4_CONFIG_ENV] = self.config
        os.environ[sb.QWEN4_PYTHON_ENV] = self.files["python.exe"]
        os.environ[sb.QWEN4_FASTSERVE_ENV] = self.files["fastserve.py"]
        os.environ.pop(sb.URL_ENV, None)
        self.addCleanup(self.restore)

    def restore(self):
        for key, value in self.env.items():
            os.environ.pop(key, None)
            if value is not None:
                os.environ[key] = value

    def test_detection(self):
        self.assertTrue(sb.is_strata(sb.QWEN4_LABEL) and sb.is_strata(sb.LABEL))
        self.assertFalse(sb.is_strata("Swift-1.5-Qwen3.8-27B Uncensored (NInfer)"))
        self.assertTrue(sb.is_qwen4(sb.QWEN4_LABEL))
        self.assertFalse(sb.is_qwen4(sb.LABEL))
        self.assertEqual(sb.model_id_of(sb.QWEN4_LABEL), "qwen4-35b-a3b-uncensored")
        self.assertEqual(sb.model_id_of(sb.LABEL), sb.MODEL_ID)

    def test_command_and_per_launch_config_copy(self):
        spec = sb.qwen4_spec(51234, 1023, folder=os.path.join(self.folder, "run"))
        self.assertEqual(spec["cmd"], [self.files["python.exe"], self.files["fastserve.py"], "--engine", "strata", "--config",
                                       spec["copy"], "--port", "51234", "--no-api-key", "--offline"])
        self.assertEqual(spec["cwd"], self.folder)
        with open(spec["copy"]) as handle:
            copy = json.load(handle)
        self.assertEqual((copy["port"], copy["reasoning_budget_tokens"]), (51234, 1023))
        self.assertEqual(os.path.dirname(copy["log"]), os.path.dirname(spec["copy"]))
        self.assertEqual(copy["args"], self.original["args"])
        with open(self.config) as handle:
            self.assertEqual(json.load(handle), self.original)

    def spec_args(self, slots, **kw):
        spec = sb.qwen4_spec(1, 0, folder=os.path.join(self.folder, "run"), slots=slots, **kw)
        with open(spec["copy"]) as handle:
            return json.load(handle), spec

    def test_one_slot_keeps_the_run_configs_args(self):
        for slots in (1, 0, None):
            copy, spec = self.spec_args(slots)
            self.assertEqual(copy["args"], self.original["args"])
            self.assertEqual(spec["slots"], 1)
        self.assertNotIn("parallel", copy)

    def test_slots_add_batch_batch_mtp_and_a_per_slot_context(self):
        copy, spec = self.spec_args(8)
        self.assertEqual(copy["args"], ["--kv", "int8", "--batch", "8", "--batch-mtp", "--max-context", "32768"])
        self.assertEqual(spec["slots"], 8)
        self.assertNotIn("parallel", copy)
        with open(self.config) as handle:
            self.assertEqual(json.load(handle), self.original)

    def test_slots_are_clamped_to_1_12(self):
        self.assertEqual(sb.QWEN4_MAX_SLOTS, 12)
        self.assertEqual(self.spec_args(12)[1]["slots"], 12)
        self.assertEqual(self.spec_args(16)[1]["slots"], 12)
        self.assertEqual(self.spec_args(3)[0]["args"][self.spec_args(3)[0]["args"].index("--batch") + 1], "3")
        self.assertEqual(self.spec_args(-4)[1]["slots"], 1)

    def test_existing_batch_and_context_are_replaced_not_repeated(self):
        self.original["args"] = ["--max-context", "262144", "--batch", "2", "--kv", "int8", "--batch-mtp"]
        with open(self.config, "w") as handle:
            json.dump(self.original, handle)
        args = self.spec_args(5)[0]["args"]
        self.assertEqual(args, ["--max-context", "32768", "--batch", "5", "--kv", "int8", "--batch-mtp"])
        self.assertEqual((args.count("--batch"), args.count("--batch-mtp"), args.count("--max-context")), (1, 1, 1))

    def test_a_run_that_needs_more_context_raises_it_rounded_to_4096(self):
        args = self.spec_args(4, slot_ctx=40000)[0]["args"]
        self.assertEqual(args[args.index("--max-context") + 1], "40960")
        args = self.spec_args(4, slot_ctx=10)[0]["args"]
        self.assertEqual(args[args.index("--max-context") + 1], "32768")

    def test_the_opened_server_reports_the_slots_it_was_launched_with(self):
        fake = FakeStrata()
        self.addCleanup(fake.close)
        saved = {n: getattr(sb, n) for n in ("_spawn", "_stop", "free_comfy_vram", "_free_port")}
        self.addCleanup(lambda: [setattr(sb, n, v) for n, v in saved.items()])
        sb._free_port = lambda: int(fake.url.rsplit(":", 1)[1])
        sb.free_comfy_vram = lambda: None
        sb._spawn = lambda spec, adopt=None: types.SimpleNamespace(poll=lambda: None, returncode=None, pid=1)
        sb._stop = lambda p: None
        with sb.open_strata(1023, label=sb.QWEN4_LABEL, slots=6) as server:
            self.assertEqual(server.slots, 6)
        with sb.open_strata(1023, label=sb.QWEN4_LABEL) as server:
            self.assertEqual(server.slots, 1)

    def test_a_budget_of_zero_keeps_the_configs_own(self):
        spec = sb.qwen4_spec(1, 0, folder=os.path.join(self.folder, "run"))
        with open(spec["copy"]) as handle:
            self.assertEqual(json.load(handle)["reasoning_budget_tokens"], 4096)

    def test_missing_pieces_are_named(self):
        os.environ[sb.QWEN4_CONFIG_ENV] = os.path.join(self.folder, "nope.json")
        with self.assertRaises(sb.StrataUnavailable) as caught:
            sb.qwen4_spec(1, 1, folder=self.folder)
        self.assertIn("run config", str(caught.exception))

    def test_request_names_the_qwen4_model_budget_and_no_repeat_penalty(self):
        fake = FakeStrata()
        self.addCleanup(fake.close)
        server = sb.StrataServer(fake.url, sb.QWEN4_MODEL_ID, 1023)
        server.chat(MSGS, seed=42, greedy=True, max_new_tokens=100 + 1023, repeat_penalty=1.05, enable_thinking=True)
        sent = fake.posts("/v1/chat/completions")[0]
        self.assertEqual(sent["model"], "qwen4-35b-a3b-uncensored")
        self.assertEqual(sent["reasoning_budget_tokens"], 1023)
        self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual((sent["temperature"], sent["seed"], sent["stream"]), (0.0, 42, True))
        self.assertNotIn("repeat_penalty", sent)

    def test_qwen4_vision_from_config_without_looking(self):
        import json as _json, tempfile as _tempfile
        saved = sb._healthy
        sb._healthy = lambda base: (_ for _ in ()).throw(AssertionError("must not probe"))
        self.addCleanup(setattr, sb, "_healthy", saved)
        folder = _tempfile.mkdtemp()
        for section, expected in (({"exe": "strata-vision.exe", "mmproj": "m.gguf", "model": "t.gguf"}, True), (None, False)):
            path = os.path.join(folder, "cfg.json")
            with open(path, "w", encoding="utf-8") as f:
                _json.dump({"exe": "strata.exe", "args": [], **({"vision": section} if section else {})}, f)
            with mock.patch.dict(os.environ, {sb.QWEN4_CONFIG_ENV: path}):
                self.assertEqual(sb.vision_available(sb.QWEN4_LABEL), expected)
        with mock.patch.dict(os.environ, {sb.QWEN4_CONFIG_ENV: os.path.join(folder, "missing.json")}):
            self.assertFalse(sb.vision_available(sb.QWEN4_LABEL))

    def test_open_never_attaches_spawns_after_vram_checks_and_kills_the_tree(self):
        fake = FakeStrata()
        self.addCleanup(fake.close)
        saved = {n: getattr(sb, n) for n in ("_spawn", "_stop", "free_comfy_vram", "_free_port", "DEFAULT_URL")}
        self.addCleanup(lambda: [setattr(sb, n, v) for n, v in saved.items()])
        sb.DEFAULT_URL = fake.url            # a healthy gateway lane must be ignored
        sb._free_port = lambda: int(fake.url.rsplit(":", 1)[1])
        order, started, killed = [], [], []
        sb.free_comfy_vram = lambda: order.append("free")
        proc = types.SimpleNamespace(poll=lambda: None, returncode=None, pid=1)

        def spawn(spec, adopt=None):
            order.append("spawn")
            started.append(spec)
            return proc

        sb._spawn = spawn
        sb._stop = killed.append
        asked = []
        with sb.open_strata(1023, label=sb.QWEN4_LABEL, ensure_vram=lambda need, label: (order.append("vram"), asked.append((need, label)))) as server:
            self.assertIs(server.process, proc)
            self.assertEqual(server.model, "qwen4-35b-a3b-uncensored")
            copy = started[0]["copy"]
            self.assertTrue(os.path.isfile(copy))
        self.assertEqual(order, ["free", "vram", "spawn"])
        self.assertEqual(asked, [(sb.QWEN4_VRAM_BYTES, sb.QWEN4_LABEL)])
        self.assertEqual(killed, [proc])
        self.assertFalse(os.path.exists(copy))
        self.assertEqual(fake.posts("/v1/unload"), [])

    def test_a_server_that_exits_while_loading_raises_and_cleans_up(self):
        saved = {n: getattr(sb, n) for n in ("_spawn", "_stop", "free_comfy_vram", "_free_port")}
        self.addCleanup(lambda: [setattr(sb, n, v) for n, v in saved.items()])
        sb.free_comfy_vram = lambda: None
        sb._free_port = lambda: 9
        proc = types.SimpleNamespace(poll=lambda: 3, returncode=3, pid=1)
        killed, started = [], []
        sb._spawn = lambda spec, adopt=None: started.append(spec) or proc
        sb._stop = killed.append
        with self.assertRaises(sb.StrataUnavailable) as caught:
            with sb.open_strata(1023, label=sb.QWEN4_LABEL):
                pass
        self.assertIn("exited with code 3", str(caught.exception))
        self.assertEqual(killed, [proc])
        self.assertFalse(os.path.exists(started[0]["copy"]))


class DropdownTests(unittest.TestCase):
    def test_qwen4_is_the_default_and_flash_next_stays_last(self):
        saved = pr._mod
        pr._mod = lambda name: types.SimpleNamespace(writer_choices=lambda: ["Swift 1.5 (NInfer)", "Other"])
        try:
            self.assertEqual(pr.writer_choices(), [sb.QWEN4_LABEL, "Swift 1.5 (NInfer)", "Other", sb.LABEL])
        finally:
            pr._mod = saved

    def test_without_the_pack_the_dropdown_is_the_install_hint(self):
        saved = pr._mod

        def boom(name):
            raise RuntimeError("missing")

        pr._mod = boom
        try:
            self.assertEqual(pr.writer_choices(), [pr.MISSING])
        finally:
            pr._mod = saved


class RewriteWithStrataTests(unittest.TestCase):
    ensure_vram = staticmethod(lambda need, label: None)

    def run_rewrite(self, thinking, budget, max_new=100, label=sb.LABEL):
        events, chats = [], []

        class Server:
            def chat(self, messages, **kw):
                chats.append(kw)
                events.append("chat")
                return "FINAL"

        @contextlib.contextmanager
        def session(*a, **kw):
            self.session_kw = kw
            events.append("session open")
            try:
                yield None
            finally:
                events.append("session closed")

        @contextlib.contextmanager
        def open_strata(budget_, adopt=None, on_wait=None, **_kw):
            self.opened_budget = budget_
            self.opened_kw = _kw
            events.append("strata open")
            try:
                yield Server()
            finally:
                events.append("strata closed")

        def build(guide, task, prompt, resolution, duration, refs, system=""):
            return [{"role": "system", "content": "SYS"}, {"role": "user", "content": f"original_prompt: {prompt}"}]

        mods = {
            "nodes": types.SimpleNamespace(DEFAULT_OPTIONS={}, caption_question=lambda *a: "?"),
            "paths": types.SimpleNamespace(),
            "guides": types.SimpleNamespace(text=lambda *a: "GUIDE"),
            "guide_prompt": types.SimpleNamespace(GUIDE_FOR_MODE={"T2VA": 1}, FIELDS_FOR_MODE={"T2VA": ["a"]},
                                                  build_messages=build, context_needed=lambda m, b: 4096),
            "fields": types.SimpleNamespace(split_fields=lambda t, n: {"a": t}, missing=lambda s, n: []),
            "checks": types.SimpleNamespace(looping=lambda t: False),
            "mtmd_engine": types.SimpleNamespace(session=session),
            "aspect": types.SimpleNamespace(resolve=lambda a, d: "16:9"),
            "constants": types.SimpleNamespace(answer_only=lambda t: t),
            "runner": types.SimpleNamespace(_adopt=lambda p: None, ensure_vram=self.ensure_vram),
        }
        saved = (pr._mod, pr.available, pr._load_cache, sb.open_strata)
        pr._mod = lambda name: mods[name]
        pr.available = lambda: True
        pr._load_cache = lambda: {}
        sb.open_strata = open_strata
        try:
            clips = [{"id": "1", "prompt": "ask", "duration": 10}]
            settings = {"rewrite_mode": "pending clips", "rewrite_writer_model": label,
                        "rewrite_task": "T2VA", "rewrite_parallel": 3, "rewrite_max_new_tokens": max_new,
                        "rewrite_thinking": thinking, "rewrite_reasoning_budget": budget}
            pr.rewrite_clips(clips, {}, settings, aspect_text="1280x720")
        finally:
            pr._mod, pr.available, pr._load_cache, sb.open_strata = saved
        return clips, events, chats

    def test_writer_runs_on_strata_with_budget_on_top_of_the_answer(self):
        clips, events, chats = self.run_rewrite(True, 4096)
        self.assertEqual(chats[0]["max_new_tokens"], 100 + 4096)
        self.assertTrue(chats[0]["enable_thinking"])
        self.assertEqual(self.opened_budget, 4096)
        self.assertEqual(clips[0]["prompt"], "FINAL")
        self.assertEqual(events, ["strata open", "chat", "strata closed"])

    def test_qwen4_label_is_passed_to_the_opener_with_the_vram_check(self):
        clips, events, chats = self.run_rewrite(True, 1024, label=sb.QWEN4_LABEL)
        self.assertEqual(self.opened_kw["label"], sb.QWEN4_LABEL)
        self.assertIs(self.opened_kw["ensure_vram"], self.ensure_vram)
        self.assertEqual(self.opened_budget, 1024)
        self.assertEqual(chats[0]["max_new_tokens"], 100 + 1024)
        self.assertEqual(clips[0]["prompt"], "FINAL")

    def test_thinking_off_gives_no_thinking_and_no_extra_tokens(self):
        _, _, chats = self.run_rewrite(False, 4096)
        self.assertEqual(chats[0]["max_new_tokens"], 100)
        self.assertFalse(chats[0]["enable_thinking"])

    def test_unrestricted_budget_becomes_the_default_budget(self):
        _, _, chats = self.run_rewrite(True, -1)
        self.assertEqual(self.opened_budget, sb.DEFAULT_BUDGET)
        self.assertEqual(chats[0]["max_new_tokens"], 100 + sb.DEFAULT_BUDGET)


class ParallelRewriteTests(RewriteWithStrataTests):
    def run_parallel(self, label, clips_n=6, parallel=4, launched=None, chained=False):
        import threading
        import time as _time
        lock, state = threading.Lock(), {"now": 0, "peak": 0}
        opened = {}

        class Server:
            def __init__(self, slots):
                self.slots = slots

            def chat(self, messages, **kw):
                with lock:
                    state["now"] += 1
                    state["peak"] = max(state["peak"], state["now"])
                _time.sleep(0.15)
                with lock:
                    state["now"] -= 1
                return "FINAL"

        @contextlib.contextmanager
        def open_strata(budget_, adopt=None, on_wait=None, **kw):
            opened.update(kw)
            yield Server(launched if launched is not None else kw.get("slots", 1))

        def build(guide, task, prompt, resolution, duration, refs, system=""):
            return [{"role": "system", "content": "SYS"}, {"role": "user", "content": f"original_prompt: {prompt}"}]

        mods = {
            "nodes": types.SimpleNamespace(DEFAULT_OPTIONS={}, caption_question=lambda *a: "?"),
            "paths": types.SimpleNamespace(),
            "guides": types.SimpleNamespace(text=lambda *a: "GUIDE"),
            "guide_prompt": types.SimpleNamespace(GUIDE_FOR_MODE={"T2VA": 1}, FIELDS_FOR_MODE={"T2VA": ["a"]},
                                                  build_messages=build, context_needed=lambda m, b: 4096),
            "fields": types.SimpleNamespace(split_fields=lambda t, n: {"a": t}, missing=lambda s, n: []),
            "checks": types.SimpleNamespace(looping=lambda t: False),
            "mtmd_engine": types.SimpleNamespace(session=None),
            "aspect": types.SimpleNamespace(resolve=lambda a, d: "16:9"),
            "constants": types.SimpleNamespace(answer_only=lambda t: t),
            "runner": types.SimpleNamespace(_adopt=lambda p: None, ensure_vram=lambda n, l: None),
        }
        saved = (pr._mod, pr.available, pr._load_cache, sb.open_strata)
        pr._mod = lambda name: mods[name]
        pr.available = lambda: True
        pr._load_cache = lambda: {}
        sb.open_strata = open_strata
        try:
            clips = [{"id": str(i), "prompt": f"ask {i}", "duration": 10} for i in range(clips_n)]
            settings = {"rewrite_mode": "pending clips", "rewrite_writer_model": label, "rewrite_task": "T2VA",
                        "rewrite_parallel": parallel, "rewrite_max_new_tokens": 100, "rewrite_thinking": False,
                        "rewrite_previous_clips": "final prompts" if chained else "raw asks"}
            pr.rewrite_clips(clips, {}, settings, aspect_text="1280x720")
        finally:
            pr._mod, pr.available, pr._load_cache, sb.open_strata = saved
        return clips, opened, state["peak"]

    def test_qwen4_is_started_with_the_slots_and_the_writers_overlap(self):
        clips, opened, peak = self.run_parallel(sb.QWEN4_LABEL, clips_n=6, parallel=4)
        self.assertEqual(opened["slots"], 4)
        self.assertEqual(peak, 4)
        self.assertTrue(all(c["prompt"] == "FINAL" for c in clips))

    def test_slots_never_exceed_the_clips_to_write(self):
        _, opened, peak = self.run_parallel(sb.QWEN4_LABEL, clips_n=2, parallel=8)
        self.assertEqual((opened["slots"], peak), (2, 2))

    def test_auto_slots_are_clips_capped_at_4(self):
        for clips_n, want in ((2, 2), (8, 4), (20, 4)):
            _, opened, peak = self.run_parallel(sb.QWEN4_LABEL, clips_n=clips_n, parallel=0)
            self.assertEqual((opened["slots"], peak), (want, want))

    def test_auto_is_the_default_when_the_setting_is_missing(self):
        _, opened, _ = self.run_parallel(sb.QWEN4_LABEL, clips_n=8, parallel=None)
        self.assertEqual(opened["slots"], 4)

    def test_manual_slots_up_to_12(self):
        _, opened, peak = self.run_parallel(sb.QWEN4_LABEL, clips_n=16, parallel=12)
        self.assertEqual((opened["slots"], peak), (12, 12))
        _, opened, _ = self.run_parallel(sb.QWEN4_LABEL, clips_n=20, parallel=16)
        self.assertEqual(opened["slots"], 16)
        self.assertEqual(sb.qwen4_slots(16), 12)

    def test_manual_one_is_one_slot(self):
        _, opened, peak = self.run_parallel(sb.QWEN4_LABEL, clips_n=4, parallel=1)
        self.assertEqual((opened["slots"], peak), (1, 1))

    def test_auto_for_a_non_strata_writer_is_3(self):
        for clips_n in (1, 2, 8, 20):
            self.assertEqual(pr.resolve_parallel(0, False, clips_n), 3)
        self.assertEqual(pr.resolve_parallel(5, False, 20), 5)
        self.assertEqual([pr.resolve_parallel(0, True, n) for n in (2, 8, 20)], [2, 4, 4])

    def test_widget_spec(self):
        import re
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "master_node.py"), encoding="utf-8").read()
        m = re.search(r'"rewrite_parallel": \("INT", \{"default": (\d+), "min": (\d+), "max": (\d+)', src)
        self.assertEqual(tuple(map(int, m.groups())), (0, 0, 12))

    def test_a_server_with_fewer_slots_caps_the_writers(self):
        _, _, peak = self.run_parallel(sb.QWEN4_LABEL, clips_n=6, parallel=6, launched=2)
        self.assertEqual(peak, 2)

    def test_final_prompt_chaining_stays_serial(self):
        _, opened, peak = self.run_parallel(sb.QWEN4_LABEL, clips_n=4, parallel=4, chained=True)
        self.assertEqual((opened["slots"], peak), (1, 1))

    def test_flash_next_keeps_one_slot_and_one_writer(self):
        _, opened, peak = self.run_parallel(sb.LABEL, clips_n=4, parallel=4)
        self.assertEqual((opened["slots"], peak), (1, 1))


if __name__ == "__main__":
    unittest.main()
