"""Strata (Qwen3.8-Flash-Next on the 5090) as a writer backend for the built-in rewriter.

The rewriter pack can only spawn a llama-server / ninfer-serve of its own from a
local model file, so a model that already lives behind an HTTP endpoint cannot be
picked there. This module is the other half: an OpenAI-chat client for one such
endpoint, with the same ``chat()`` the pack's ``Server`` has, so the planner and
the clip writers call it unchanged.

Where the endpoint comes from, in order:

1. ``MINIMAX_H3_STRATA_URL`` set: attach to exactly that, never start anything.
2. ``http://127.0.0.1:8095`` (the gateway lane's own port) already answering
   ``/health``: attach to it. The process is not ours, so it is never killed;
   the model is unloaded on release (``POST /v1/unload``) so the card goes back
   to ComfyUI.
3. Nothing answering: start Strata the way the GPU gateway's ``strata`` backend
   does (command read from the gateway's ``backends.json``), on a private port,
   and kill it on release. The gateway cannot do this for us: a request to
   ``/strata`` made from inside a running ComfyUI job is refused by its render
   guard (503), and with the queue idle it would evict ComfyUI.

Always direct to the loopback port, never through the gateway at :9000.

Strata specifics (read from its server, not guessed): the thinking budget is a
top-level ``reasoning_budget_tokens`` and its wrap-up message is built in (there
is no per-request message field); ``chat_template_kwargs.enable_thinking`` can
only switch thinking off; ``repeat_penalty`` is not part of its sampling; one
sequence runs at a time.

Qwen4-35B-A3B Uncensored (``QWEN4_LABEL``) is the second Strata writer and the dropdown default. It is
always started here, never attached to: the gateway lane on 8095 serves the other model. The launch is the
Strata front's own ``fastserve.py`` (its memoised-probe launcher) on a private port with a per-launch copy of
the run config (``S1-direct-256k.json``: its own ``port``, ``log`` and the call's thinking budget; the original is never
written), and the whole process tree is killed on release, so the gateway lane's strata.exe is left alone. It
has no vision shard: pictures are labelled but not described, as for any writer without vision.

Vision: Strata reads pictures when its config has a ``vision`` section (the model's
mmproj through ``strata-vision``) and the engine was started with ``--vision``. Pictures
arrive as OpenAI ``image_url`` parts (a ``data:`` URL), each up to ``vision.max_tokens``
(1024) context tokens. ``vision_available()`` says whether a Strata that is running, or
the one the gateway's command would start, can take them; the final stream chunk carries
``usage`` (kept as ``last_usage``).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

_LOG = logging.getLogger("minimax_h3_master_extender.strata")

LABEL = "Strata - Qwen3.8-Flash-Next (local endpoint, 5090)"
QWEN4_LABEL = "Strata - Qwen4-35B-A3B Uncensored (local, 5090)"
LABELS = (QWEN4_LABEL, LABEL)
DEFAULT_URL = "http://127.0.0.1:8095"
MODEL_ID = "qwen3.8-flash-next-iq3_s"
QWEN4_MODEL_ID = "qwen4-35b-a3b-uncensored"
DEFAULT_BUDGET = 4096

URL_ENV = "MINIMAX_H3_STRATA_URL"
GATEWAY_CONFIG_ENV = "MINIMAX_H3_GPU_GATEWAY_CONFIG"
GATEWAY_LANE = "strata"

QWEN4_CONFIG_ENV = "MINIMAX_H3_QWEN4_CONFIG"
QWEN4_PYTHON_ENV = "MINIMAX_H3_QWEN4_PYTHON"
QWEN4_FASTSERVE_ENV = "MINIMAX_H3_QWEN4_FASTSERVE"
QWEN4_ROOT = r"C:\Users\user\Projects\strata-qwen4"
QWEN4_CONFIG = os.path.join(QWEN4_ROOT, "S1V-direct-256k-vision.json")   # S1 + the Qwen4 mmproj on strata-vision (GPU reader)
QWEN4_FASTSERVE = os.path.join(QWEN4_ROOT, "fastserve.py")
QWEN4_PYTHON = os.path.join(QWEN4_ROOT, ".venv", "Scripts", "python.exe")
# Measured 2026-12: ~10 s from spawn to /health, ~23 GB of VRAM (18.16 GiB expert cache), 18 GiB of pinned RAM.
QWEN4_VRAM_BYTES = 24 << 30
QWEN4_STARTUP_SECONDS = 180.0
QWEN4_MAX_SLOTS = 12       # --batch slots Strata runs together: 12 at 32K keeps 98% of the experts on the card (16 drops to 88%, throughput is flat past 8)
QWEN4_AUTO_SLOTS = 4       # rewrite_parallel 0 (auto): the fastest measured real run (8 clips: 58 s at 4 against 70 s at 8)
QWEN4_SLOT_CTX = 32768     # context per slot when batched: a rewrite is ~13K (guide + pictures + thinking + answer); 64K/slot at 8 slots pushed experts out of VRAM
QWEN4_MAX_CTX = 262144

STARTUP_SECONDS = 420.0
REQUEST_SECONDS = 900.0
HEALTH_INTERVAL = 1.0
RETRY_SECONDS = 5.0


class StrataUnavailable(RuntimeError):
    pass


def is_strata(label) -> bool:
    return label in LABELS


def is_qwen4(label) -> bool:
    return label == QWEN4_LABEL


def model_id_of(label) -> str:
    return QWEN4_MODEL_ID if is_qwen4(label) else MODEL_ID


def request_body(messages: list[dict], *, seed: int, greedy: bool, max_new_tokens: int, temperature: float = 0.7,
                 top_p: float = 0.8, top_k: int = 20, thinking: bool, budget: int, model: str = MODEL_ID) -> dict:
    """The chat request. Thinking carries its budget on every call, even when it is off."""
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_new_tokens),
        "seed": int(seed),
        "stream": True,
        "reasoning_budget_tokens": int(budget) if int(budget) > 0 else DEFAULT_BUDGET,
        "chat_template_kwargs": {"enable_thinking": bool(thinking)},
    }
    if greedy:
        body["temperature"] = 0.0
    else:
        body.update(temperature=float(temperature), top_p=float(top_p), top_k=int(top_k))
    return body


def _delta(raw: bytes) -> tuple[str, str]:
    line = raw.decode("utf-8", errors="replace").strip()
    if not line.startswith("data:"):
        return "", ""
    payload = line[5:].strip()
    if not payload or payload == "[DONE]":
        return "", ""
    try:
        parsed = json.loads(payload)
    except ValueError:
        return "", ""
    if isinstance(parsed.get("error"), dict):
        raise RuntimeError(f"Strata stream error: {parsed['error'].get('message', parsed['error'])}")
    delta = ((parsed.get("choices") or [{}])[0].get("delta")) or {}
    return delta.get("content") or "", delta.get("reasoning_content") or ""


def _usage(raw: bytes) -> dict | None:
    line = raw.decode("utf-8", errors="replace").strip()
    if not line.startswith("data:") or '"usage"' not in line:
        return None
    try:
        usage = json.loads(line[5:].strip()).get("usage")
    except ValueError:
        return None
    return usage if isinstance(usage, dict) else None


def _interrupted() -> bool:
    try:
        import comfy.model_management as mm

        return bool(mm.processing_interrupted())
    except Exception:
        return False


def _healthy(base: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=2) as answer:
            return answer.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


class StrataServer:
    """One Strata endpoint, asked through ``chat()`` like the pack's own server."""

    def __init__(self, base: str, model: str = MODEL_ID, budget: int = DEFAULT_BUDGET, process=None, slots: int = 1):
        self.base = base.rstrip("/")
        self.slots = max(1, int(slots))
        self.model = model
        self.budget = budget if budget > 0 else DEFAULT_BUDGET
        self.process = process
        self.last_usage: dict | None = None

    def chat(self, messages: list[dict], seed: int = 42, greedy: bool = True, max_new_tokens: int = 2048,
             temperature: float = 0.7, top_p: float = 0.8, top_k: int = 20, repeat_penalty: float | None = None,
             enable_thinking: bool | None = None, on_text=None, on_reasoning=None) -> str:
        # repeat_penalty is accepted for the pack's signature and dropped: Strata does not sample with it.
        body = request_body(messages, seed=seed, greedy=greedy, max_new_tokens=max_new_tokens,
                            temperature=temperature, top_p=top_p, top_k=top_k,
                            thinking=bool(enable_thinking), budget=self.budget, model=self.model)
        data = json.dumps(body).encode("utf-8")
        give_up = time.monotonic() + STARTUP_SECONDS
        while True:
            request = urllib.request.Request(f"{self.base}/v1/chat/completions", data=data,
                                             headers={"Content-Type": "application/json"})
            try:
                return self._read(request, on_text, on_reasoning)
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")[:600]
                # An unloaded Strata (idle unload, or still loading) answers 503 "starting; try again shortly".
                if error.code == 503 and "starting" in detail and time.monotonic() < give_up:
                    time.sleep(RETRY_SECONDS)
                    continue
                raise RuntimeError(f"Strata refused the request ({error.code}): {detail}") from error
            except (urllib.error.URLError, OSError) as error:
                raise RuntimeError(f"Strata stopped answering at {self.base}: {error}") from error

    def _read(self, request, on_text, on_reasoning) -> str:
        pieces: list[str] = []
        thoughts: list[str] = []
        with urllib.request.urlopen(request, timeout=REQUEST_SECONDS) as answer:
            for raw in answer:
                if _interrupted():
                    import comfy.model_management as mm

                    raise mm.InterruptProcessingException()
                usage = _usage(raw)
                if usage is not None:
                    self.last_usage = usage
                piece, thought = _delta(raw)
                if thought:
                    thoughts.append(thought)
                    if on_reasoning is not None:
                        on_reasoning("".join(thoughts))
                if not piece:
                    continue
                pieces.append(piece)
                if on_text is not None and on_text("".join(pieces)):
                    break
        return "".join(pieces).strip()

    def unload(self) -> str:
        """Give the card back without stopping the process. Never raises: busy or old servers are fine."""
        request = urllib.request.Request(f"{self.base}/v1/unload", data=b"{}", method="POST",
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=60) as answer:
                return f"HTTP {answer.status}"
        except urllib.error.HTTPError as error:
            return f"HTTP {error.code}"
        except (urllib.error.URLError, OSError):
            return "unreachable"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _gateway_config_path() -> str:
    given = os.environ.get(GATEWAY_CONFIG_ENV)
    if given:
        return given
    here = os.path.dirname(os.path.abspath(__file__))
    # <portable>/ComfyUI/custom_nodes/<this pack> -> <Projects>/gpu-gateway/backends.json beside <portable>
    return os.path.normpath(os.path.join(here, "..", "..", "..", "..", "gpu-gateway", "backends.json"))


def launch_spec(port: int) -> dict | None:
    """The gateway's own ``strata`` command with the port swapped, or None without a gateway config."""
    try:
        with open(_gateway_config_path(), "r", encoding="utf-8") as handle:
            lane = json.load(handle)["backends"][GATEWAY_LANE]
        command = [str(part) for part in lane["cmd"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if "--port" in command[:-1]:
        command[command.index("--port") + 1] = str(port)
    else:
        command += ["--port", str(port)]
    return {"cmd": command, "cwd": lane.get("cwd") or None, "env": dict(lane.get("env") or {})}


def qwen4_slots(slots) -> int:
    return max(1, min(QWEN4_MAX_SLOTS, int(slots or 1)))


def qwen4_slot_context(slots: int, slot_ctx: int = 0) -> int:
    """Context per slot of a batched Qwen4: ``QWEN4_SLOT_CTX`` (a rewrite needs about 13K), raised to ``slot_ctx`` when a run needs more."""
    need = max(QWEN4_SLOT_CTX, int(slot_ctx or 0))
    return min(-(-need // 4096) * 4096, QWEN4_MAX_CTX)


def _set_arg(args: list, flag: str, value=None) -> None:
    """Put ``flag`` (with ``value``) in ``args`` once: an existing one is replaced, never repeated."""
    if flag in args:
        at = args.index(flag)
        if value is not None:
            if at + 1 < len(args):
                args[at + 1] = str(value)
            else:
                args.append(str(value))
        return
    args += [flag] if value is None else [flag, str(value)]


def qwen4_spec(port: int, budget: int, folder: str | None = None, slots: int = 1, slot_ctx: int = 0) -> dict:
    """The command that starts Qwen4 on ``port``: fastserve.py with a copy of the run config.

    The copy carries this launch's ``port``, its own ``log`` (beside the copy, so two launches never share one) and the
    thinking budget; every request also names its budget, which wins. ``spec["copy"]`` is the file to delete afterwards.
    ``slots`` (1..12) above 1 adds ``--batch N --batch-mtp`` to the copy's engine args (N requests decode together) and sets
    ``--max-context`` to the context of ONE slot there (``qwen4_slot_context``); one slot keeps the run config's own value.
    The server reads the slot count from ``--batch`` (parallel_args skips the config's "parallel" key when ``--batch`` is in the args).
    """
    source = os.environ.get(QWEN4_CONFIG_ENV) or QWEN4_CONFIG
    fastserve = os.environ.get(QWEN4_FASTSERVE_ENV) or QWEN4_FASTSERVE
    python = os.environ.get(QWEN4_PYTHON_ENV) or QWEN4_PYTHON
    for what, path in (("run config", source), ("launcher", fastserve), ("python", python)):
        if not os.path.isfile(path):
            raise StrataUnavailable(f"Qwen4 {what} not found: {path}")
    with open(source, "r", encoding="utf-8-sig") as handle:
        config = json.load(handle)
    folder = folder or os.path.join(tempfile.gettempdir(), "minimax_h3_qwen4")
    os.makedirs(folder, exist_ok=True)
    copy = os.path.join(folder, f"run-{port}.json")
    config.update(port=int(port), log=os.path.join(folder, f"run-{port}.log"))
    slots = qwen4_slots(slots)
    if slots > 1:
        args = [str(a) for a in config.get("args") or []]
        _set_arg(args, "--batch", slots)
        _set_arg(args, "--batch-mtp")
        _set_arg(args, "--max-context", qwen4_slot_context(slots, slot_ctx))
        config["args"] = args
    if int(budget) > 0:
        config["reasoning_budget_tokens"] = int(budget)
    with open(copy, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=1)
    command = [python, fastserve, "--engine", "strata", "--config", copy, "--port", str(int(port)), "--no-api-key", "--offline"]
    return {"cmd": command, "cwd": os.path.dirname(fastserve), "env": {}, "copy": copy, "log": config["log"], "slots": slots}


def _config_of(command: list[str]) -> str:
    return command[command.index("--config") + 1] if "--config" in command[:-1] else ""


def configured_vision(command: list[str]) -> bool:
    """Whether the Strata that ``command`` starts reads pictures: its ``--config`` file has the ``--vision`` engine
    flag and a ``vision`` section whose encoder and mmproj files exist."""
    try:
        with open(_config_of(command), "r", encoding="utf-8-sig") as handle:
            config = json.load(handle)
        vision = config.get("vision")
        return ("--vision" in config.get("args", []) and isinstance(vision, dict)
                and all(os.path.isfile(str(vision.get(key) or "")) for key in ("exe", "mmproj")))
    except (OSError, ValueError, AttributeError, TypeError):
        return False


def _served_vision(base: str) -> bool:
    """What a running Strata says of itself (``/v1/models`` lists the model's input modalities, loaded or not)."""
    try:
        with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as answer:
            listed = json.load(answer).get("data") or [{}]
        return "image" in ((listed[0].get("architecture") or {}).get("input_modalities") or [])
    except (urllib.error.URLError, OSError, ValueError, AttributeError, IndexError):
        return False


def vision_available(label=LABEL) -> bool:
    """Can the Strata this run will use take pictures? Asks a running one; else reads the config it would start with.

    Never starts or loads anything. False when neither can be found, which sends the rewriter down its no-vision path.
    Qwen4: True when its run config carries a "vision" section (strata-vision + the Qwen4 mmproj), read from the file only.
    """
    if is_qwen4(label):
        try:
            with open(os.environ.get(QWEN4_CONFIG_ENV) or QWEN4_CONFIG, encoding="utf-8") as f:
                vision = json.load(f).get("vision")
        except (OSError, ValueError):
            return False
        return isinstance(vision, dict) and bool(vision.get("mmproj"))
    explicit = (os.environ.get(URL_ENV) or "").strip()
    base = explicit.rstrip("/") or DEFAULT_URL
    if _healthy(base):
        return _served_vision(base)
    if explicit:
        return False
    spec = launch_spec(0)
    return spec is not None and configured_vision(spec["cmd"])


def _spawn(spec: dict, adopt=None):
    environment = dict(os.environ)
    environment.update(spec["env"])
    log_path = os.path.join(tempfile.gettempdir(), "minimax_h3_strata.log")
    if spec.get("copy"):
        log_path = os.path.join(os.path.dirname(spec["copy"]), "launcher.log")
    log_file = open(log_path, "ab", buffering=0)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    _LOG.info("starting Strata: %s (log %s)", " ".join(spec["cmd"]), log_path)
    process = subprocess.Popen(spec["cmd"], cwd=spec["cwd"], env=environment, stdin=subprocess.DEVNULL,
                               stdout=log_file, stderr=subprocess.STDOUT, creationflags=flags)
    if adopt is not None:
        try:
            adopt(process)
        except Exception:
            _LOG.debug("not adopted", exc_info=True)
    return process


def _stop(process) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        import psutil

        victims = psutil.Process(process.pid).children(recursive=True) + [psutil.Process(process.pid)]
        for victim in victims:
            with contextlib.suppress(psutil.NoSuchProcess):
                victim.kill()
        psutil.wait_procs(victims, timeout=15)
    except ImportError:
        process.kill()
    except Exception:
        _LOG.debug("tree kill failed", exc_info=True)
        process.kill()
    with contextlib.suppress(Exception):
        process.wait(timeout=15)


def free_comfy_vram() -> None:
    """Strata takes the whole card: put ComfyUI's models away first, as the pack does for its own writers."""
    try:
        import comfy.model_management as mm

        mm.unload_all_models()
        mm.soft_empty_cache(force=True)
    except Exception:
        _LOG.debug("free_comfy_vram skipped", exc_info=True)


@contextlib.contextmanager
def open_strata(budget: int = DEFAULT_BUDGET, adopt=None, on_wait=None, label: str = LABEL, ensure_vram=None, slots: int = 1, slot_ctx: int = 0):
    """Yield a ready :class:`StrataServer`; on exit kill what we started, or unload what we attached to.

    ``label`` picks the model. Qwen4 is always started here (never attached to), after ComfyUI's models are put
    away, any parked shared server is closed and ``ensure_vram(bytes, label)`` has had its say about the card.
    ``slots`` (Qwen4 only) is how many requests it runs together; the yielded server reports ``slots``. An attached server
    (Flash-Next) keeps one.
    """
    qwen4 = is_qwen4(label)
    explicit = "" if qwen4 else (os.environ.get(URL_ENV) or "").strip()
    base = explicit.rstrip("/") or DEFAULT_URL
    process = None
    spec = None
    deadline_seconds = QWEN4_STARTUP_SECONDS if qwen4 else STARTUP_SECONDS
    free_comfy_vram()
    if qwen4:
        with contextlib.suppress(Exception):
            try:
                from . import shared_server
            except ImportError:
                import shared_server
            shared_server.close()
        if ensure_vram is not None:
            ensure_vram(QWEN4_VRAM_BYTES, label)
    if not qwen4 and _healthy(base):
        _LOG.info("Strata: attached to %s (not ours: unloaded, not killed, on release)", base)
    elif explicit:
        raise StrataUnavailable(f"Strata does not answer at {base} ({URL_ENV}); start it, or unset {URL_ENV}.")
    else:
        port = _free_port()
        spec = qwen4_spec(port, budget, slots=slots, slot_ctx=slot_ctx) if qwen4 else launch_spec(port)
        if spec is None:
            raise StrataUnavailable(
                f"Strata does not answer at {base} and no GPU gateway config was found to start it from "
                f"(set {GATEWAY_CONFIG_ENV} to its backends.json, or {URL_ENV} to a running Strata).")
        process = _spawn(spec, adopt)
        base = f"http://127.0.0.1:{port}"
        started = time.monotonic()
        try:
            while not _healthy(base):
                if process.poll() is not None:
                    raise StrataUnavailable(f"Strata exited with code {process.returncode} while loading "
                                            f"(log: {spec.get('log') or os.path.join(tempfile.gettempdir(), 'minimax_h3_strata.log')}).")
                if time.monotonic() - started > deadline_seconds:
                    raise StrataUnavailable(f"Strata did not answer /health within {deadline_seconds:.0f} s.")
                if on_wait is not None:
                    on_wait(time.monotonic() - started)
                time.sleep(HEALTH_INTERVAL)
        except BaseException:
            _stop(process)
            _drop(spec)
            raise
        _LOG.info("Strata: started on %s in %.0f s", base, time.monotonic() - started)
    server = StrataServer(base, model_id_of(label), budget, process, slots=spec["slots"] if spec and spec.get("slots") else 1)
    try:
        yield server
    finally:
        if process is not None:
            _stop(process)
            _drop(spec)
            _LOG.info("Strata: stopped")
        else:
            _LOG.info("Strata: released (%s)", server.unload())


def _drop(spec) -> None:
    copy = (spec or {}).get("copy")
    if copy:
        with contextlib.suppress(OSError):
            os.remove(copy)
