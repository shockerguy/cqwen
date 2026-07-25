#!/usr/bin/env python3
"""qwen -- terminal client for the locally hosted Qwen3.6-35B-A3B vLLM server.

Modes
  qwen                          interactive REPL
  qwen "explain mmap"           one-shot
  cat main.py | qwen "review"   stdin becomes context
  qwen -i shot.png "what is this?"   image input

Run `qwen --help` for flags, or `/help` inside the REPL.
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

CONFIG_ENV = Path(__file__).resolve().parent.parent / "config.env"
SESSION_DIR = Path(
    os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")
) / "cqwen" / "sessions"

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
VIDEO_EXT = {".mp4", ".webm", ".mkv", ".mov", ".avi"}

# Tool output is fed straight back into the context window, so cap it.
MAX_TOOL_OUTPUT = 8000
PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")

# Sampling presets from the Qwen3.6-35B-A3B model card.
PRESETS = {
    "thinking": dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5),
    "coding": dict(temperature=0.6, top_p=0.95, top_k=20, presence_penalty=0.0),
    "instruct": dict(temperature=0.7, top_p=0.80, top_k=20, presence_penalty=1.5),
}


# --------------------------------------------------------------------------- #
# terminal helpers
# --------------------------------------------------------------------------- #

class C:
    """ANSI codes, blanked when stdout is not a TTY."""

    on = sys.stdout.isatty()
    dim = "\033[2m" if on else ""
    cyan = "\033[36m" if on else ""
    green = "\033[32m" if on else ""
    yellow = "\033[33m" if on else ""
    red = "\033[31m" if on else ""
    bold = "\033[1m" if on else ""
    off = "\033[0m" if on else ""


def err(msg: str) -> None:
    print(f"{C.red}{msg}{C.off}", file=sys.stderr)


def read_server_config() -> tuple[str, str, str]:
    """Parse host/port/key/model out of config.env so the CLI needs no flags."""
    host, port, key, name = "127.0.0.1", "8000", "", "qwen3.6"
    try:
        for line in CONFIG_ENV.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            v = v.strip().strip('"').strip("'")
            if k == "QWEN_HOST":
                host = v or host
            elif k == "QWEN_PORT":
                port = v or port
            elif k == "QWEN_API_KEY":
                key = v
            elif k == "QWEN_SERVED_NAME":
                name = v or name
    except OSError:
        pass
    return f"http://{host}:{port}/v1", key, name


# --------------------------------------------------------------------------- #
# media
# --------------------------------------------------------------------------- #

def encode_media(path: Path, max_side: int) -> tuple[str, str]:
    """Return (kind, data-uri) for an image or video file.

    Images are downscaled to `max_side` first: the vision tower bills roughly
    one token per 28x28 patch, so a 4K screenshot costs thousands of tokens
    for detail the model rarely needs.
    """
    if not path.is_file():
        raise FileNotFoundError(path)
    ext = path.suffix.lower()
    mime = mimetypes.guess_type(str(path))[0]

    if ext in VIDEO_EXT:
        data = path.read_bytes()
        return "video", f"data:{mime or 'video/mp4'};base64,{base64.b64encode(data).decode()}"

    if ext not in IMAGE_EXT:
        raise ValueError(f"unsupported media type: {path.name}")

    raw = path.read_bytes()
    if max_side > 0:
        try:
            import io

            from PIL import Image

            img = Image.open(io.BytesIO(raw))
            if max(img.size) > max_side:
                img.thumbnail((max_side, max_side), Image.LANCZOS)
                buf = io.BytesIO()
                if img.mode in ("RGBA", "P") and ext in (".jpg", ".jpeg"):
                    img = img.convert("RGB")
                img.save(buf, format="PNG")
                raw, mime = buf.getvalue(), "image/png"
        except Exception as exc:  # pillow missing or unreadable image
            err(f"note: could not resize {path.name} ({exc}); sending original")

    return "image", f"data:{mime or 'image/png'};base64,{base64.b64encode(raw).decode()}"


def build_user_message(text: str, media: list[Path], max_side: int) -> dict:
    if not media:
        return {"role": "user", "content": text}
    parts: list[dict] = []
    for path in media:
        kind, uri = encode_media(path, max_side)
        if kind == "image":
            parts.append({"type": "image_url", "image_url": {"url": uri}})
        else:
            parts.append({"type": "video_url", "video_url": {"url": uri}})
    parts.append({"type": "text", "text": text})
    return {"role": "user", "content": parts}


def describe_message(msg: dict) -> str:
    """Flatten a message back to text for session listings."""
    content = msg.get("content")
    if isinstance(content, str):
        return content
    return " ".join(p.get("text", "[media]") for p in content or [])


# --------------------------------------------------------------------------- #
# tools
# --------------------------------------------------------------------------- #

@dataclass
class Tool:
    """An OpenAI function schema plus instructions for running it locally.

    `schema` is sent to the server verbatim; `argv` is what actually executes.
    Arguments are substituted into argv as separate list elements and run
    without a shell, so a hostile argument value cannot inject a command.
    """

    schema: dict
    argv: list[str]
    stdin_json: bool = False
    confirm: bool = True
    timeout: float = 60.0

    @property
    def name(self) -> str:
        return self.schema["function"]["name"]

    @property
    def description(self) -> str:
        return self.schema["function"].get("description", "")


def load_tools(path: Path) -> dict[str, Tool]:
    """Read a tool definition file. See cli/tools.example.json for the format."""
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        data = [data]

    tools: dict[str, Tool] = {}
    for entry in data:
        spec = entry.pop("exec", None)
        if spec is None:
            raise ValueError(f"tool entry in {path} is missing an 'exec' block")
        try:
            name = entry["function"]["name"]
        except (KeyError, TypeError):
            raise ValueError(f"tool entry in {path} is missing function.name") from None
        argv = spec.get("argv")
        if not isinstance(argv, list) or not argv:
            raise ValueError(f"tool {name}: 'exec.argv' must be a non-empty list")
        entry.setdefault("type", "function")
        tools[name] = Tool(
            schema=entry,
            argv=[str(a) for a in argv],
            stdin_json=bool(spec.get("stdin_json", False)),
            confirm=bool(spec.get("confirm", True)),
            timeout=float(spec.get("timeout", 60.0)),
        )
    return tools


def render_argv(argv: list[str], arguments: dict) -> list[str]:
    """Substitute {name} placeholders from the model's arguments object."""
    def replace(match: re.Match) -> str:
        key = match.group(1)
        if key not in arguments:
            raise KeyError(key)
        value = arguments[key]
        return value if isinstance(value, str) else json.dumps(value)

    return [PLACEHOLDER.sub(replace, token) for token in argv]


def execute_tool(
    tool: Tool, arguments: dict, auto_approve: bool, interactive: bool
) -> str:
    """Run one tool call. Never raises -- errors come back as text for the model."""
    try:
        argv = render_argv(tool.argv, arguments)
    except KeyError as exc:
        return f"error: missing required argument {exc}"

    if tool.confirm and not auto_approve:
        if not interactive:
            return (
                "error: refused -- this tool requires confirmation and the CLI is "
                "not attached to a terminal. Re-run with --auto-approve."
            )
        print(f"\n{C.yellow}proposed: {' '.join(argv)}{C.off}")
        try:
            reply = input("run it? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            reply = ""
        if reply not in ("y", "yes"):
            return "error: the user declined to run this tool"

    try:
        proc = subprocess.run(
            argv,
            input=json.dumps(arguments) if tool.stdin_json else None,
            capture_output=True,
            text=True,
            timeout=tool.timeout,
        )
    except FileNotFoundError:
        return f"error: command not found: {argv[0]}"
    except subprocess.TimeoutExpired:
        return f"error: timed out after {tool.timeout}s"
    except OSError as exc:
        return f"error: {exc}"

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        return f"error: exit status {proc.returncode}\n{detail[:MAX_TOOL_OUTPUT]}"

    output = (proc.stdout or "").strip()
    if len(output) > MAX_TOOL_OUTPUT:
        output = output[:MAX_TOOL_OUTPUT] + "\n... [truncated]"
    return output or "(command produced no output)"


# --------------------------------------------------------------------------- #
# client
# --------------------------------------------------------------------------- #

@dataclass
class Stats:
    ttft: float = 0.0
    total: float = 0.0
    decode_s: float = 0.0
    completion_tokens: int = 0
    prompt_tokens: int = 0

    def line(self) -> str:
        rate = (
            self.completion_tokens / self.decode_s
            if self.decode_s > 0 and self.completion_tokens
            else 0.0
        )
        return (
            f"{self.prompt_tokens} in / {self.completion_tokens} out | "
            f"ttft {self.ttft * 1000:.0f} ms | {rate:.1f} tok/s"
        )


@dataclass
class Client:
    base_url: str
    api_key: str
    model: str
    timeout: float = 900.0

    def headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def stream_chat(
        self,
        messages: list[dict],
        params: dict,
        think: bool,
        show_thinking: bool,
        tools: dict[str, Tool] | None = None,
        out=sys.stdout,
    ) -> tuple[str, str, list[dict], Stats]:
        """Stream one completion. Returns (answer, reasoning, tool_calls, stats)."""
        body = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": think},
            **params,
        }
        if tools:
            body["tools"] = [t.schema for t in tools.values()]

        answer: list[str] = []
        reasoning: list[str] = []
        # Tool calls stream in fragments: the name arrives in one delta and the
        # JSON arguments accumulate across many, keyed by index.
        partial_calls: dict[int, dict] = {}
        stats = Stats()
        started = time.perf_counter()
        first_token_at = 0.0
        in_thinking = False

        with httpx.Client(timeout=self.timeout) as client:
            with client.stream(
                "POST", f"{self.base_url}/chat/completions",
                headers=self.headers(), json=body,
            ) as resp:
                if resp.status_code != 200:
                    resp.read()
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")

                for line in resp.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]":
                        break
                    chunk = json.loads(payload)

                    if usage := chunk.get("usage"):
                        stats.prompt_tokens = usage.get("prompt_tokens", 0)
                        stats.completion_tokens = usage.get("completion_tokens", 0)

                    for choice in chunk.get("choices", []):
                        delta = choice.get("delta", {})
                        rc = delta.get("reasoning_content")
                        ct = delta.get("content")

                        if rc:
                            if not first_token_at:
                                first_token_at = time.perf_counter()
                            reasoning.append(rc)
                            if show_thinking:
                                if not in_thinking:
                                    out.write(f"{C.dim}[thinking] ")
                                    in_thinking = True
                                out.write(rc)
                                out.flush()

                        if ct:
                            if not first_token_at:
                                first_token_at = time.perf_counter()
                            if in_thinking:
                                out.write(f"{C.off}\n\n")
                                in_thinking = False
                            answer.append(ct)
                            out.write(ct)
                            out.flush()

                        for fragment in delta.get("tool_calls") or []:
                            if not first_token_at:
                                first_token_at = time.perf_counter()
                            slot = partial_calls.setdefault(
                                fragment.get("index", 0),
                                {"id": "", "type": "function",
                                 "function": {"name": "", "arguments": ""}},
                            )
                            if fragment.get("id"):
                                slot["id"] = fragment["id"]
                            fn = fragment.get("function") or {}
                            if fn.get("name"):
                                slot["function"]["name"] = fn["name"]
                            if fn.get("arguments"):
                                slot["function"]["arguments"] += fn["arguments"]

        if in_thinking:
            out.write(f"{C.off}\n")
        stats.ttft = (first_token_at or time.perf_counter()) - started
        stats.total = time.perf_counter() - started
        stats.decode_s = max(0.0, stats.total - stats.ttft)
        calls = [partial_calls[i] for i in sorted(partial_calls)]
        return "".join(answer), "".join(reasoning), calls, stats

    def health(self) -> str | None:
        try:
            r = httpx.get(f"{self.base_url}/models", headers=self.headers(), timeout=5.0)
            if r.status_code == 200:
                return None
            return f"HTTP {r.status_code}"
        except Exception as exc:
            return str(exc)


# --------------------------------------------------------------------------- #
# conversation loop
# --------------------------------------------------------------------------- #

def converse(
    client: Client,
    messages: list[dict],
    params: dict,
    think: bool,
    show_thinking: bool,
    tools: dict[str, Tool],
    auto_approve: bool,
    interactive: bool,
    max_rounds: int,
    out=sys.stdout,
) -> tuple[str, str, Stats]:
    """Drive one user turn to completion, servicing tool calls along the way.

    Appends every message it generates -- assistant turns, tool results -- to
    `messages`, so the caller's history stays consistent with what the server
    saw. Returns the final assistant text.
    """
    totals = Stats()
    answer = reasoning = ""

    for round_index in range(max(1, max_rounds)):
        answer, reasoning, calls, stats = client.stream_chat(
            messages, params, think, show_thinking, tools=tools or None, out=out
        )
        totals.prompt_tokens = stats.prompt_tokens
        totals.completion_tokens += stats.completion_tokens
        totals.total += stats.total
        totals.decode_s += stats.decode_s
        if not totals.ttft:
            totals.ttft = stats.ttft

        if not calls:
            messages.append({"role": "assistant", "content": answer})
            return answer, reasoning, totals

        # The assistant turn that requested the calls must be recorded before
        # the results, or the next request has tool messages with no parent.
        messages.append(
            {"role": "assistant", "content": answer or None, "tool_calls": calls}
        )

        if round_index == max_rounds - 1:
            out.write(f"\n{C.yellow}stopped: reached --max-tool-rounds "
                      f"({max_rounds}){C.off}\n")
            return answer, reasoning, totals

        for call in calls:
            name = call["function"]["name"]
            raw = call["function"]["arguments"] or "{}"
            try:
                arguments = json.loads(raw)
            except json.JSONDecodeError:
                result = f"error: arguments were not valid JSON: {raw[:200]}"
            else:
                tool = tools.get(name)
                if tool is None:
                    result = f"error: no tool named {name} is registered"
                else:
                    shown = json.dumps(arguments)
                    out.write(f"\n{C.cyan}[tool] {name}({shown[:160]}){C.off}\n")
                    out.flush()
                    result = execute_tool(tool, arguments, auto_approve, interactive)
                    preview = result if len(result) <= 400 else result[:400] + " ..."
                    out.write(f"{C.dim}{preview}{C.off}\n\n")
                    out.flush()
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": result}
            )

    return answer, reasoning, totals


# --------------------------------------------------------------------------- #
# session persistence
# --------------------------------------------------------------------------- #

@dataclass
class Session:
    name: str = ""
    messages: list[dict] = field(default_factory=list)

    def path(self) -> Path:
        return SESSION_DIR / f"{self.name}.json"

    def save(self) -> None:
        SESSION_DIR.mkdir(parents=True, exist_ok=True)
        self.path().write_text(json.dumps(
            {"name": self.name, "updated": time.time(), "messages": self.messages},
            indent=2,
        ))

    @classmethod
    def load(cls, name: str) -> "Session":
        data = json.loads((SESSION_DIR / f"{name}.json").read_text())
        return cls(name=data["name"], messages=data["messages"])


def list_sessions() -> None:
    if not SESSION_DIR.is_dir() or not any(SESSION_DIR.glob("*.json")):
        print("no saved sessions")
        return
    rows = []
    for p in SESSION_DIR.glob("*.json"):
        try:
            d = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        turns = sum(1 for m in d.get("messages", []) if m["role"] == "user")
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(d.get("updated", 0)))
        first = next((describe_message(m) for m in d.get("messages", [])
                      if m["role"] == "user"), "")
        rows.append((when, p.stem, turns, first[:52].replace("\n", " ")))
    for when, name, turns, first in sorted(rows, reverse=True):
        print(f"{C.cyan}{name:<20}{C.off} {when}  {turns:>3} turns  {C.dim}{first}{C.off}")


# --------------------------------------------------------------------------- #
# REPL
# --------------------------------------------------------------------------- #

HELP = """\
/think          enable reasoning mode (default)
/nothink        disable reasoning mode
/thinking       toggle whether reasoning text is displayed
/preset NAME    sampling preset: thinking | coding | instruct
/temp VALUE     set temperature
/system TEXT    replace the system prompt (resets nothing else)
/image PATH     attach an image or video to the next message
/tools          list registered tools
/tools PATH     load tool definitions from a JSON file
/approve        toggle auto-approval of tool execution
/clear          drop conversation history
/retry          re-run the last user message
/save NAME      save this conversation
/load NAME      load a saved conversation
/sessions       list saved conversations
/stats          toggle per-response timing
/help           this list
/exit           quit (Ctrl-D also works)\
"""


def repl(
    client: Client,
    session: Session,
    args: argparse.Namespace,
    loaded_tools: dict[str, Tool],
) -> int:
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.history import FileHistory

        hist = Path.home() / ".local" / "share" / "cqwen" / "history"
        hist.parent.mkdir(parents=True, exist_ok=True)
        pt = PromptSession(history=FileHistory(str(hist)))
        ask = lambda: pt.prompt("qwen> ")  # noqa: E731
    except Exception:
        ask = lambda: input("qwen> ")  # noqa: E731

    think = args.think
    show_thinking = args.show_thinking
    params = dict(PRESETS[args.preset])
    if args.temperature is not None:
        params["temperature"] = args.temperature
    if args.max_tokens:
        params["max_tokens"] = args.max_tokens
    show_stats = args.stats
    pending_media: list[Path] = list(args.image)
    tools: dict[str, Tool] = dict(loaded_tools)
    auto_approve = args.auto_approve

    print(f"{C.bold}Qwen3.6-35B-A3B{C.off} {C.dim}({client.model} @ {client.base_url}) "
          f"-- /help for commands{C.off}")
    if tools:
        print(f"{C.dim}tools: {', '.join(sorted(tools))}{C.off}")

    while True:
        try:
            line = ask().strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue

        if line.startswith("/"):
            cmd, _, rest = line.partition(" ")
            rest = rest.strip()
            if cmd in ("/exit", "/quit"):
                break
            elif cmd == "/help":
                print(HELP)
            elif cmd == "/think":
                think = True
                params = dict(PRESETS["thinking"])
                print(f"{C.dim}reasoning on{C.off}")
            elif cmd == "/nothink":
                think = False
                params = dict(PRESETS["instruct"])
                print(f"{C.dim}reasoning off{C.off}")
            elif cmd == "/thinking":
                show_thinking = not show_thinking
                print(f"{C.dim}reasoning display {'on' if show_thinking else 'off'}{C.off}")
            elif cmd == "/preset":
                if rest in PRESETS:
                    params = dict(PRESETS[rest])
                    print(f"{C.dim}preset {rest}: {params}{C.off}")
                else:
                    err(f"unknown preset; choose from {', '.join(PRESETS)}")
            elif cmd == "/temp":
                try:
                    params["temperature"] = float(rest)
                    print(f"{C.dim}temperature {params['temperature']}{C.off}")
                except ValueError:
                    err("usage: /temp 0.7")
            elif cmd == "/system":
                session.messages = [m for m in session.messages if m["role"] != "system"]
                if rest:
                    session.messages.insert(0, {"role": "system", "content": rest})
                print(f"{C.dim}system prompt set{C.off}")
            elif cmd == "/image":
                p = Path(rest).expanduser()
                if p.is_file():
                    pending_media.append(p)
                    print(f"{C.dim}attached {p.name}{C.off}")
                else:
                    err(f"no such file: {rest}")
            elif cmd == "/tools":
                if rest:
                    try:
                        tools.update(load_tools(Path(rest).expanduser()))
                        print(f"{C.dim}tools: {', '.join(sorted(tools))}{C.off}")
                    except (OSError, ValueError, json.JSONDecodeError) as exc:
                        err(f"could not load {rest}: {exc}")
                elif not tools:
                    print(f"{C.dim}no tools registered; /tools PATH to load{C.off}")
                else:
                    for name in sorted(tools):
                        gate = "auto" if not tools[name].confirm else "confirm"
                        print(f"{C.cyan}{name:<22}{C.off} {C.dim}[{gate}] "
                              f"{tools[name].description[:60]}{C.off}")
            elif cmd == "/approve":
                auto_approve = not auto_approve
                print(f"{C.dim}auto-approve {'on' if auto_approve else 'off'}{C.off}")
            elif cmd == "/clear":
                session.messages = [m for m in session.messages if m["role"] == "system"]
                print(f"{C.dim}history cleared{C.off}")
            elif cmd == "/stats":
                show_stats = not show_stats
                print(f"{C.dim}stats {'on' if show_stats else 'off'}{C.off}")
            elif cmd == "/sessions":
                list_sessions()
            elif cmd == "/save":
                session.name = rest or session.name or time.strftime("chat-%Y%m%d-%H%M%S")
                session.save()
                print(f"{C.dim}saved as {session.name}{C.off}")
            elif cmd == "/load":
                try:
                    session = Session.load(rest)
                    print(f"{C.dim}loaded {rest} ({len(session.messages)} messages){C.off}")
                except (OSError, json.JSONDecodeError) as exc:
                    err(f"could not load {rest}: {exc}")
            elif cmd == "/retry":
                while session.messages and session.messages[-1]["role"] != "user":
                    session.messages.pop()
                if session.messages:
                    last = session.messages.pop()
                    line = describe_message(last)
                    print(f"{C.dim}retrying: {line[:60]}{C.off}")
                else:
                    err("nothing to retry")
                    continue
            else:
                err(f"unknown command {cmd} -- /help for the list")
                continue
            if cmd != "/retry":
                continue

        session.messages.append(build_user_message(line, pending_media, args.max_image_side))
        pending_media = []
        mark = len(session.messages)
        try:
            _, _, stats = converse(
                client, session.messages, params, think, show_thinking,
                tools, auto_approve, sys.stdin.isatty(), args.max_tool_rounds,
            )
        except KeyboardInterrupt:
            print(f"\n{C.dim}interrupted{C.off}")
            del session.messages[mark - 1:]
            continue
        except Exception as exc:
            err(f"\nrequest failed: {exc}")
            del session.messages[mark - 1:]
            continue

        print()
        if show_stats:
            print(f"{C.dim}{stats.line()}{C.off}")
        if session.name:
            session.save()

    if session.name:
        session.save()
    return 0


# --------------------------------------------------------------------------- #
# entrypoint
# --------------------------------------------------------------------------- #

def main() -> int:
    default_url, default_key, default_model = read_server_config()

    p = argparse.ArgumentParser(
        prog="qwen",
        description="Terminal client for the local Qwen3.6-35B-A3B server.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  qwen                               start the REPL
  qwen "why is my mmap slow"         one-shot question
  cat server.py | qwen "find bugs"   pipe context in
  qwen -i diagram.png "explain"      image input
  qwen -s notes "continue"           named, persisted session
""",
    )
    p.add_argument("prompt", nargs="*", help="one-shot prompt; omit for the REPL")
    p.add_argument("--url", default=os.environ.get("QWEN_URL", default_url),
                   help=f"server base URL (default {default_url})")
    p.add_argument("--api-key", default=os.environ.get("QWEN_API_KEY", default_key))
    p.add_argument("-m", "--model", default=os.environ.get("QWEN_MODEL", default_model))

    p.add_argument("--preset", choices=list(PRESETS), default="thinking",
                   help="sampling preset from the model card (default: thinking)")
    p.add_argument("-t", "--temperature", type=float)
    p.add_argument("--top-p", type=float)
    p.add_argument("--top-k", type=int)
    p.add_argument("--presence-penalty", type=float)
    p.add_argument("-n", "--max-tokens", type=int)

    think = p.add_mutually_exclusive_group()
    think.add_argument("--think", dest="think", action="store_true", default=True,
                       help="enable reasoning mode (default)")
    think.add_argument("--no-think", dest="think", action="store_false",
                       help="disable reasoning mode")
    p.add_argument("--hide-thinking", dest="show_thinking", action="store_false",
                   default=True, help="suppress reasoning text in the output")

    p.add_argument("-i", "--image", action="append", type=Path, default=[],
                   metavar="PATH", help="attach an image or video (repeatable)")
    p.add_argument("--max-image-side", type=int, default=1536,
                   help="downscale images to this longest edge; 0 disables (default 1536)")

    p.add_argument("--tools", action="append", type=Path, default=[], metavar="PATH",
                   help="tool definition JSON (repeatable); see cli/tools.example.json")
    p.add_argument("--auto-approve", action="store_true",
                   help="run tools without asking; required for tool use when piped")
    p.add_argument("--max-tool-rounds", type=int, default=8,
                   help="cap on model/tool round trips per turn (default 8)")
    p.add_argument("--list-tools", action="store_true",
                   help="print the tools that would be registered, then exit")

    p.add_argument("-s", "--session", metavar="NAME",
                   help="load/create a named session that persists across runs")
    p.add_argument("--system", metavar="TEXT", help="system prompt")
    p.add_argument("--list-sessions", action="store_true")
    p.add_argument("--delete-session", metavar="NAME")
    p.add_argument("--stats", action="store_true", help="print timing after each response")
    p.add_argument("--json", action="store_true",
                   help="one-shot only: emit a JSON object instead of streaming text")

    args = p.parse_args()

    tools: dict[str, Tool] = {}
    for spec_path in args.tools:
        try:
            tools.update(load_tools(spec_path.expanduser()))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            err(f"could not load tools from {spec_path}: {exc}")
            return 1

    if args.list_tools:
        if not tools:
            print("no tools registered (pass --tools PATH)")
        for name in sorted(tools):
            tool = tools[name]
            gate = "auto" if not tool.confirm else "confirm"
            print(f"{name:<22} [{gate}] {' '.join(tool.argv)}")
            if tool.description:
                print(f"{'':<22} {tool.description}")
        return 0

    if args.list_sessions:
        list_sessions()
        return 0
    if args.delete_session:
        target = SESSION_DIR / f"{args.delete_session}.json"
        if target.exists():
            target.unlink()
            print(f"deleted {args.delete_session}")
            return 0
        err(f"no such session: {args.delete_session}")
        return 1

    client = Client(base_url=args.url, api_key=args.api_key, model=args.model)
    if problem := client.health():
        err(f"cannot reach server at {args.url}: {problem}")
        err("start it with: sudo systemctl start qwen-vllm   (or scripts/serve.sh)")
        return 1

    session = Session()
    if args.session:
        try:
            session = Session.load(args.session)
        except (OSError, json.JSONDecodeError):
            session = Session(name=args.session)
    if args.system:
        session.messages.insert(0, {"role": "system", "content": args.system})

    # Assemble the one-shot prompt from argv and, if piped, stdin.
    prompt = " ".join(args.prompt)
    if not sys.stdin.isatty():
        piped = sys.stdin.read().strip()
        if piped:
            prompt = f"{prompt}\n\n{piped}" if prompt else piped

    if not prompt:
        if not sys.stdout.isatty():
            err("no prompt given")
            return 1
        return repl(client, session, args, tools)

    params = dict(PRESETS[args.preset])
    for name in ("temperature", "top_p", "top_k", "presence_penalty", "max_tokens"):
        if (value := getattr(args, name)) is not None:
            params[name] = value

    session.messages.append(build_user_message(prompt, args.image, args.max_image_side))
    sink = open(os.devnull, "w") if args.json else sys.stdout
    try:
        answer, reasoning, stats = converse(
            client, session.messages, params, args.think,
            args.show_thinking and not args.json,
            tools, args.auto_approve, sys.stdin.isatty(), args.max_tool_rounds,
            out=sink,
        )
    except Exception as exc:
        err(f"request failed: {exc}")
        return 1
    finally:
        if args.json:
            sink.close()

    if session.name:
        session.save()

    if args.json:
        print(json.dumps({
            "content": answer,
            "reasoning_content": reasoning,
            "prompt_tokens": stats.prompt_tokens,
            "completion_tokens": stats.completion_tokens,
            "ttft_s": round(stats.ttft, 3),
            "total_s": round(stats.total, 3),
        }, indent=2))
    else:
        print()
        if args.stats:
            print(f"{C.dim}{stats.line()}{C.off}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
