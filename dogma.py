#!/usr/bin/env python3
"""dogma: a terminal agent harness with a shell, web reading and nested subagents.

Works with any OpenAI-compatible endpoint (OpenRouter, vLLM, SGLang, llama.cpp, ...). Commands run in the folder you
start it from, or in a throwaway Docker container. See README.md.

How it fits together
  main_loop()  reads operator input and dispatches it (handle_input).
  run()        drives the agent one step at a time (a generation, or one tool call) until
               its turn ends, the operator pauses at a step boundary, or the model fails.
               Pending work is saved after every step, so Enter continues it.
  hold()       is the pause prompt inside a running step (Esc Esc or Ctrl-C at once; a single
               Esc waits until the next tool result is recorded). Enter resumes the
               step; typing a message abandons it and steers the agent.
State: S is persistent (latest.json); R lives only in this process.
Prompts and tool schemas live in harness_prompts.py and never change during a run, so the
server can reuse its prompt cache. Settings go in a separate message after them.
"""
import argparse
import atexit
from collections import deque
import codecs
from contextlib import contextmanager
from datetime import datetime, timezone
import getpass
import html
import http.client
import json
import os
from pathlib import Path
import queue
import re
import readline
import select
import shutil
import signal
import socket
import subprocess
import sys
import termios
import threading
import time
import tty
import urllib.error
import urllib.request
import uuid

from rich.console import Console
from rich.live import Live
from rich.markdown import Heading, Markdown
from rich.panel import Panel
from rich.text import Text

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backend  # noqa: E402
import subagent_manager as subagents  # noqa: E402
from harness_prompts import COMPACTION_INSTRUCTION, SUMMARY_REQUEST, SUMMARY_SYSTEM, SYSTEM, TOOLS  # noqa: E402

# ───────────────────────────── configuration ─────────────────────────────
ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = 'deepseek/deepseek-v4.1-flash-1017'
DEFAULT_EFFORT = 80            # 0-100; 67-100 is sent as "high"
CONFIG = Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config') / 'dogma' / 'config.json'


def load_config():
    try:
        return json.loads(CONFIG.read_text())
    except (OSError, ValueError):
        return {}


def save_config(config):
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    temporary = CONFIG.with_suffix('.tmp')
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)   # the key file is private to you
    with os.fdopen(fd, 'w') as out:
        json.dump(config, out, indent=1)
    os.replace(temporary, CONFIG)


def setup():
    # Interactive setup: an OpenRouter key and model, or a self-hosted server URL.
    print('\n\033[1;36mdogma setup\033[0m')
    print('  1) OpenRouter (paste an API key from https://openrouter.ai/keys)\n'
          '  2) A self-hosted OpenAI-compatible server (vLLM, SGLang, llama.cpp, ...)')
    choice = ''
    while choice not in ('1', '2'):
        choice = input('Choose 1 or 2 [1]: ').strip() or '1'
    if choice == '1':
        key = ''
        while not key:
            key = getpass.getpass('OpenRouter API key (input hidden): ').strip()
        model = input(f'Model [{DEFAULT_MODEL}]: ').strip() or DEFAULT_MODEL
        config = {'base_url': backend.OPENROUTER_URL, 'api_key': key, 'model': model}
    else:
        url = input('Server base URL [http://localhost:8000/v1]: ').strip() or 'http://localhost:8000/v1'
        key = getpass.getpass('API key, if the server needs one (Enter for none): ').strip()
        model = input("Model name (Enter to use the server's first model): ").strip()
        config = {'base_url': url}
        if key:
            config['api_key'] = key
        if model:
            config['model'] = model
    save_config(config)
    print(f'\033[32mSaved to {CONFIG} (readable only by you).\033[0m\n')
    return config


def parse_args():
    p = argparse.ArgumentParser(prog='dogma', description='A terminal agent harness for OpenAI-compatible models.')
    p.add_argument('--base-url', help='OpenAI-compatible API base URL (default: saved setup, or OpenRouter)')
    p.add_argument('--openrouter', action='store_true', help='use OpenRouter')
    p.add_argument('--api-key', help='API key (default: saved setup, $OPENROUTER_API_KEY or $DOGMA_API_KEY)')
    p.add_argument('--model', help=f'model name (default: saved setup, else {DEFAULT_MODEL} on OpenRouter, '
                                   "else the server's first model)")
    p.add_argument('--setup', action='store_true', help='enter or change the saved OpenRouter key / server and model')
    p.add_argument('--effort', type=int, default=None, help=f'reasoning effort 0-100 (default {DEFAULT_EFFORT} = high; '
                                                            '0 = thinking off)')
    p.add_argument('--max-context', type=int, default=300_000,
                   help='context size in tokens at which the conversation is compacted automatically (default 300000)')
    p.add_argument('--sandbox', choices=('ask', 'docker', 'local'), default='ask',
                   help='where commands run: ask at startup (default), docker, or local (this folder, no isolation)')
    p.add_argument('--image', default='python:3.12-slim', help='Docker image for --sandbox docker')
    p.add_argument('--workdir', default='.', help='working directory (default: the current folder)')
    p.add_argument('--approval', choices=('on', 'safe', 'off'), help='on (default): ask before every tool call · '
                                                                     'safe: only internet-facing calls · off: never')
    p.add_argument('--subagents', help='subagent limits, e.g. 3,1 (3 at once, each may run 1); 0 = off (default)')
    p.add_argument('--tools-off', action='store_true', help='start with tools denied')
    p.add_argument('--resume', action='store_true', help='continue the saved conversation in this folder')
    p.add_argument('--paused', action='store_true', help='start paused')
    p.add_argument('--no-bar', action='store_true', help='no status bar at the bottom of the terminal')
    a = p.parse_args()
    config = load_config()
    if a.setup or (not config and not a.base_url and not a.openrouter and not os.environ.get('DOGMA_BASE_URL')
                   and not os.environ.get('OPENROUTER_API_KEY')):
        config = setup()
    url = (a.base_url or (backend.OPENROUTER_URL if a.openrouter else None) or os.environ.get('DOGMA_BASE_URL')
           or config.get('base_url') or backend.OPENROUTER_URL).rstrip('/')
    openrouter = 'openrouter.ai' in url
    same = config.get('base_url', '').rstrip('/') == url
    key = (a.api_key or (config.get('api_key') if same else None)
           or os.environ.get('OPENROUTER_API_KEY' if openrouter else 'DOGMA_API_KEY'))
    model = a.model or os.environ.get('DOGMA_MODEL') or (config.get('model') if same else None) or (
        DEFAULT_MODEL if openrouter else None)
    if openrouter and not key:
        raise SystemExit('dogma: OpenRouter needs an API key: run with --setup, set OPENROUTER_API_KEY, or pass --api-key.')
    os.environ['DOGMA_BASE_URL'] = url
    if key:
        os.environ['DOGMA_API_KEY'] = key
    if model:
        os.environ['DOGMA_MODEL'] = model
    os.environ['DOGMA_WORKDIR'] = str(Path(a.workdir).resolve())
    os.environ['DOGMA_MAX_CONTEXT'] = str(a.max_context)
    return a


OPTS = parse_args()
MAX_CONTEXT = OPTS.max_context
COMPACTION_THRESHOLD = MAX_CONTEXT              # autocompact when the prompt reaches this size
PROMPT_LIMIT = MAX_CONTEXT + 100_000            # hard trim of old turns if compaction is not enough
WORKDIR = Path(os.environ['DOGMA_WORKDIR'])
WORKDIR.mkdir(parents=True, exist_ok=True)
STATE = WORKDIR / '.dogma'
STATE.mkdir(parents=True, exist_ok=True)
CHECKPOINT = STATE / 'latest.json'
CHECKPOINT_VERSION = 2
SUMMARY_EFFORT = 40
PREVIEW_LINES = 8
OUTPUT_TAIL = 32_000
PAGE_CHARS = 12_000
TOOLS_BYTES = len(json.dumps(TOOLS).encode())
MALFORMED_RETRY_LIMIT = 3
TOOL_MARKUP_HINTS = ('DSML', '<invoke', '</invoke', 'parameter name=', '<tool_call>', '</tool_call>')
MALFORMED_TOOL_ERROR = (
    '[harness error] Your last message contained tool-call markup that the harness could not parse, '
    'so no tool was run and nothing in that message was executed. Re-issue the tool call through the '
    'tool-calling interface with valid JSON arguments, one call per invocation. If you did not mean to '
    'call a tool, reply in plain text without any tool markup.')
HARNESS_NOTE_PREFIXES = ('[Subagent ', '[Harness settings changed', '[harness error]', '===\nPlease continue')


def model_name():
    return os.environ.get('DOGMA_MODEL') or '?'


def model_short():
    return model_name().rsplit('/', 1)[-1]


# ───────────────────────────── state ─────────────────────────────
class State:
    """Everything needed to resume. Saved as one JSON object after every step."""
    def __init__(self):
        self.version = CHECKPOINT_VERSION
        self.messages = []
        self.transcript = ''
        self.effort = DEFAULT_EFFORT
        self.tools_enabled = True
        self.approval = 'on'
        self.subagent_limits = [0]       # [x, y, ...]: x at once, each may run y, ...; [0] = off
        self.settings_shown = ''         # the settings text the model last saw
        self.held = False                # operator pause: workers (and the container) frozen
        self.pending_generation = False
        self.pending_calls = []
        self.pending_index = 0
        self.reports_delivered = []
        self.checkins_delivered = []
        self.ctx_tokens = 0              # prompt + output tokens of the last generation
        self.ctx_at = 0                  # len(messages) when ctx_tokens was measured
        self.tool_seq = 0
        self.call_numbers = {}           # tool_call_id -> number shown to the operator


class R:
    """Process-only flags."""
    working = False                      # run() is active
    at_prompt = False                    # an input prompt owns the terminal
    report_ready = threading.Event()
    service_ready = False
    forward_error = None
    internet = None
    allow_tools = True
    next_allow_tools = True
    malformed = 0
    activity = None
    activity_start = 0.0
    subagents_active = 0
    turn = None
    draft = ''
    keywatch = None
    soft_pause = False                   # one Esc: pause once the next tool result is recorded


S = State()
CONTINUE = object()


class Abort(Exception):
    """Unwind the current step: steer with a message, or run an action afterwards."""
    def __init__(self, message=None, action=None):
        super().__init__(message or 'aborted')
        self.message, self.action = message, action


class ModelDown(RuntimeError):
    pass


class ReportWake(Exception):
    pass


def save():
    temporary = CHECKPOINT.with_suffix('.tmp')
    temporary.write_text(json.dumps(S.__dict__, ensure_ascii=False))
    os.replace(temporary, CHECKPOINT)


def log_event(kind, **values):
    with open(S.transcript, 'a') as out:
        out.write(json.dumps({'time': time.time(), 'kind': kind, **values}, ensure_ascii=False) + '\n')


def read_transcript():
    try:
        with open(S.transcript) as source:
            for line in source:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue
    except OSError:
        return


def pending_work():
    return S.pending_generation or S.pending_index < len(S.pending_calls)


def subagent_limit():
    return S.subagent_limits[0] if S.subagent_limits != [0] else 0


# ───────────────────────────── terminal output ─────────────────────────────
class LockedOut:
    """stdout shared by the main thread, the status bar and background notices."""
    def __init__(self, stream):
        self.stream, self.lock = stream, threading.RLock()

    def write(self, text):
        with self.lock:
            count = self.stream.write(text)
            self.stream.flush()
            return count

    def flush(self):
        with self.lock:
            self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


OUT = LockedOut(sys.stdout)
sys.stdout = OUT
console = Console(file=OUT, highlight=False)


def say(text='', style=None):
    console.print(text, style=style, markup=False, highlight=False, soft_wrap=True)


def note(text, style='dim'):
    say(f'  {text}', style)


def heading(title, style='cyan'):
    say(f'\n● {title}', style)


@contextmanager
def activity(label):
    """Shown with a spinner and timer in the status bar."""
    previous = R.activity, R.activity_start
    R.activity, R.activity_start = label, time.monotonic()
    try:
        yield
    finally:
        R.activity, R.activity_start = previous


def internet_label():
    if backend.sandbox() != 'docker':
        return 'host'
    return {True: 'on', False: 'off', None: '?'}[R.internet]


def sandbox_label():
    return 'docker' if backend.sandbox() == 'docker' else 'local'


def limits_label():
    return '[' + ','.join(map(str, S.subagent_limits)) + ']'


def context_label():
    if not S.ctx_tokens:
        return '—'
    return f'{S.ctx_tokens / 1000:,.0f}k ({100 * S.ctx_tokens / MAX_CONTEXT:.0f}%)'


def state_label():
    if S.held:
        return 'paused', '1;33'
    if R.working and R.soft_pause:
        return 'pausing after next tool output (Esc again: now)', '1;33'
    if R.working:
        return 'running', '1;32'
    if pending_work():
        return 'paused', '1;33'
    return 'idle', '2'


class StatusBar:
    """The bottom terminal row shows live status; output scrolls in the rows above it."""
    FRAMES = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'

    def __init__(self):
        self.enabled = OUT.isatty() and not OPTS.no_bar
        self.rows = self.cols = 0
        self.shown, self.drawn_at, self.resized = None, 0.0, False

    def start(self):
        if not self.enabled or not self.setup(first=True):
            self.enabled = False
            return
        # No SIGWINCH handler: replacing readline's own handler leaves it wrapping input at the old width (typed
        # text then overwrites itself after a resize). The loop below polls the size instead.
        threading.Thread(target=self.loop, daemon=True).start()

    def setup(self, first=False):
        cols, rows = shutil.get_terminal_size()
        if rows < 6:
            return False
        old = '' if first or not self.rows else f'\0337\033[{self.rows};1H\033[2K\0338'
        self.cols, self.rows, self.resized, self.shown = cols, rows, False, None
        # Make room on the last row, then confine scrolling to the rows above it.
        OUT.write(old + ('\n\033[1A' if first else '') + f'\0337\033[1;{rows - 1}r\0338')
        return True

    def text(self):
        state, code = state_label()
        parts = [f'\033[{code}m{state}\033[22;39m']
        if R.activity and not S.held:
            frame = self.FRAMES[int(time.monotonic() * 8) % len(self.FRAMES)]
            parts.append(f'\033[36m{frame} {R.activity} {time.monotonic() - R.activity_start:.0f}s\033[39m')
        parts += [model_short(), f'effort {effort_label()}', f'ctx {context_label()}', f'approval {S.approval}',
                  f'{sandbox_label()}', f'subagents {limits_label()}'
                  + (f' ({R.subagents_active} running)' if R.subagents_active else ''),
                  f'#{S.tool_seq} tools']
        if R.report_ready.is_set():
            parts.append('\033[35mreport waiting\033[39m')
        plain = re.sub(r'\033\[[0-9;]*m', '', ' · '.join(parts))
        line = ' ' + ' · '.join(parts)
        pad = max(0, self.cols - len(plain) - 1)
        if len(plain) + 1 > self.cols:  # too narrow: drop styling and truncate
            line, pad = (' ' + plain)[:self.cols - 1], 0
        return f'\033[48;5;236m\033[37m{line}{" " * pad}\033[0m'

    def loop(self):
        while True:
            time.sleep(0.25)
            try:
                resized = self.resized or tuple(shutil.get_terminal_size()) != (self.cols, self.rows)
                if resized and not self.setup():
                    continue
                text = self.text()
                stale = time.monotonic() - self.drawn_at > 2 and not R.at_prompt
                if text != self.shown or stale:
                    OUT.write(f'\0337\033[{self.rows};1H\033[2K{text}\0338')
                    self.shown, self.drawn_at = text, time.monotonic()
            except Exception:
                pass

    def stop(self):
        if self.enabled and self.rows:
            OUT.write(f'\0337\033[r\033[{self.rows};1H\033[2K\0338')


BAR = StatusBar()


def status_line():
    state, code = state_label()
    say(f'  \033[{code}m{state}\033[0m · effort {effort_label()} · tools {"on" if S.tools_enabled else "off"} · '
        f'approval {S.approval} · {sandbox_label()} · internet {internet_label()} · subagents {limits_label()} · '
        f'ctx {context_label()}')


def banner(clear=False):
    if clear:
        OUT.write('\033[2J\033[H')
        BAR.shown = None
    where = 'Docker container (/work)' if backend.sandbox() == 'docker' else str(WORKDIR)
    console.print(Text.assemble(('\n◆ dogma ', 'bold cyan'), (f'{model_name()} · {backend.base_url()} · tools in {where}', 'dim')))
    status_line()
    note(f'Model {"online" if R.service_ready else "unavailable"} · Esc pauses after next tool output · Esc Esc pauses now · '
         '/summarize · /help')
    if pending_work():
        note('A saved turn is pending: press Enter to continue it, or type a message.', 'yellow')
    say()


class LeftHeading(Heading):
    """Markdown headings left-aligned and unboxed, so they read like the rest of the output."""
    def __rich_console__(self, console, options):
        self.text.justify = 'left'
        self.text.stylize('bold underline' if self.tag == 'h1' else 'bold')
        yield self.text


Markdown.elements['heading_open'] = LeftHeading


class AnswerView:
    """Streams the answer: finished Markdown blocks print once; the open block is shown live."""
    def __init__(self):
        self.buffer, self.live, self.refreshed = '', None, 0.0

    def feed(self, text):
        self.buffer += text
        while (cut := self._block_end()) is not None:
            self._commit(self.buffer[:cut])
            self.buffer = self.buffer[cut:]
        self._split_if_tall()
        if time.monotonic() - self.refreshed > 0.08:
            self._refresh()

    def _scan(self, text):
        """Yield (end offset, stripped line, fence state after the line) for complete lines."""
        fence, offset = None, 0
        for line in text.splitlines(keepends=True):
            if not line.endswith('\n'):
                return
            offset += len(line)
            stripped = line.strip()
            if fence and stripped.startswith(fence.strip()[:3]):
                fence = None
                yield offset, stripped, None, True
                continue
            if not fence and stripped.startswith(('```', '~~~')):
                fence = line
            yield offset, stripped, fence, False

    def _block_end(self):
        for offset, stripped, fence, closed in self._scan(self.buffer):
            if closed or (not fence and not stripped):
                return offset
        return None

    def _split_if_tall(self):
        limit = max(6, shutil.get_terminal_size().lines - 8)
        if self.buffer.count('\n') < limit:
            return
        cut, fence = 0, None
        for offset, _, fence_after, _ in self._scan(self.buffer):
            cut, fence = offset, fence_after
        if not cut:
            return
        head, rest = self.buffer[:cut], self.buffer[cut:]
        if fence:  # close the code block here and reopen it for the rest
            head, rest = head + fence.strip()[:3] + '\n', fence + rest
        self._commit(head)
        self.buffer = rest

    def _refresh(self):
        self.refreshed = time.monotonic()
        if not self.buffer.strip():
            return
        if self.live is None:
            self.live = Live(console=console, auto_refresh=False, transient=True,
                             redirect_stdout=False, redirect_stderr=False, vertical_overflow='visible')
            self.live.start()
        self.live.update(Markdown(self.buffer), refresh=True)

    def _commit(self, block):
        self.suspend()
        if block.strip():
            console.print(Markdown(block))
            if not block.lstrip().startswith(('```', '~~~')):
                console.print()

    def suspend(self):
        if self.live is not None:
            self.live.stop()
            self.live = None

    def finish(self):
        self._commit(self.buffer)
        self.buffer = ''


class OutputPreview:
    """Shows the first lines of tool output as they arrive and its last lines at the end."""
    def __init__(self, number):
        self.number, self.partial, self.total, self.shown = number, '', 0, 0
        self.last = deque(maxlen=3)
        self.decoder = codecs.getincrementaldecoder('utf-8')('replace')

    def _line(self, line):
        width = max(20, shutil.get_terminal_size().columns - 6)
        line = line.replace('\t', '    ')
        say('  │ ' + (line if len(line) <= width else line[:width - 1] + '…'), 'dim')

    def _add(self, line):
        self.total += 1
        self.last.append(line)
        if self.shown < PREVIEW_LINES:
            self._line(line)
            self.shown += 1

    def feed(self, chunk):
        lines = (self.partial + self.decoder.decode(chunk)).split('\n')
        self.partial = lines.pop()
        for line in lines:
            self._add(line)

    def finish(self):
        self.partial += self.decoder.decode(b'', final=True)
        if self.partial:
            self._add(self.partial)
        remaining = self.total - self.shown
        if remaining > 3:
            note(f'│ … {remaining - 3} more lines · /show {self.number}')
        for line in list(self.last)[-min(remaining, 3):] if remaining > 0 else []:
            self._line(line)


# ───────────────────────────── model service ─────────────────────────────
def api(path, payload=None, timeout=60):
    return backend.request(path, payload, timeout)


def refresh_service_status():
    try:
        if not os.environ.get('DOGMA_MODEL'):
            models = api('/models', timeout=10).get('data') or []
            if not models:
                raise RuntimeError('the server lists no models')
            os.environ['DOGMA_MODEL'] = models[0]['id']
        elif not backend.is_openrouter():
            api('/models', timeout=10)
        else:
            api('/key', timeout=10)          # OpenRouter: checks the key
        R.service_ready, R.forward_error = True, None
    except (OSError, http.client.HTTPException, RuntimeError, ValueError) as exc:
        R.service_ready, R.forward_error = False, str(exc)[:300]
    return R.service_ready


def ensure_online():
    if R.service_ready:
        return True
    with activity('Connecting'):
        if refresh_service_status():
            return True
    note(f'Model unavailable ({R.forward_error or "health check failed"}). Your input is saved; '
         'use /reconnect, then Enter.', 'red')
    return False


def effort_label():
    return f'{S.effort} ({backend.effort_level(S.effort)})'


def token_count(conversation):
    """Prompt size: the last real usage report plus an estimate for the messages added since."""
    if conversation is S.messages and S.ctx_tokens and S.ctx_at <= len(conversation):
        return S.ctx_tokens + backend.estimate_tokens(conversation[S.ctx_at:])
    return backend.estimate_tokens(conversation, TOOLS)


def generate(messages, *, tools=None, effort=None, show=True, pausable=False, label='Thinking'):
    """Stream one completion and return {'message', 'usage', 'seconds', 'ttft', 'finish'}.

    show=False keeps the output off screen. pausable=True lets an operator pause hold the
    stream in place (hold()); otherwise Ctrl-C cancels it."""
    effort = S.effort if effort is None else effort
    payload = {'model': model_name(), 'messages': backend.outgoing(messages), **backend.effort_fields(effort),
               'stream': True, 'stream_options': {'include_usage': True}}
    if tools:
        payload.update(tools=tools, tool_choice='auto')
    holder = {}
    lines, done, stop, failure = queue.Queue(maxsize=4096), threading.Event(), threading.Event(), []

    def reader():
        try:
            holder['conn'], response = backend.open_stream(payload)
            if response.status != 200:
                raise RuntimeError(f'HTTP {response.status}: ' + response.read(4000).decode(errors='replace'))
            for line in response:
                while not stop.is_set():
                    try:
                        lines.put(line, timeout=0.1)
                        break
                    except queue.Full:
                        pass
                if stop.is_set():
                    return
        except BaseException as exc:
            failure.append(exc)
        finally:
            done.set()

    content = reasoning = ''
    calls, usage, finish, phase, complete, first = {}, None, None, None, False, None
    view = AnswerView() if show else None
    start, held_for = time.monotonic(), 0.0
    threading.Thread(target=reader, daemon=True).start()
    try:
        with activity(label):
            while True:
                if pausable and S.held:
                    if view:
                        view.suspend()
                    paused_at = time.monotonic()
                    hold()
                    held_for += time.monotonic() - paused_at
                try:
                    line = lines.get(timeout=0.1)
                except queue.Empty:
                    if done.is_set() and lines.empty():
                        break
                    continue
                if not line.startswith(b'data: '):
                    continue
                raw = line[6:].strip()
                if raw == b'[DONE]':
                    complete = True
                    break
                event = json.loads(raw)
                if event.get('error'):
                    raise RuntimeError(str(event['error']))
                usage = event.get('usage') or usage
                for choice in event.get('choices', []):
                    delta = choice.get('delta', {})
                    thought = delta.get('reasoning_content') or delta.get('reasoning') or ''
                    answer = delta.get('content') or ''
                    if first is None and (thought or answer or delta.get('tool_calls')):
                        first = time.monotonic() - start - held_for
                        R.activity = 'Generating'
                    if thought:
                        reasoning += thought
                        if show:
                            if phase != 'thinking':
                                heading('Thinking', 'dim')
                                phase = 'thinking'
                            OUT.write(f'\033[2m{thought}\033[0m')
                    if answer:
                        content += answer
                        if show:
                            if phase != 'answer':
                                heading(model_short(), 'bold green')
                                phase = 'answer'
                            view.feed(answer)
                    for fragment in delta.get('tool_calls', []):
                        call = calls.setdefault(fragment.get('index', 0),
                                                {'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}})
                        call['id'] = fragment.get('id') or call['id']
                        function = fragment.get('function', {})
                        call['function']['name'] += function.get('name') or ''
                        call['function']['arguments'] += function.get('arguments') or ''
                    finish = choice.get('finish_reason') or finish
        if failure:
            raise failure[0]
        if not complete:
            raise ModelDown('The model connection ended before the response completed.')
    except BaseException as exc:
        log_event('interrupted_response', content=content, reasoning=reasoning,
                  error_type=type(exc).__name__, error=str(exc), discarded_tool_calls=len(calls))
        if isinstance(exc, (OSError, http.client.HTTPException)):
            raise ModelDown(f'The model connection was interrupted ({exc}).') from exc
        raise
    finally:
        stop.set()
        if view:
            view.finish()
        conn = holder.get('conn')
        if conn is not None and not done.is_set() and conn.sock is not None:
            try:
                conn.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if conn is not None:
            conn.close()
        OUT.write('\033[0m')
    message = {'role': 'assistant', 'content': content or None}
    if reasoning:
        message['reasoning_content'] = reasoning
    if calls:
        message['tool_calls'] = [calls[index] for index in sorted(calls)]
        for call in message['tool_calls']:
            call['id'] = call['id'] or f'call_{uuid.uuid4().hex[:12]}'
    seconds = time.monotonic() - start - held_for
    if show:
        stats = [f'{seconds:.1f}s']
        if first is not None:
            stats.append(f'first token {first:.2f}s')
        if usage:
            stats.append(f'{usage.get("completion_tokens") or 0:,} tokens · '
                         f'{(usage.get("completion_tokens") or 0) / max(seconds, 1e-6):.0f} tok/s')
        if phase == 'thinking':
            say()
        note(' · '.join(stats))
        if finish == 'length':
            note('Generation reached a model or server limit. Ask to continue if needed.', 'yellow')
    return {'message': message, 'usage': usage, 'seconds': seconds, 'ttft': first, 'finish': finish}


# ───────────────────────────── context ─────────────────────────────
def system_message():
    return {'role': 'system', 'content': SYSTEM}


def settings_text():
    """Current operator settings, phrased for the model."""
    approval = {
        'on': 'ON. The operator reviews and approves every tool call before it runs; a call may be denied.',
        'safe': 'SAFE. Tool calls that reach the internet (page reads and network commands) wait for operator approval; other calls run immediately.',
        'off': 'OFF. Tool calls run immediately without operator review.',
    }[S.approval]
    subagent_line = subagents.describe_limits(S.subagent_limits) if S.tools_enabled else 'unavailable while tools are off.'
    return ('Current harness settings (set by the operator; you cannot change them):\n'
            f'- Tools: {"on" if S.tools_enabled else "off"}\n'
            f'- Commands: {where_text()}\n'
            f'- Approval: {approval}\n'
            f'- Subagents: {subagent_line}\n')


def where_text():
    if backend.sandbox() == 'docker':
        net = {True: 'internet ON', False: 'internet OFF', None: 'internet unknown'}[R.internet]
        return (f'run as root in a Docker container, working directory /work (the operator\'s folder); {net}.')
    return (f'run directly on the operator\'s machine as the operator, working directory {WORKDIR}; there is no '
            'sandbox, so be careful with anything destructive.')


def settings_message():
    S.settings_shown = settings_text()
    return {'role': 'system', 'content': S.settings_shown}


def flush_settings_note():
    """Tell the model about changed settings at its next generation (never mid tool sequence)."""
    text = settings_text()
    if text != S.settings_shown:
        add_message('[Harness settings changed by the operator]\n' + text, 'settings_note')
        S.settings_shown = text


def add_message(content, kind='user'):
    message = {'role': 'user', 'content': content}
    S.messages.append(message)
    log_event(kind, message=message)


def is_harness_note(content):
    return isinstance(content, str) and content.startswith(HARNESS_NOTE_PREFIXES)


def message_bytes(messages):
    return sum(len(json.dumps(message, ensure_ascii=False).encode()) for message in messages)


def context_estimate():
    """Upper bound on prompt tokens without a server round trip (a token is at least a byte)."""
    if not S.ctx_tokens or S.ctx_at > len(S.messages):
        return message_bytes(S.messages) + TOOLS_BYTES + 32_768
    new = S.messages[S.ctx_at:]
    return S.ctx_tokens + message_bytes(new) + 128 * len(new)


def trim_to_limit(conversation, count):
    """Drop the oldest whole turns (after system + settings) until the prompt fits."""
    removed = 0
    while count > PROMPT_LIMIT:
        turns = [i for i, message in enumerate(conversation) if message['role'] == 'user' and i >= 2]
        if len(turns) < 2:
            raise ValueError(f'This prompt needs {count:,} tokens; the limit is {PROMPT_LIMIT:,}. '
                             'Shorten or split the last message.')
        cut = turns[max(1, len(turns) // 3)]
        removed += cut - 2
        del conversation[2:cut]
        count = token_count(conversation)
    return count, removed


def fit_context():
    if context_estimate() < COMPACTION_THRESHOLD:
        return
    with activity('Counting tokens'):
        count = token_count(S.messages)
    if count >= COMPACTION_THRESHOLD and len(S.messages) > 3:
        compact('automatic')
        count = token_count(S.messages)
    count, removed = trim_to_limit(S.messages, count)
    if removed:
        log_event('context_trim', removed=removed)
        note(f'Context: removed {removed} old messages; the transcript keeps everything.', 'yellow')
    S.ctx_tokens, S.ctx_at = count, len(S.messages)


def compact(trigger):
    """Have the model write a continuation document, then restart the context from it."""
    if not ensure_online():
        raise ModelDown('The model is unavailable; compaction was not started.')
    last_user = next((m['content'] for m in reversed(S.messages)
                      if m['role'] == 'user' and not is_harness_note(m['content'])), '')
    conversation = list(S.messages) + [
        {'role': 'tool', 'tool_call_id': call['id'],
         'content': json.dumps({'error': 'Cancelled for compaction. No action was taken.'})}
        for call in S.pending_calls[S.pending_index:]]
    conversation.append({'role': 'user', 'content': COMPACTION_INSTRUCTION})
    with activity('Counting tokens'):
        trim_to_limit(conversation, token_count(conversation))
    heading('Compacting context', 'bold cyan')
    # Same tools as the agent's requests, so the server can reuse the cached prefix.
    result = generate(conversation, tools=TOOLS, pausable=trigger == 'automatic', label='Compacting')
    document = result['message'].get('content') or ''
    if not document.strip() or result['message'].get('tool_calls'):
        raise RuntimeError('Compaction did not return a plain document; the context was kept.')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    path = STATE / f'compaction-{stamp}.md'
    path.write_text(document.rstrip() + '\n')
    previous = len(S.messages)
    cancel_pending('context compacted', append=False)
    S.messages = [system_message(), settings_message(), {'role': 'user', 'content': (
        f'===\nPlease continue on the task.\n\nLAST USER MESSAGE: {last_user}\n\n'
        f'COMPACTION DOCUMENT: {document}\n===')}]
    S.pending_generation, S.ctx_tokens, S.ctx_at = True, 0, 0
    if trigger == 'manual':
        S.held = True
    save()
    log_event('context_compacted', trigger=trigger, previous_messages=previous, document_path=str(path))
    note(f'Context compacted from {previous} messages. Document: {path}')


def cancel_pending(reason, append=True):
    for call in S.pending_calls[S.pending_index:]:
        detail = ('A worker may have started; check /subagents.' if call['function']['name'] == 'subagent'
                  else 'No action was taken.')
        log_event('tool_cancelled', call_id=call['id'], reason=reason)
        if append:
            S.messages.append({'role': 'tool', 'tool_call_id': call['id'],
                               'content': json.dumps({'error': f'Tool call cancelled: {reason}. {detail}'})})
    S.pending_calls, S.pending_index = [], 0


def fresh_conversation():
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    S.transcript = str(STATE / f'{stamp}.jsonl')
    S.messages = [system_message(), settings_message()]
    S.pending_generation, S.pending_calls, S.pending_index = False, [], 0
    S.ctx_tokens = S.ctx_at = S.tool_seq = 0
    S.call_numbers = {}


def restore():
    if not CHECKPOINT.exists():
        raise SystemExit('No saved conversation to resume.')
    data = json.loads(CHECKPOINT.read_text())
    if data.get('version') != CHECKPOINT_VERSION:
        raise SystemExit(f'{CHECKPOINT} was written by an older harness and cannot be resumed. '
                         'Start without --resume for a fresh conversation.')
    S.__dict__.update(data)
    S.messages[0] = system_message()
    S.transcript = str(STATE / Path(S.transcript).name)
    log_event('restored', messages=len(S.messages))
    return len(S.messages)


# ───────────────────────────── tools ─────────────────────────────
def refresh_internet_state():
    if backend.sandbox() != 'docker':
        R.internet = True
        return
    try:
        result = backend.docker('inspect', '-f', '{{json .NetworkSettings.Networks}}', os.environ['DOGMA_CONTAINER'])
        R.internet = bool(json.loads(result.stdout or '{}')) if result.returncode == 0 else R.internet
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass


def shell(args, number):
    command = args['command']
    timeout = max(1, min(600, int(args.get('timeout_seconds', 30))))
    process = subprocess.Popen(backend.shell_argv(command, timeout), cwd=WORKDIR, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    preview, output = OutputPreview(number), bytearray()
    timed_out = interrupted = False
    start = time.monotonic()
    selector = select.poll()
    selector.register(process.stdout, select.POLLIN)
    try:
        while True:
            if S.held:
                interrupted = True
                break
            if time.monotonic() - start > timeout + 12:
                timed_out = True
                break
            if selector.poll(100):
                chunk = os.read(process.stdout.fileno(), 65536)
                if not chunk:
                    break
                output.extend(chunk)
                del output[:-OUTPUT_TAIL]
                preview.feed(chunk)
            elif process.poll() is not None:
                break
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        process.stdout.close()
        preview.finish()
    result = {'exit_code': process.returncode, 'timed_out': timed_out or process.returncode == 124,
              'output_tail': output.decode(errors='replace')}
    if interrupted:
        result['error'] = 'Command interrupted by pause. It may have made partial changes.'
    return result


def html_to_text(raw):
    raw = re.sub(r'(?is)<(script|style|noscript|svg|head)\b.*?</\1>', ' ', raw)
    raw = re.sub(r'(?i)<br\s*/?>|</(p|div|li|h[1-6]|tr|section|article)>', '\n', raw)
    raw = re.sub(r'(?s)<[^>]+>', ' ', raw)
    text = re.sub(r'[ \t\r\f\v]+', ' ', html.unescape(raw))
    return re.sub(r'\n\s*\n+', '\n\n', text).strip()


def read_page(args, number):
    url = args.get('url', '')
    if not isinstance(url, str) or len(url) > 4096 or not re.match(r'(?i)^https?://[^\s/]+', url):
        raise ValueError('Use a full http:// or https:// URL.')
    request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (dogma)',
                                                   'Accept': 'text/html,text/plain,application/json;q=0.9,*/*;q=0.5'})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            kind = response.headers.get_content_type()
            body = response.read(3_000_000)
            charset = response.headers.get_content_charset() or 'utf-8'
            status, final = response.status, response.geturl()
    except urllib.error.HTTPError as exc:
        return {'exit_code': 1, 'output_tail': f'HTTP {exc.code} {exc.reason} {url}'}
    if not (kind.startswith('text/') or kind in ('application/json', 'application/xml', 'application/xhtml+xml')):
        return {'exit_code': 0, 'output_tail': f'HTTP {status} {final}\n[{kind}: not a text page; download it with '
                                                f'the shell tool instead]'}
    text = body.decode(charset, errors='replace')
    if 'html' in kind:
        text = html_to_text(text)
    excerpt = text[:PAGE_CHARS] + ('\n[… page truncated …]' if len(text) > PAGE_CHARS else '')
    preview = OutputPreview(number)
    preview.feed(f'HTTP {status} {final} · {len(text):,} characters\n'.encode())
    preview.finish()
    return {'exit_code': 0, 'output_tail': f'HTTP {status} {final}\n{excerpt}'}


NETWORK_TOOLS = {
    'curl', 'wget', 'aria2c', 'axel', 'ssh', 'scp', 'sftp', 'rsync', 'ftp', 'lftp', 'telnet', 'nc', 'ncat',
    'netcat', 'socat', 'nmap', 'ping', 'ping6', 'traceroute', 'mtr', 'dig', 'nslookup', 'host', 'whois',
    'gh', 'hf', 'huggingface-cli', 'aws', 'gcloud', 'gsutil', 'az', 'rclone', 's3cmd', 'kubectl', 'helm',
    'lynx', 'w3m', 'links', 'httpie', 'http', 'https', 'xh', 'mosh', 'eval',
}
NETWORK_VERB_TOOLS = {  # only network when paired with a fetching verb
    'git': {'clone', 'fetch', 'pull', 'push', 'remote', 'submodule', 'ls-remote', 'lfs'},
    'pip': {'install', 'download', 'wheel'}, 'pip3': {'install', 'download', 'wheel'},
    'uv': {'pip', 'add', 'sync', 'tool', 'python', 'run'}, 'npm': {'install', 'i', 'add', 'update', 'ci', 'publish'},
    'pnpm': {'install', 'i', 'add', 'update'}, 'yarn': {'install', 'add', 'upgrade'},
    'apt': {'install', 'update', 'upgrade', 'download'}, 'apt-get': {'install', 'update', 'upgrade', 'download'},
    'dnf': {'install', 'update', 'upgrade', 'download'}, 'yum': {'install', 'update', 'upgrade', 'download'},
    'conda': {'install', 'create', 'update'}, 'mamba': {'install', 'create', 'update'},
    'cargo': {'install', 'add', 'update', 'fetch', 'publish'}, 'gem': {'install', 'update'},
    'go': {'get', 'install', 'mod'}, 'docker': {'pull', 'push', 'login', 'build'},
    'brew': {'install', 'update', 'upgrade'}, 'snap': {'install', 'refresh'},
}
NETWORK_CODE = re.compile(r'urllib|urlopen|requests\.|httpx|aiohttp|http\.client|socket|ftplib|smtplib|'
                          r'paramiko|websocket|/dev/(?:tcp|udp)/|https?://|ftp://|wss?://|\|\s*(?:ba)?sh\b',
                          re.IGNORECASE)


def command_uses_network(command):
    """Over-inclusive guess (a false positive only asks). Not a sandbox: obfuscation defeats it."""
    if not isinstance(command, str):
        return True
    if NETWORK_CODE.search(command):
        return True
    words = [w.rsplit('/', 1)[-1] for w in re.findall(r'[A-Za-z0-9_./:@+-]+', command)]
    for index, word in enumerate(words):
        verbs = NETWORK_VERB_TOOLS.get(word)
        if word in NETWORK_TOOLS or (verbs and any(later in verbs for later in words[index + 1:index + 4])):
            return True
    return False


def needs_approval(call):
    if S.approval != 'safe':
        return S.approval == 'on'
    name = call['function']['name']
    if name == 'read_page':
        return True
    if name == 'shell':
        try:
            return command_uses_network(json.loads(call['function']['arguments']).get('command'))
        except (ValueError, TypeError, AttributeError):
            return True
    return False


def call_args(call):
    try:
        args = json.loads(call['function']['arguments'] or '{}')
        return args if isinstance(args, dict) else {}
    except ValueError:
        return {}


def call_text(call):
    """Human-readable form of a call: the command, the URL, or the JSON arguments."""
    args, name = call_args(call), call['function']['name']
    if name == 'shell' and 'command' in args:
        return str(args['command'])
    if name == 'read_page' and 'url' in args:
        return str(args['url'])
    return json.dumps(args, ensure_ascii=False) if args else call['function']['arguments']


def show_call(number, call):
    name = call['function']['name']
    text = ''.join(c if c.isprintable() or c == '\n' else ascii(c)[1:-1] for c in call_text(call))
    lines = text.splitlines() or ['']
    width = max(20, shutil.get_terminal_size().columns - 8)
    first = lines[0] if len(lines[0]) <= width else lines[0][:width - 1] + '…'
    marker = {'shell': '$', 'read_page': '→'}.get(name, '')
    console.print(Text.assemble(('\n● ', 'yellow'), (f'#{number} ', 'bold yellow'), (f'{name} ', 'yellow'),
                                (f'{marker} {first}'.strip(), 'bold')))
    if len(lines) > 1:
        note(f'  … {len(lines) - 1} more lines · /show {number}')


def execute(call, number):
    name, args = call['function']['name'], call_args(call)
    try:
        if name == 'shell':
            return shell(args, number)
        if name == 'read_page':
            return read_page(args, number)
        if name == 'subagent':
            return spawn_subagent(args)
        if name == 'subagent_checkin':
            return subagents.request_checkin(STATE, args['id'], args['message'])
        if name == 'subagent_kill':
            if subagents.split_id(args['id'])[1]:
                return {'error': 'You can only stop your own subagents; that ID belongs to one of their '
                                 'subagents. Stop its parent instead (stopping is recursive).'}
            return subagents.request_kill(STATE, args['id'], args.get('reason', ''), 'main agent')
        return {'error': f'Unknown tool: {name}'}
    except Abort:
        raise
    except Exception as exc:
        return {'error': str(exc) or type(exc).__name__}


def approve(call):
    """Ask the operator. True, False, or None when they paused instead."""
    while needs_approval(call):
        with R.keywatch.released():
            answer = approval_key()
        if S.held or answer == 'p':
            S.held = True
            return None
        if answer in ('y', 'n'):
            log_event('tool_approval', call_id=call['id'], decision='approved' if answer == 'y' else 'denied')
            return answer == 'y'
        if answer.startswith('/'):
            result = safe_handle(answer)
            if isinstance(result, str):
                raise Abort(message=result)
    return True


def approval_key():
    """y, n, p, or a typed /command. Escape and Ctrl-C pause."""
    label = '\033[33m  Approve? [y]es · [n]o · [p]ause · /command › \033[0m'
    fd = sys.stdin.fileno()
    if not os.isatty(fd):
        return input(label).strip().lower()
    saved = termios.tcgetattr(fd)
    OUT.write(label)
    R.at_prompt = True
    try:
        tty.setraw(fd, termios.TCSANOW)
        typed = ''
        while True:
            key = os.read(fd, 1)
            if not key:
                raise EOFError
            if key in (b'\x1b', b'\x03'):
                OUT.write('pause\r\n')
                return 'p'
            if key == b'/' or typed:
                if key in (b'\n', b'\r'):
                    OUT.write('\r\n')
                    return typed.strip()
                if key in (b'\x08', b'\x7f'):
                    typed = typed[:-1]
                    OUT.write('\b \b')
                elif b' ' <= key <= b'~' and len(typed) < 200:
                    typed += key.decode()
                    OUT.write(key.decode())
                continue
            if key.lower() in (b'y', b'n', b'p'):
                answer = key.decode().lower()
                OUT.write({'y': 'yes', 'n': 'no', 'p': 'pause'}[answer] + '\r\n')
                return answer
    finally:
        R.at_prompt = False
        termios.tcsetattr(fd, termios.TCSANOW, saved)


def record_result(call, number, result, seconds):
    log_event('tool', n=number, call=call, result=result, seconds=seconds)
    S.messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps(result)})
    code = result.get('exit_code')
    failed = bool(result.get('error')) or (code not in (None, 0))
    if R.turn:
        R.turn['tools'] += 1
        R.turn['failed'] += failed
    if result.get('timed_out'):
        status, style = 'timed out', 'red'
    elif result.get('error'):
        status, style = str(result['error'])[:200], 'red' if 'denied' not in result['error'] else 'yellow'
    else:
        status, style = (f'exit {code}' if code is not None else 'done'), ('red' if failed else 'green')
    note(f'{"✗" if failed else "✓"} {status} · {seconds:.1f}s', style)


def run_next_call():
    call = S.pending_calls[S.pending_index]
    number = S.call_numbers.get(call['id'], 0)
    show_call(number, call)
    started = time.monotonic()
    if not (R.allow_tools and S.tools_enabled):
        result = {'error': 'Tools are switched off by the operator. No action was taken.'}
    else:
        decision = approve(call)
        if decision is None:
            return  # paused at the approval prompt; the call stays pending
        started = time.monotonic()
        result = execute(call, number) if decision else {
            'error': 'Tool call denied by the operator. No action was taken.'}
    record_result(call, number, result, time.monotonic() - started)
    S.pending_index += 1
    if S.pending_index >= len(S.pending_calls):
        S.pending_calls, S.pending_index, S.pending_generation = [], 0, True
    pause_at_boundary()


def pause_at_boundary():
    """A queued (single-Esc) pause takes effect here, between a tool result and the next step,
    so the tokens the agent sees are exactly what they would have been without the pause."""
    if R.soft_pause:
        R.soft_pause = False
        S.held = True


def pause_now():
    R.soft_pause = False
    S.held = True


# ───────────────────────────── subagents ─────────────────────────────
def spawn_subagent(args):
    """Wait for the worker's acknowledgement, then let the main agent continue."""
    started = subagents.start(STATE, args, limit=subagent_limit(),
                              options={'where': 'Commands ' + where_text(), 'limits': S.subagent_limits[1:]})
    if started.get('error'):
        return started
    job_id = started['id']
    note(f'Subagent {job_id} · awaiting acknowledgement', 'cyan')
    try:
        with activity('Awaiting subagent'):
            while True:
                if S.held:
                    hold()
                item = subagents.get(STATE, job_id)
                if item and item.get('accepted'):
                    note(f'Accepted · log {item["log"]} · report delivered when ready', 'cyan')
                    return {'id': job_id, 'status': 'accepted',
                            'report_delivery': 'automatically at the next safe boundary',
                            'effort': 40, 'warning_context': int(MAX_CONTEXT * 0.75),
                            'max_work_context': MAX_CONTEXT, 'report_output_budget': 4_000}
                if item and item.get('state') in subagents.TERMINAL:
                    return {'id': job_id, 'error': item.get('report') or
                            f'Subagent ended with state {item["state"]} before accepting.'}
                time.sleep(0.25)
    except Abort:
        subagents.stop(STATE, job_id, 'Spawn cancelled before acknowledgement.')
        raise


def watch_subagents():
    """Notice finished workers and check-in replies; wake the idle prompt for them."""
    while True:
        active = 0
        if not R.report_ready.is_set():
            try:
                for _, item in subagents.manifests(STATE):
                    if item['id'] in S.reports_delivered:
                        continue
                    if item.get('state') in subagents.TERMINAL:
                        finished = True
                    else:
                        active += 1
                        remote = subagents.status_of(item) or {}
                        checkin = remote.get('checkin_response') or {}
                        if checkin.get('id') and checkin['id'] not in S.checkins_delivered:
                            finished = True
                        else:
                            finished = remote.get('state') in subagents.TERMINAL or not subagents.run_alive(item)
                        # A killed worker that never reports is hard-stopped after 5 minutes.
                        if (not finished and item.get('kill_requested_at') and not S.held
                                and time.time() - item['kill_requested_at'] > 300):
                            subagents.stop(STATE, item['id'], 'Killed; the worker did not report within 5 minutes.')
                            finished = True
                    if finished:
                        R.report_ready.set()
                        if R.at_prompt and not R.working and not S.held:
                            os.kill(os.getpid(), signal.SIGUSR1)
                        break
                R.subagents_active = active
            except (OSError, ValueError, KeyError):
                pass
        time.sleep(1 if active else 2)


PAUSE_LOCK = threading.Lock()
pause_applied = [None]


def sync_pause():
    """Freeze or thaw the container (Docker mode) and all workers to match S.held. Also runs in the background."""
    with PAUSE_LOCK:
        target = (S.held, tuple(sorted(item['id'] for _, item in subagents.manifests(STATE)
                                       if item.get('state') not in subagents.TERMINAL)))
        if pause_applied[0] == target:
            return
        subagents.set_sandbox_paused(S.held)
        failures = [(job_id, error) for job_id, code, error in subagents.set_paused(STATE, S.held) if code]
        if failures:
            raise OSError(f'Subagent pause sync failed: {failures}')
        pause_applied[0] = target


def pause_sync_loop():
    last_error = None
    while True:
        try:
            sync_pause()
            last_error = None
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            if str(exc) != last_error:
                note(f'[{exc}]', 'red')
            last_error = str(exc)
            time.sleep(1)
        time.sleep(0.2)


def deliver_reports():
    """Add finished reports and check-in replies to the context; return how many."""
    if not R.report_ready.is_set():
        return 0
    R.report_ready.clear()
    delivered = 0
    for item in subagents.poll_jobs(STATE):
        checkin = item.get('checkin_response') or {}
        if checkin.get('id') and checkin['id'] not in S.checkins_delivered:
            response = checkin.get('response') or 'No check-in response.'
            add_message(f'[Subagent {item["id"]} check-in response]\n{response}\n[End check-in]', 'subagent_checkin')
            S.checkins_delivered.append(checkin['id'])
            item['delivered_checkin_id'] = checkin['id']
            subagents.atomic_json(subagents.local_root(STATE) / f'{item["id"]}.json', item)
            delivered += 1
            note(f'Subagent {item["id"]} check-in received.', 'cyan')
        if item.get('state') not in subagents.TERMINAL:
            continue
        subagents.cleanup_finished(STATE, item)
        if item['id'] in S.reports_delivered:
            continue
        report = item.get('report') or 'No report was produced.'
        add_message(f'[Subagent {item["id"]} finished: {item["state"]}]\n{report}\n[End subagent report]',
                    'subagent_report')
        S.reports_delivered.append(item['id'])
        delivered += 1
        note(f'Subagent {item["id"]} finished ({item["state"]}); report added to context.', 'cyan')
    save()
    return delivered


def show_subagents():
    jobs = subagents.poll_jobs(STATE)
    running = sum(1 for item in jobs if item.get('state') not in subagents.TERMINAL)
    heading('Subagents')
    note(f'Setting {limits_label()} · {running} running at top level · tree cap {subagents.MAX_TOTAL_WORKERS} workers'
         f' · logs in {subagents.local_root(STATE)}')
    if not jobs:
        note('None started.')
    for item in jobs[-12:]:
        state = item.get('state', 'unknown')
        killing = ' · kill requested' if item.get('kill_requested_at') and state not in subagents.TERMINAL else ''
        say(f'  {item["id"]} · {state}{killing} · {item.get("tokens_used") or 0:,}/{MAX_CONTEXT:,} tokens')
        if state in subagents.TERMINAL:
            subagents.cleanup_finished(STATE, item)
            continue
        for node in subagents.tree(item)[1:]:
            killing = ' · kill requested' if node['kill'] and node['state'] not in subagents.TERMINAL else ''
            say(f'  {"    " * node["depth"]}└ {node["id"]} · {node["state"]}{killing} · {node["tokens_used"]:,} tokens')


# ───────────────────────────── the agent loop ─────────────────────────────
def malformed_tool_call(message):
    """The model wrote tool-call markup as plain text and no call was parsed."""
    return not message.get('tool_calls') and any(h in (message.get('content') or '') for h in TOOL_MARKUP_HINTS)


def generation_step():
    deliver_reports()
    flush_settings_note()
    fit_context()
    result = generate(S.messages, tools=TOOLS, pausable=True)
    message, usage = result['message'], result['usage']
    S.messages.append(message)
    log_event('assistant', message=message, usage=usage, seconds=result['seconds'], ttft_seconds=result['ttft'])
    if usage:
        S.ctx_tokens, S.ctx_at = usage['prompt_tokens'] + usage['completion_tokens'], len(S.messages)
        if R.turn:
            R.turn['tokens'] += usage['completion_tokens']
    calls = message.get('tool_calls') or []
    for call in calls:
        S.tool_seq += 1
        S.call_numbers[call['id']] = S.tool_seq
    if calls:
        S.pending_calls, S.pending_index, S.pending_generation, R.malformed = calls, 0, False, 0
        return True
    if malformed_tool_call(message):
        if R.malformed < MALFORMED_RETRY_LIMIT:
            R.malformed += 1
            add_message(MALFORMED_TOOL_ERROR)
            note(f'Malformed tool call: error returned to the model ({R.malformed}/{MALFORMED_RETRY_LIMIT}).', 'yellow')
            pause_at_boundary()
            return True
        note(f'Malformed tool call repeated {MALFORMED_RETRY_LIMIT} times; stopping for you.', 'red')
    R.malformed = 0
    S.pending_generation = False
    if deliver_reports():
        S.pending_generation = True
        pause_at_boundary()
        return True
    return False


def step():
    """One unit of work. False when the agent's turn is over."""
    if S.pending_index < len(S.pending_calls):
        run_next_call()
        return True
    if S.pending_generation:
        return generation_step()
    if deliver_reports():
        S.pending_generation = True
        pause_at_boundary()
        return True
    return False


def run():
    """Drive the agent until its turn ends, the operator pauses, or the model fails."""
    if not ensure_online():
        return
    if R.turn is None:
        R.turn = {'start': time.monotonic(), 'tools': 0, 'failed': 0, 'tokens': 0}
    R.working = True
    R.keywatch.start()
    finished = False
    try:
        while not S.held:
            try:
                if not step():
                    finished = True
                    break
            except Abort as abort:
                if abort.message is None:
                    raise
                steer(abort.message)
            finally:
                save()
    finally:
        R.working = False
        R.soft_pause = False
        R.keywatch.stop()
    if finished:
        turn_summary()
    elif S.held:
        note('Paused · Enter continues · type a message to steer · /summarize · /help', 'yellow')


def turn_summary():
    turn, R.turn = R.turn, None
    if not turn:
        return
    seconds = time.monotonic() - turn['start']
    duration = f'{seconds / 60:.0f}m{seconds % 60:02.0f}s' if seconds >= 60 else f'{seconds:.1f}s'
    failed = f' ({turn["failed"]} failed)' if turn['failed'] else ''
    console.rule(Text(f'turn done · {turn["tools"]} tool calls{failed} · {duration} · '
                      f'{turn["tokens"]:,} tokens out · ctx {context_label()}', style='dim'), style='dim')


def steer(text):
    """A new operator message: cancel unexecuted calls and continue from the message."""
    cancel_pending('replaced by a new operator message')
    add_message(text)
    S.pending_generation = True
    R.allow_tools, R.next_allow_tools = R.next_allow_tools, True
    if S.held:
        resume()


def send(text):
    R.turn = None
    steer(text)
    save()
    run()


def resume():
    S.held = False
    R.soft_pause = False
    save()
    with activity('Resuming'):
        try:
            sync_pause()
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            note(f'[{exc}]', 'red')


def hold():
    """The pause prompt inside a running step."""
    with R.keywatch.released():
        note('Paused · Enter continues · type a message to steer · /summarize · /help', 'yellow')
        while S.held:
            result = safe_handle(prompt_input())
            if result is CONTINUE:
                resume()
                note('Continuing.')
            elif isinstance(result, str):
                raise Abort(message=result)


def wake_for_reports():
    if not deliver_reports():
        return
    S.pending_generation = True
    save()
    if S.held:
        note('Subagent report saved while paused. Enter continues.', 'cyan')
    else:
        run()


class KeyWatch:
    """While the agent works: Esc queues a pause for after the next tool result; a second Esc
    (pressed together or later) pauses at once. Prompts get the normal terminal back."""
    DOUBLE = 0.4  # seconds to wait for a second Esc

    def follow(self, wait):
        if select.select([self.fd], [], [], wait)[0]:
            return os.read(self.fd, 1)
        return b''

    def __init__(self):
        self.fd = sys.stdin.fileno()
        self.saved = termios.tcgetattr(self.fd) if os.isatty(self.fd) else None
        self.stop_event, self.thread = threading.Event(), None

    def start(self):
        if self.saved is None or self.thread:
            return
        tty.setcbreak(self.fd, termios.TCSANOW)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def watch(self):
        while not self.stop_event.is_set():
            if select.select([self.fd], [], [], 0.05)[0] and not self.stop_event.is_set():
                key = os.read(self.fd, 1)
                if not key:
                    return
                if key == b'\x03':
                    pause_now()
                if key != b'\x1b':
                    continue
                nxt = self.follow(self.DOUBLE)
                if nxt in (b'[', b'O'):  # arrow or function key: swallow the sequence
                    while self.follow(0.02):
                        pass
                elif nxt == b'\x1b' or R.soft_pause or S.held:
                    pause_now()
                else:
                    R.soft_pause = True

    def stop(self):
        if self.thread:
            self.stop_event.set()
            self.thread.join(timeout=0.3)
            self.thread = None
        if self.saved is not None:
            termios.tcsetattr(self.fd, termios.TCSANOW, self.saved)

    @contextmanager
    def released(self):
        self.stop()
        try:
            yield
        finally:
            if R.working:
                self.start()


# ───────────────────────────── operator input ─────────────────────────────
COMMANDS = ('/help', '/summarize', '/show ', '/timeline', '/status', '/context', '/pause', '/new',
            '/compact', '/clear', '/effort ', '/tools on', '/tools off', '/approval on', '/approval safe',
            '/approval off', '/internet on', '/internet off', '/subagents', '/subagents [', '/subagents stop ',
            '/kill ', '/paste', '/standby-file ', '/model ', '/setup', '/reconnect', '/quit')


def complete_command(text, index):
    prefix = readline.get_line_buffer()[:readline.get_endidx()]
    start = readline.get_begidx()
    matches = [c[start:] for c in COMMANDS if c.startswith(prefix)] if prefix.startswith('/') else []
    return matches[index] if index < len(matches) else None


def prompt_input():
    """One line (or a continued block) from the operator. Raises ReportWake for idle reports."""
    while True:
        state, code = state_label()
        label = f'\001\033[{code}m\002{"you" if state == "idle" else state} › \001\033[0m\002'
        draft, R.draft = R.draft, ''
        if draft:
            readline.set_startup_hook(lambda: readline.insert_text(draft))
        R.at_prompt = True
        try:
            text = input(label)
            while text.endswith('\\'):
                text = text[:-1] + '\n' + input('\001\033[2m\002  │ \001\033[0m\002')
            return text.strip()
        except KeyboardInterrupt:
            OUT.write('\n')
            note('Ctrl-C at the prompt does nothing. /quit exits.')
        except EOFError:
            raise SystemExit(0)
        finally:
            R.at_prompt = False
            readline.set_startup_hook(None)


def paste():
    note('Paste your message. Finish with .send on its own line.')
    lines = []
    while (line := input('\001\033[2m\002  │ \001\033[0m\002')) != '.send':
        lines.append(line)
    note(f'{len(lines)} lines · {sum(map(len, lines)):,} characters')
    return '\n'.join(lines)


def handle_input(text):
    """CONTINUE, a message for the agent, or None when handled here."""
    if text in ('', '/resume', '/continue'):
        return CONTINUE
    if not text.startswith('/'):
        return text
    name, _, rest = text.partition(' ')
    handler = COMMAND_HANDLERS.get(name)
    if handler is None:
        note(f'Unknown command {name}. /help lists commands.', 'yellow')
        return None
    return handler(rest.strip())


def safe_handle(text):
    """handle_input, reporting command errors and Ctrl-C instead of raising them."""
    try:
        return handle_input(text)
    except KeyboardInterrupt:
        note('Cancelled.', 'yellow')
    except (ValueError, RuntimeError, OSError, KeyError, subprocess.TimeoutExpired) as exc:
        note(f'[{type(exc).__name__}: {exc}]', 'red')
    return None


def cmd_help(_):
    heading('Commands')
    for usage, text in (
            ('Esc', 'pause after the next tool output (agent context unchanged); Enter continues'),
            ('Esc Esc / Ctrl-C', 'pause now, mid-stream or mid-command (workers freeze too)'),
            ('(text)', 'send a message; while paused it steers the agent'),
            ('/summarize', 'high-level summary of the context by a separate request (not added to it)'),
            ('/show N', 'full command and output of tool call #N'),
            ('/timeline [N]', 'one line per event, last N (default 30)'),
            ('/status', 'settings, model, pending work, transcript path'),
            ('/context', 'prompt token count (last measured + estimate)'),
            ('/effort N', 'reasoning effort 0-100 (0 off · 1-33 low · 34-66 medium · 67-100 high)'),
            ('/approval on|safe|off', 'on: ask for every call · safe: internet only · off: never'),
            ('/tools on|off', 'allow or deny all tool calls'),
            ('/internet on|off', 'Docker mode: connect or disconnect the container from the network'),
            ('/subagents [x,y,..]', 'show the tree, or set: x at once, each may run y, ...; [0] off'),
            ('/kill ID [reason]', 'stop an agent in the tree; its subagents first, then it reports'),
            ('/subagents stop ID', 'hard-stop a worker now (no report)'),
            ('/pause', 'pause while idle (freezes workers and the container)'),
            ('/compact', 'summarize the context into a fresh one, then wait'),
            ('/new', 'fresh conversation and transcript, paused'),
            ('/paste', 'multiline input; finish with .send (or end lines with \\)'),
            ('/standby-file PATH', 'send a file as a message with tools denied for that turn'),
            ('/model NAME', 'switch model (same endpoint)'),
            ('/setup', 'enter a new OpenRouter key / server and model'),
            ('/reconnect', 'retry the model connection'),
            ('/clear', 'clear the screen'),
            ('/quit', 'exit (state is saved; start with --resume to continue)')):
        console.print(Text.assemble(('  ' + usage.ljust(24), 'bold'), (text, 'dim')))


def cmd_status(_):
    refresh_service_status()
    refresh_internet_state()
    heading('Status')
    status_line()
    note(f'Model {model_name()} · {"online" if R.service_ready else "unavailable"} · {backend.base_url()}')
    if backend.is_openrouter() and R.service_ready:
        try:
            info = api('/key', timeout=5).get('data') or {}
            note(f'OpenRouter key usage ${info.get("usage", 0):.4f}' +
                 (f' of ${info["limit"]:.2f} limit' if info.get('limit') else ''))
        except (OSError, RuntimeError, ValueError):
            pass
    note(f'Pending: generation {S.pending_generation} · tool calls {len(S.pending_calls) - S.pending_index}'
         f' · {len(S.messages)} messages · {S.tool_seq} tool calls so far')
    note(f'Commands {where_text()}')
    note(f'Autocompaction at {COMPACTION_THRESHOLD:,} tokens')
    note(f'Transcript {S.transcript}')


def cmd_context(_):
    if ensure_online():
        count = token_count(S.messages)
        note(f'about {count:,} prompt tokens (last server count + estimate) · autocompaction at '
             f'{COMPACTION_THRESHOLD:,}')


def cmd_effort(value):
    if value:
        if not value.isdecimal() or not 0 <= int(value) <= 100:
            raise ValueError('Use /effort N with N from 0 to 100.')
        S.effort = int(value)
        save()
    note(f'Reasoning effort {effort_label()}' + (' (thinking off)' if S.effort == 0 else '')
         + ' · levels: 0 off · 1-33 low · 34-66 medium · 67-100 high')


def cmd_tools(value):
    if value not in ('on', 'off'):
        raise ValueError('Use /tools on or /tools off.')
    S.tools_enabled = value == 'on'
    save()
    status_line()


def cmd_approval(value):
    if value:
        if value not in ('on', 'safe', 'off'):
            raise ValueError('Use /approval on, /approval safe or /approval off.')
        S.approval = value
        save()
    note({'on': 'Approval on: every tool call asks first.',
          'safe': 'Approval safe: only internet-facing calls and page reads ask first.',
          'off': 'Approval off: every tool call runs automatically.'}[S.approval])


def cmd_internet(value):
    if backend.sandbox() != 'docker':
        note('Commands run directly on this machine, so they use its network; /internet only applies in Docker mode.')
        return
    if value:
        if value not in ('on', 'off'):
            raise ValueError('Use /internet on or /internet off.')
        refresh_internet_state()
        if (value == 'on') != bool(R.internet):
            result = backend.docker('network', 'connect' if value == 'on' else 'disconnect', 'bridge',
                                    os.environ['DOGMA_CONTAINER'])
            if result.returncode:
                raise RuntimeError(result.stderr.strip()[:300])
    refresh_internet_state()
    note(f'Container internet {internet_label()}')


def cmd_subagents(rest):
    if not rest:
        show_subagents()
    elif rest.startswith('kill '):
        cmd_kill(rest[5:])
    elif rest.startswith('stop '):
        job_id = rest[5:].strip()
        item = next((job for job in subagents.poll_jobs(STATE) if job['id'] == job_id), None)
        if item is None:
            note('No such subagent.', 'yellow')
        elif item.get('state') in subagents.TERMINAL:
            note(f'Subagent {job_id} already finished.')
        else:
            subagents.stop(STATE, job_id, 'Stopped by the operator.')
            note(f'Stopped subagent {job_id}.')
    elif re.fullmatch(r'[\[\]\d,\s]+', rest):
        S.subagent_limits = list(subagents.parse_limits(rest))
        save()
        note(f'Subagents {limits_label()}. Applies to new spawns; running workers keep their nesting.')
    else:
        raise ValueError('Use /subagents, /subagents [x,y,..], /subagents kill ID, /subagents stop ID.')


def cmd_kill(rest):
    job_id, _, reason = rest.strip().partition(' ')
    if not job_id:
        raise ValueError('Use /kill ID [reason].')
    result = subagents.request_kill(STATE, job_id, reason or 'Stopped by the operator.', 'operator')
    if result.get('error'):
        note(result['error'], 'yellow')
    else:
        note(f'Kill sent to {job_id}: {subagents.KILL_THINKING_TOKENS:,} thinking tokens, then a forced report.')


def cmd_pause(_):
    S.held = True
    save()
    with activity('Pausing'):
        sync_pause()
    status_line()


def cmd_new(_):
    def reset():
        S.reports_delivered = sorted(subagents.job_ids(STATE))
        S.checkins_delivered = sorted({(item.get('checkin_response') or {}).get('id')
                                       for _, item in subagents.manifests(STATE)} - {None})
        R.report_ready.clear()
        R.turn = None
        S.held = True
        refresh_internet_state()
        fresh_conversation()
        save()
        log_event('session_started', fresh=True)
        note('New conversation and transcript; paused. Pending work was discarded.')
    raise Abort(action=reset)


def cmd_compact(_):
    if len(S.messages) <= 2:
        note('No conversation to compact.')
        return None
    raise Abort(action=lambda: compact('manual'))


def cmd_clear(_):
    banner(clear=True)


def cmd_reconnect(_):
    R.forward_error = None
    note('Model online.' if refresh_service_status() else f'Model unavailable: {R.forward_error or "health check failed"}',
         'green' if R.service_ready else 'red')


def cmd_model(value):
    if not value:
        note(f'Model {model_name()}')
        return
    os.environ['DOGMA_MODEL'] = value.strip()
    note(f'Model {model_name()} (new subagents use it too)')


def cmd_setup(_):
    config = setup()
    os.environ['DOGMA_BASE_URL'] = config['base_url'].rstrip('/')
    os.environ.pop('DOGMA_API_KEY', None)
    os.environ.pop('DOGMA_MODEL', None)
    if config.get('api_key'):
        os.environ['DOGMA_API_KEY'] = config['api_key']
    if config.get('model'):
        os.environ['DOGMA_MODEL'] = config['model']
    cmd_reconnect('')
    note(f'Now using {model_name()} at {backend.base_url()}')


def cmd_paste(_):
    return paste() or None


def cmd_standby(path):
    text = Path(path).read_text()
    R.next_allow_tools = False
    note(f'Sending {path} ({len(text):,} characters) with tools denied for this turn.')
    return text


def cmd_quit(_):
    raise SystemExit(0)


def cmd_show(value):
    if not value.isdecimal():
        raise ValueError('Use /show N.')
    number = int(value)
    event = next((e for e in read_transcript() if e.get('kind') == 'tool' and e.get('n') == number), None)
    if event is None:
        note(f'No tool call #{number} in this transcript.', 'yellow')
        return
    call, result = event['call'], event['result']
    heading(f'#{number} {call["function"]["name"]} · {event.get("seconds", 0):.1f}s', 'yellow')
    say(call_text(call), 'bold')
    if 'output_tail' in result:
        note(f'exit {result.get("exit_code")}' + (' · timed out' if result.get('timed_out') else '')
             + (f' · {result["error"]}' if result.get('error') else ''))
        say(result['output_tail'].rstrip() or '(no output)')
    else:
        say(json.dumps(result, indent=2, ensure_ascii=False))


def first_line(text, width=90):
    line = next((l for l in str(text or '').splitlines() if l.strip()), '').strip()
    return line if len(line) <= width else line[:width - 1] + '…'


def cmd_timeline(value):
    limit = int(value) if value.isdecimal() else 30
    rows = []
    for event in read_transcript():
        kind, stamp = event.get('kind'), time.strftime('%H:%M:%S', time.localtime(event.get('time', 0)))
        if kind == 'user':
            content = event['message']['content']
            rows.append((stamp, 'harness' if is_harness_note(content) else 'operator', first_line(content), 'blue'))
        elif kind == 'assistant':
            message, usage = event['message'], event.get('usage') or {}
            calls = len(message.get('tool_calls') or [])
            summary = f'{usage.get("completion_tokens", "?")} tok' + (f' · {calls} call{"s" * (calls > 1)}' if calls else '')
            text = first_line(message.get('content'), 70)
            rows.append((stamp, 'agent', summary + (f' · {text}' if text else ''), 'green'))
        elif kind == 'tool':
            result = event['result']
            code = result.get('exit_code')
            bad = bool(result.get('error')) or code not in (None, 0)
            status = 'error' if result.get('error') else (f'exit {code}' if code is not None else 'ok')
            rows.append((stamp, f'#{event.get("n", "?")}', f'{status} · {event.get("seconds", 0):.1f}s · '
                         f'{first_line(call_text(event["call"]), 70)}', 'red' if bad else 'yellow'))
        elif kind in ('subagent_report', 'subagent_checkin', 'context_compacted', 'context_trim',
                      'interrupted_response', 'settings_note', 'restored', 'session_started'):
            detail = event.get('error') or event.get('id') or event.get('trigger') or ''
            rows.append((stamp, kind.replace('_', ' '), str(detail), 'magenta'))
    heading(f'Timeline · last {min(limit, len(rows))} of {len(rows)} events')
    for stamp, who, text, style in rows[-limit:]:
        console.print(Text.assemble((f'  {stamp} ', 'dim'), (who.ljust(10), style), (text, '')), soft_wrap=True)


def summary_log():
    """The model's current context as labelled text: no system prompt, no thinking."""
    parts = []
    for message in S.messages:
        role, content = message['role'], message.get('content') or ''
        if role == 'user':
            parts.append(f'[{"HARNESS" if is_harness_note(content) else "OPERATOR"}]\n{content}')
        elif role == 'assistant':
            if content.strip():
                parts.append(f'[AGENT]\n{content.strip()}')
            for call in message.get('tool_calls') or []:
                parts.append(f'[TOOL CALL #{S.call_numbers.get(call["id"], "?")}: {call["function"]["name"]}]\n'
                             f'{call_text(call)}')
        elif role == 'tool':
            try:
                result = json.loads(content)
            except ValueError:
                result = None
            if isinstance(result, dict) and 'output_tail' in result:
                head = f'exit {result.get("exit_code")}' + (' (timed out)' if result.get('timed_out') else '')
                if result.get('error'):
                    head += f' · {result["error"]}'
                content = f'{head}\n{result["output_tail"]}'
            parts.append(f'[TOOL RESULT #{S.call_numbers.get(message.get("tool_call_id"), "?")}]\n{content}')
    return '\n\n'.join(parts)


def cmd_summarize(_):
    log = summary_log()
    if not log.strip():
        note('Nothing to summarize yet.')
        return
    if not ensure_online():
        return
    note('Summarizing the context in a separate request (Ctrl-C cancels)…')
    result = generate([{'role': 'system', 'content': SUMMARY_SYSTEM},
                       {'role': 'user', 'content': SUMMARY_REQUEST.format(log=log)}],
                      effort=SUMMARY_EFFORT, show=False, label='Summarizing')
    text = (result['message'].get('content') or '').strip() or '(The summarizer returned nothing.)'
    console.print(Panel(Markdown(text), title='Summary', title_align='left', border_style='cyan', padding=(0, 1)))
    usage = result['usage'] or {}
    note(f'{result["seconds"]:.0f}s · read {usage.get("prompt_tokens", 0):,} tokens · '
         f'wrote {usage.get("completion_tokens", 0):,}')


COMMAND_HANDLERS = {
    '/help': cmd_help, '/status': cmd_status, '/context': cmd_context, '/effort': cmd_effort,
    '/tools': cmd_tools, '/approval': cmd_approval, '/internet': cmd_internet, '/subagents': cmd_subagents,
    '/kill': cmd_kill, '/pause': cmd_pause, '/new': cmd_new, '/compact': cmd_compact, '/clear': cmd_clear,
    '/reconnect': cmd_reconnect, '/model': cmd_model, '/setup': cmd_setup, '/paste': cmd_paste,
    '/standby-file': cmd_standby, '/quit': cmd_quit,
    '/exit': cmd_quit, '/show': cmd_show, '/timeline': cmd_timeline, '/summarize': cmd_summarize,
}


def main_loop():
    while True:
        try:
            result = safe_handle(prompt_input())
            if result is CONTINUE:
                if S.held:
                    resume()
                if pending_work():
                    run()
                else:
                    note('Nothing pending. Type a message.')
            elif isinstance(result, str):
                send(result)
        except ReportWake:
            wake_for_reports()
        except Abort as abort:
            if abort.action:
                abort.action()
            elif abort.message:
                send(abort.message)
        except ModelDown as exc:
            refresh_service_status()
            note(f'[{exc}] Saved; nothing was replayed. Enter retries'
                 + ('' if R.service_ready else ' after /reconnect') + '.', 'red')
        except KeyboardInterrupt:
            note('Cancelled.', 'yellow')
        except (ValueError, RuntimeError, OSError, KeyError, subprocess.TimeoutExpired) as exc:
            note(f'[{type(exc).__name__}: {exc}]', 'red')
        finally:
            save()


def on_sigint(*_):
    if R.working and not R.at_prompt and not S.held:
        S.held = True
        return
    raise KeyboardInterrupt


def on_report_signal(*_):
    if R.at_prompt and not R.working:
        try:
            R.draft = readline.get_line_buffer() or R.draft
        except Exception:
            pass
        OUT.write('\n')
        raise ReportWake


def apply_flags():
    if OPTS.tools_off:
        S.tools_enabled = False
    if OPTS.approval is not None:
        S.approval = OPTS.approval
    if OPTS.effort is not None:
        if not 0 <= OPTS.effort <= 100:
            raise SystemExit('--effort must be 0-100')
        S.effort = OPTS.effort
    if OPTS.subagents is not None:
        try:
            S.subagent_limits = list(subagents.parse_limits(OPTS.subagents))
        except ValueError as exc:
            raise SystemExit(f'--subagents: {exc}')


def docker_ready():
    if not shutil.which('docker'):
        return False
    try:
        return backend.docker('info', timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def start_sandbox():
    """Default: commands run in the working folder. Docker only if the operator says y (or --sandbox docker)."""
    mode = OPTS.sandbox
    if mode == 'ask':
        answer = input('Create a Docker container to run commands in? [y/N] ').strip().lower()
        mode = 'docker' if answer in ('y', 'yes') else 'local'
    if mode == 'docker' and not docker_ready():
        if OPTS.sandbox == 'docker':
            raise SystemExit('dogma: Docker is not available (not installed, not running, or no permission).')
        print('Docker is not available (not installed, not running, or no permission); commands will run in '
              'this folder.')
        mode = 'local'
    os.environ['DOGMA_SANDBOX'] = mode
    if mode == 'docker':
        name = f'dogma-{uuid.uuid4().hex[:8]}'
        result = backend.docker('run', '-d', '--rm', '--name', name, '-v', f'{WORKDIR}:/work', '-w', '/work',
                                '--label', 'dogma=1', OPTS.image, 'sleep', 'infinity', timeout=600)
        if result.returncode:
            raise SystemExit('dogma: could not start the Docker container:\n' + result.stderr.strip())
        os.environ['DOGMA_CONTAINER'] = name


def cleanup():
    if R.keywatch:
        R.keywatch.stop()
    BAR.stop()
    try:
        S.held = False
        subagents.set_paused(STATE, False)
        subagents.stop_all(STATE, 'The harness exited.')
    except Exception:
        pass
    if os.environ.get('DOGMA_CONTAINER'):
        backend.docker('rm', '-f', os.environ['DOGMA_CONTAINER'])


def main():
    start_sandbox()
    for _ in range(3):
        if refresh_service_status():
            break
        time.sleep(0.2)
    refresh_internet_state()
    if OPTS.resume:
        count = restore()
        apply_flags()  # a changed setting reaches the model as a note at its next generation
    else:
        count = 0
        apply_flags()
        fresh_conversation()
    if OPTS.paused or not R.service_ready:
        S.held = True
    save()
    log_event('session_started', fresh=not count, held=S.held)
    R.keywatch = KeyWatch()
    atexit.register(cleanup)
    signal.signal(signal.SIGINT, on_sigint)
    signal.signal(signal.SIGUSR1, on_report_signal)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    signal.signal(signal.SIGHUP, lambda *_: sys.exit(0))
    readline.set_history_length(1000)
    readline.set_completer(complete_command)
    readline.set_completer_delims(' \t\n')
    readline.parse_and_bind('tab: complete')
    readline.parse_and_bind('set show-all-if-ambiguous on')
    threading.Thread(target=watch_subagents, daemon=True).start()
    threading.Thread(target=pause_sync_loop, daemon=True).start()
    banner(clear=True)
    BAR.start()
    if count:
        note(f'Restored {count} messages. Nothing was replayed.')
    if not R.service_ready:
        note(f'Model unavailable ({R.forward_error}). /reconnect retries; /setup changes the key or server.', 'red')
    main_loop()


if __name__ == '__main__':
    main()
