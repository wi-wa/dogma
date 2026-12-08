#!/usr/bin/env python3
"""dogma: a terminal harness for a research agent with a shell, web reading and nested subagents. See README.md.

  main_loop()  reads operator input and dispatches it (handle_input).
  run()        drives the agent one step at a time (a generation, or one tool call) until its turn ends, the
               operator pauses, or the model fails. State is saved after every step, so Enter continues it.
  hold()       is the pause prompt inside a running step: Enter resumes the step, a message steers the agent.
S is the saved state (.dogma/latest.json); R lives only in this process. Shared code is in src/.
"""
import argparse, atexit, codecs, getpass, html, http.client, json, os, queue, re, readline, select, shutil, signal
import socket, subprocess, sys, termios, threading, time, tty, urllib.error, urllib.request, uuid
from collections import deque
from contextlib import contextmanager
from pathlib import Path

from rich.console import Console
from rich.live import Live
from rich.markdown import Heading, Markdown
from rich.panel import Panel
from rich.text import Text

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
import backend  # noqa: E402
from backend import TERMINAL  # noqa: E402
import subagents  # noqa: E402
from prompts import COMPACTION_INSTRUCTION, SUMMARY_REQUEST, SUMMARY_SYSTEM, SYSTEM, TOOLS  # noqa: E402

# ───────────────────────────── configuration ─────────────────────────────
DEFAULT_MODEL = 'deepseek/deepseek-v4.1-flash-1017'
DEFAULT_EFFORT = 80            # 0-100; 67-100 is sent as "high"
CONFIG = Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config') / 'dogma' / 'config.json'
ENV = os.environ


def setup():
    """Ask for an OpenRouter key and model, or a self-hosted server; save and return the answers."""
    print('\n\033[1;36mdogma setup\033[0m\n  1) OpenRouter (paste an API key from https://openrouter.ai/keys)\n'
          '  2) A self-hosted OpenAI-compatible server (vLLM, SGLang, llama.cpp, ...)')
    choice = key = ''
    while choice not in ('1', '2'):
        choice = input('Choose 1 or 2 [1]: ').strip() or '1'
    if choice == '1':
        while not key:
            key = getpass.getpass('OpenRouter API key (input hidden): ').strip()
        config = {'base_url': backend.OPENROUTER_URL, 'api_key': key,
                  'model': input(f'Model [{DEFAULT_MODEL}]: ').strip() or DEFAULT_MODEL}
    else:
        default = 'http://localhost:8000/v1'
        config = {'base_url': input(f'Server base URL [{default}]: ').strip() or default,
                  'api_key': getpass.getpass('API key, if the server needs one (Enter for none): ').strip(),
                  'model': input("Model name (Enter to use the server's first model): ").strip()}
    config = {name: value for name, value in config.items() if value}
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    backend.write_json(CONFIG, config, 0o600)      # the key file is private to you
    print(f'\033[32mSaved to {CONFIG} (readable only by you).\033[0m\n')
    return config


def use_endpoint(url, key, model):
    for name, value in (('DOGMA_BASE_URL', url.rstrip('/')), ('DOGMA_API_KEY', key), ('DOGMA_MODEL', model)):
        ENV.pop(name, None)
        if value:
            ENV[name] = value


def parse_args():
    p = argparse.ArgumentParser(prog='dogma', description='A terminal harness for a research agent.')
    add = p.add_argument
    add('--base-url', help='OpenAI-compatible API base URL (default: saved setup, or OpenRouter)')
    add('--openrouter', action='store_true', help='use OpenRouter')
    add('--api-key', help='API key (or $OPENROUTER_API_KEY / $DOGMA_API_KEY)')
    add('--model', help=f"model (default {DEFAULT_MODEL} on OpenRouter, else the server's first model)")
    add('--setup', action='store_true', help='enter or change the saved key / server and model')
    add('--effort', type=int, help=f'reasoning effort 0-100 (default {DEFAULT_EFFORT} = high; 0 = thinking off)')
    add('--max-context', type=int, default=300_000, help='autocompaction threshold in tokens (default 300000)')
    add('--sandbox', choices=('ask', 'docker', 'local'), default='ask',
        help='where commands run: ask at startup (default), docker, or local (this folder, no isolation)')
    add('--image', default='python:3.12-slim', help='Docker image (default python:3.12-slim)')
    add('--workdir', default='.', help='working directory (default: the current folder)')
    add('--approval', choices=('on', 'safe', 'off'),
        help='ask before every tool call (on, default), only internet-facing calls (safe), or never (off)')
    add('--subagents', help='subagent limits, e.g. 3,1 (3 at once, each may run 1); default 0 = off')
    add('--tools-off', action='store_true', help='start with tools denied')
    add('--resume', action='store_true', help='continue the saved conversation in this folder')
    add('--paused', action='store_true', help='start paused')
    add('--no-bar', action='store_true', help='no status bar')
    a = p.parse_args()
    try:
        a.subagents = a.subagents and subagents.parse_limits(a.subagents)
    except ValueError as exc:
        p.error(f'--subagents: {exc}')
    if a.effort is not None and not 0 <= a.effort <= 100:
        p.error('--effort must be 0-100')
    config = backend.read_json(CONFIG, {})
    if a.setup or not (config or a.base_url or a.openrouter or ENV.get('DOGMA_BASE_URL')
                       or ENV.get('OPENROUTER_API_KEY')):
        config = setup()
    url = (a.base_url or (backend.OPENROUTER_URL if a.openrouter else None) or ENV.get('DOGMA_BASE_URL')
           or config.get('base_url') or backend.OPENROUTER_URL).rstrip('/')
    openrouter = 'openrouter.ai' in url
    saved = config if config.get('base_url', '').rstrip('/') == url else {}
    key = a.api_key or saved.get('api_key') or ENV.get('OPENROUTER_API_KEY' if openrouter else 'DOGMA_API_KEY')
    if openrouter and not key:
        p.error('OpenRouter needs an API key: run with --setup, set OPENROUTER_API_KEY, or pass --api-key.')
    use_endpoint(url, key, a.model or ENV.get('DOGMA_MODEL') or saved.get('model')
                 or (DEFAULT_MODEL if openrouter else None))
    ENV['DOGMA_WORKDIR'], ENV['DOGMA_MAX_CONTEXT'] = str(Path(a.workdir).resolve()), str(a.max_context)
    return a


OPTS = parse_args()
MAX_CONTEXT = OPTS.max_context                  # autocompact when the prompt reaches this size
PROMPT_LIMIT = MAX_CONTEXT + 100_000            # hard trim of old turns if compaction is not enough
WORKDIR = Path(ENV['DOGMA_WORKDIR'])
STATE = WORKDIR / '.dogma'
STATE.mkdir(parents=True, exist_ok=True)
CHECKPOINT = STATE / 'latest.json'
CHECKPOINT_VERSION = 3
PREVIEW_LINES = 8
PAGE_CHARS = 12_000
MALFORMED_RETRY_LIMIT = 3
TOOL_MARKUP_HINTS = ('DSML', '<invoke', '</invoke', 'parameter name=', '<tool_call>', '</tool_call>')
MALFORMED_TOOL_ERROR = (
    '[harness error] Your last message contained tool-call markup that the harness could not parse, so no tool was '
    'run and nothing in that message was executed. Re-issue the tool call through the tool-calling interface with '
    'valid JSON arguments, one call per invocation. If you did not mean to call a tool, reply in plain text without '
    'any tool markup.')
HARNESS_NOTE_PREFIXES = ('[Subagent ', '[Harness settings changed', '[harness error]', '===\nPlease continue')
PAUSED_NOTE = 'Paused · Enter continues · type a message to steer · /summarize · /help'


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
    online = False
    error = None                         # why the model is unavailable
    internet = None                      # Docker mode: is the container on the network
    allow_tools = next_allow_tools = True
    malformed = 0
    activity = None
    activity_start = 0.0
    subagents_active = 0
    turn = None
    draft = ''
    keywatch = None
    soft_pause = False                   # one Esc: pause once the next tool result is recorded
    pause_applied = None                 # what sync_pause last applied
    pause_lock = threading.Lock()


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
    backend.write_json(CHECKPOINT, S.__dict__)


def log_event(kind, **values):
    with open(S.transcript, 'a') as out:
        out.write(json.dumps({'time': time.time(), 'kind': kind, **values}, ensure_ascii=False) + '\n')


def read_transcript():
    events = []
    try:
        for line in open(S.transcript):
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
    except OSError:
        pass
    return events


def pending_work():
    return S.pending_generation or S.pending_index < len(S.pending_calls)


def in_docker():
    return backend.sandbox() == 'docker'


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


def clip(text, width):
    return text if len(text) <= width else text[:width - 1] + '…'


@contextmanager
def activity(label):
    """Shown with a spinner and timer in the status bar."""
    previous = R.activity, R.activity_start
    R.activity, R.activity_start = label, time.monotonic()
    try:
        yield
    finally:
        R.activity, R.activity_start = previous


def model_name(): return ENV.get('DOGMA_MODEL') or '?'
def effort_label(): return f'{S.effort} ({backend.effort_level(S.effort)})'
def limits_label(): return '[' + ','.join(map(str, S.subagent_limits)) + ']'
def internet_label(): return {True: 'on', False: 'off', None: '?'}[R.internet] if in_docker() else 'host'


def context_label():
    return f'{S.ctx_tokens / 1000:,.0f}k ({100 * S.ctx_tokens / MAX_CONTEXT:.0f}%)' if S.ctx_tokens else '—'


def state_label():
    if R.working and not S.held:
        return ('pausing after next tool output (Esc again: now)', '1;33') if R.soft_pause else ('running', '1;32')
    return ('paused', '1;33') if S.held or pending_work() else ('idle', '2')


class StatusBar:
    """The bottom terminal row shows live status; output scrolls in the rows above it."""
    FRAMES = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'

    def __init__(self):
        self.enabled = OUT.isatty() and not OPTS.no_bar
        self.rows = self.cols = 0
        self.shown, self.drawn_at = None, 0.0

    def start(self):
        # No SIGWINCH handler (it would replace readline's and break line wrapping); loop() polls the size instead.
        self.enabled = self.enabled and self.setup(first=True)
        if self.enabled:
            threading.Thread(target=self.loop, daemon=True).start()

    def setup(self, first=False):
        cols, rows = shutil.get_terminal_size()
        if rows < 6:
            return False
        old = '' if first or not self.rows else f'\0337\033[{self.rows};1H\033[2K\0338'
        self.cols, self.rows, self.shown = cols, rows, None
        # Make room on the last row, then confine scrolling to the rows above it.
        OUT.write(old + ('\n\033[1A' if first else '') + f'\0337\033[1;{rows - 1}r\0338')
        return True

    def text(self):
        state, code = state_label()
        parts = [f'\033[{code}m{state}\033[22;39m']
        if R.activity and not S.held:
            frame = self.FRAMES[int(time.monotonic() * 8) % len(self.FRAMES)]
            parts.append(f'\033[36m{frame} {R.activity} {time.monotonic() - R.activity_start:.0f}s\033[39m')
        parts += [model_name().rsplit('/', 1)[-1], f'effort {effort_label()}', f'ctx {context_label()}',
                  f'approval {S.approval}', backend.sandbox(), f'subagents {limits_label()}'
                  + (f' ({R.subagents_active} running)' if R.subagents_active else ''), f'#{S.tool_seq} tools']
        if R.report_ready.is_set():
            parts.append('\033[35mreport waiting\033[39m')
        line = ' ' + ' · '.join(parts)
        plain = re.sub(r'\033\[[0-9;]*m', '', line)
        if len(plain) > self.cols:      # too narrow: drop styling and truncate
            line = plain = plain[:self.cols - 1]
        return f'\033[48;5;236m\033[37m{line}{" " * (self.cols - len(plain))}\033[0m'

    def loop(self):
        while True:
            time.sleep(0.25)
            try:
                if tuple(shutil.get_terminal_size()) != (self.cols, self.rows) and not self.setup():
                    continue
                text = self.text()
                if text != self.shown or (time.monotonic() - self.drawn_at > 2 and not R.at_prompt):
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
        f'approval {S.approval} · {backend.sandbox()} · internet {internet_label()} · subagents {limits_label()} · '
        f'ctx {context_label()}')


def banner():
    OUT.write('\033[2J\033[H')
    BAR.shown = None
    where = 'Docker container (/work)' if in_docker() else str(WORKDIR)
    console.print(Text.assemble(('\n◆ dogma ', 'bold cyan'),
                                (f'{model_name()} · {backend.base_url()} · tools in {where}', 'dim')))
    status_line()
    note(f'Model {"online" if R.online else "unavailable"} · Esc pauses after next tool output · Esc Esc pauses now '
         '· /summarize · /help')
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
        cut, fence = self.scan()
        if not cut and self.buffer.count('\n') >= max(6, shutil.get_terminal_size().lines - 8):
            cut, fence = self.scan(tall=True)     # taller than the screen: print what there is
        if cut:
            head, rest = self.buffer[:cut], self.buffer[cut:]
            if fence:  # inside a code block: close it here and reopen it for the rest
                head, rest = head + fence.strip()[:3] + '\n', fence + rest
            self.commit(head)
            self.buffer = rest
        if time.monotonic() - self.refreshed > 0.08 and self.buffer.strip():
            self.refreshed = time.monotonic()
            if self.live is None:
                self.live = Live(console=console, auto_refresh=False, transient=True, redirect_stdout=False,
                                 redirect_stderr=False, vertical_overflow='visible')
                self.live.start()
            self.live.update(Markdown(self.buffer), refresh=True)

    def scan(self, tall=False):
        """(end offset, open code fence) of the last finished block; with tall=True, of the last complete line."""
        fence, offset, cut = None, 0, (0, None)
        for line in self.buffer.splitlines(keepends=True):
            if not line.endswith('\n'):
                break
            offset += len(line)
            stripped = line.strip()
            closed = bool(fence) and stripped.startswith(fence.strip()[:3])
            if closed:
                fence = None
            elif not fence and stripped.startswith(('```', '~~~')):
                fence = line
            if tall or closed or (not fence and not stripped):
                cut = offset, fence
        return cut

    def commit(self, block):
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
        self.commit(self.buffer)
        self.buffer = ''


class OutputPreview:
    """Shows the first lines of tool output as they arrive and its last lines at the end."""
    def __init__(self, number):
        self.number, self.partial, self.total = number, '', 0
        self.last = deque(maxlen=3)
        self.decoder = codecs.getincrementaldecoder('utf-8')('replace')

    def show(self, line):
        say('  │ ' + clip(line.replace('\t', '    '), max(20, shutil.get_terminal_size().columns - 6)), 'dim')

    def feed(self, chunk, final=False):
        lines = (self.partial + self.decoder.decode(chunk, final)).split('\n')
        self.partial = '' if final else lines.pop()
        for line in lines if not final or lines != [''] else []:
            self.total += 1
            self.last.append(line)
            if self.total <= PREVIEW_LINES:
                self.show(line)

    def finish(self):
        self.feed(b'', final=True)
        remaining = self.total - PREVIEW_LINES
        if remaining > 3:
            note(f'│ … {remaining - 3} more lines · /show {self.number}')
        for line in list(self.last)[-min(remaining, 3):] if remaining > 0 else []:
            self.show(line)


# ───────────────────────────── model ─────────────────────────────
def check_model():
    try:
        if not ENV.get('DOGMA_MODEL'):
            models = backend.request('/models').get('data') or []
            if not models:
                raise RuntimeError('the server lists no models')
            ENV['DOGMA_MODEL'] = models[0]['id']
        else:
            backend.request('/key' if backend.is_openrouter() else '/models')    # /key checks the OpenRouter key
        R.online, R.error = True, None
    except (OSError, http.client.HTTPException, RuntimeError, ValueError) as exc:
        R.online, R.error = False, str(exc)[:300]
    return R.online


def ensure_online():
    if not R.online:
        with activity('Connecting'):
            check_model()
    if not R.online:
        note(f'Model unavailable ({R.error}). Your input is saved; use /reconnect, then Enter.', 'red')
    return R.online


def token_count(conversation):
    """Prompt size: the server's last usage report plus an estimate for the messages added since."""
    if conversation is S.messages and S.ctx_tokens and S.ctx_at <= len(conversation):
        return S.ctx_tokens + backend.estimate_tokens(conversation[S.ctx_at:])
    return backend.estimate_tokens(conversation, TOOLS)


def generate(messages, *, tools=None, effort=None, show=True, pausable=False, label='Thinking'):
    """Stream one completion and return (assistant message, usage, seconds, seconds to first token).

    show=False keeps the output off screen. pausable=True lets an operator pause hold the stream in place
    (hold()); otherwise Ctrl-C cancels it."""
    lines, done, stop, failure, holder = queue.Queue(maxsize=4096), threading.Event(), threading.Event(), [], {}

    def reader():       # a thread, so the stream keeps arriving while the pause prompt has the terminal
        try:
            holder['conn'], response = backend.open_stream(messages, S.effort if effort is None else effort, tools)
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

    reply, phase, first, view = backend.Reply(), None, None, AnswerView() if show else None
    start, held_for = time.monotonic(), 0.0
    threading.Thread(target=reader, daemon=True).start()
    try:
        with activity(label):
            while not reply.done:
                if pausable and S.held:
                    if view:
                        view.suspend()
                    paused_at = time.monotonic()
                    hold()
                    held_for += time.monotonic() - paused_at
                try:
                    thought, answer = reply.feed(lines.get(timeout=0.1))
                except queue.Empty:
                    if done.is_set() and lines.empty():
                        break
                    continue
                if first is None and reply.started:
                    first, R.activity = time.monotonic() - start - held_for, 'Generating'
                if show and thought:
                    if phase != 'thinking':
                        heading('Thinking', 'dim')
                    phase = 'thinking'
                    OUT.write(f'\033[2m{thought}\033[0m')
                if show and answer:
                    if phase != 'answer':
                        heading(model_name().rsplit('/', 1)[-1], 'bold green')
                    phase = 'answer'
                    view.feed(answer)
        if failure:
            raise failure[0]
        if not reply.done:
            raise ModelDown('The model connection ended before the response completed.')
    except BaseException as exc:
        log_event('interrupted_response', content=reply.content, reasoning=reply.reasoning,
                  error_type=type(exc).__name__, error=str(exc), discarded_tool_calls=len(reply.calls))
        if isinstance(exc, (OSError, http.client.HTTPException)):
            raise ModelDown(f'The model connection was interrupted ({exc}).') from exc
        raise
    finally:
        stop.set()
        if view:
            view.finish()
        conn = holder.get('conn')
        if conn is not None:
            if not done.is_set() and conn.sock is not None:
                try:
                    conn.sock.shutdown(socket.SHUT_RDWR)      # unblocks the reader thread
                except OSError:
                    pass
            conn.close()
        OUT.write('\033[0m')
    seconds, usage = time.monotonic() - start - held_for, reply.usage or {}
    if show:
        stats = [f'{seconds:.1f}s'] + ([f'first token {first:.2f}s'] if first is not None else [])
        if usage:
            tokens = usage.get('completion_tokens') or 0
            stats.append(f'{tokens:,} tokens · {tokens / max(seconds, 1e-6):.0f} tok/s')
        if phase == 'thinking':
            say()
        note(' · '.join(stats))
        if reply.finish == 'length':
            note('Generation reached a model or server limit. Ask to continue if needed.', 'yellow')
    return reply.message(), usage, seconds, first


# ───────────────────────────── context ─────────────────────────────
def where_text():
    if in_docker():
        return ('run as root in a Docker container, working directory /work (the operator\'s folder); internet '
                + {True: 'ON', False: 'OFF', None: 'unknown'}[R.internet] + '.')
    return (f'run directly on the operator\'s machine as the operator, working directory {WORKDIR}; there is no '
            'sandbox, so be careful with anything destructive.')


def settings_text():
    """Current operator settings, phrased for the model."""
    approval = {
        'on': 'ON. The operator reviews and approves every tool call before it runs; a call may be denied.',
        'safe': 'SAFE. Tool calls that reach the internet (page reads and network commands) wait for operator '
                'approval; other calls run immediately.',
        'off': 'OFF. Tool calls run immediately without operator review.'}[S.approval]
    return ('Current harness settings (set by the operator; you cannot change them):\n'
            f'- Tools: {"on" if S.tools_enabled else "off"}\n- Commands: {where_text()}\n- Approval: {approval}\n'
            '- Subagents: ' + (subagents.describe_limits(S.subagent_limits) if S.tools_enabled
                               else 'unavailable while tools are off.') + '\n')


def base_messages():
    """The fixed system prompt, then the settings in a message of their own."""
    S.settings_shown = settings_text()
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'system', 'content': S.settings_shown}]


def add_message(content, kind='user'):
    S.messages.append({'role': 'user', 'content': content})
    log_event(kind, message=S.messages[-1])


def is_harness_note(content):
    return isinstance(content, str) and content.startswith(HARNESS_NOTE_PREFIXES)


def trim_to_limit(conversation):
    """Drop the oldest whole turns (after system + settings) until the prompt fits; return how many messages."""
    removed = 0
    while (count := token_count(conversation)) > PROMPT_LIMIT:
        turns = [i for i, message in enumerate(conversation) if message['role'] == 'user' and i >= 2]
        if len(turns) < 2:
            raise ValueError(f'This prompt needs about {count:,} tokens; the limit is {PROMPT_LIMIT:,}. '
                             'Shorten or split the last message.')
        cut = turns[max(1, len(turns) // 3)]
        removed += cut - 2
        del conversation[2:cut]
        S.ctx_tokens = 0     # the measured count no longer matches
    return removed


def fit_context():
    if token_count(S.messages) < MAX_CONTEXT:
        return
    if len(S.messages) > 3:
        compact('automatic')
    removed = trim_to_limit(S.messages)
    if removed:
        log_event('context_trim', removed=removed)
        note(f'Context: removed {removed} old messages; the transcript keeps everything.', 'yellow')


def compact(trigger):
    """Have the model write a continuation document, then restart the context from it."""
    if not ensure_online():
        raise ModelDown('The model is unavailable; compaction was not started.')
    last_user = next((m['content'] for m in reversed(S.messages)
                      if m['role'] == 'user' and not is_harness_note(m['content'])), '')
    conversation = S.messages + [
        {'role': 'tool', 'tool_call_id': call['id'],
         'content': json.dumps({'error': 'Cancelled for compaction. No action was taken.'})}
        for call in S.pending_calls[S.pending_index:]] + [{'role': 'user', 'content': COMPACTION_INSTRUCTION}]
    trim_to_limit(conversation)
    heading('Compacting context', 'bold cyan')
    # Same tools as the agent's requests, so the server can reuse the cached prefix.
    message = generate(conversation, tools=TOOLS, pausable=trigger == 'automatic', label='Compacting')[0]
    document = message.get('content') or ''
    if not document.strip() or message.get('tool_calls'):
        raise RuntimeError('Compaction did not return a plain document; the context was kept.')
    path = STATE / f'compaction-{time.strftime("%Y%m%dT%H%M%S", time.gmtime())}.md'
    path.write_text(document.rstrip() + '\n')
    previous = len(S.messages)
    cancel_pending('context compacted', append=False)
    S.messages = base_messages() + [{'role': 'user', 'content': (
        '===\nPlease continue on the task.\n\n'
        f'LAST USER MESSAGE: {last_user}\n\nCOMPACTION DOCUMENT: {document}\n===')}]
    S.pending_generation, S.ctx_tokens, S.ctx_at = True, 0, 0
    S.held = S.held or trigger == 'manual'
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
    S.transcript = str(STATE / f'{time.strftime("%Y%m%dT%H%M%S", time.gmtime())}-{uuid.uuid4().hex[:4]}.jsonl')
    S.messages = base_messages()
    S.pending_generation, S.pending_calls, S.pending_index = False, [], 0
    S.ctx_tokens = S.ctx_at = S.tool_seq = 0
    S.call_numbers = {}


def restore():
    data = backend.read_json(CHECKPOINT)
    if not data or data.get('version') != CHECKPOINT_VERSION:
        raise SystemExit(f'No conversation in {CHECKPOINT} that this version can resume. Start without --resume.')
    S.__dict__.update(data)
    S.messages[0] = {'role': 'system', 'content': SYSTEM}
    S.transcript = str(STATE / Path(S.transcript).name)
    log_event('restored', messages=len(S.messages))


# ───────────────────────────── tools ─────────────────────────────
def refresh_internet_state():
    if not in_docker():
        R.internet = True
        return
    try:
        result = backend.docker('inspect', '-f', '{{json .NetworkSettings.Networks}}', ENV['DOGMA_CONTAINER'])
        R.internet = bool(json.loads(result.stdout or '{}')) if result.returncode == 0 else R.internet
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass


def shell(args, number):
    preview = OutputPreview(number)
    try:        # an operator pause ends the command
        return backend.run_command(args['command'], args.get('timeout_seconds'), on_chunk=preview.feed, stop=lambda: (
            'Command interrupted by pause. It may have made partial changes.' if S.held else None))
    finally:
        preview.finish()


def html_to_text(raw):
    raw = re.sub(r'(?is)<(script|style|noscript|svg|head)\b.*?</\1>', ' ', raw)
    raw = re.sub(r'(?i)<br\s*/?>|</(p|div|li|h[1-6]|tr|section|article)>', '\n', raw)
    text = re.sub(r'[ \t\r\f\v]+', ' ', html.unescape(re.sub(r'(?s)<[^>]+>', ' ', raw)))
    return re.sub(r'\n\s*\n+', '\n\n', text).strip()


def read_page(args, number):
    url = args.get('url', '')
    if not isinstance(url, str) or len(url) > 4096 or not re.match(r'(?i)^https?://[^\s/]+', url):
        raise ValueError('Use a full http:// or https:// URL.')
    request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (dogma)',
                                                   'Accept': 'text/html,text/plain,application/json;q=0.9,*/*;q=0.5'})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            kind, charset = response.headers.get_content_type(), response.headers.get_content_charset() or 'utf-8'
            body, head = response.read(3_000_000), f'HTTP {response.status} {response.geturl()}'
    except urllib.error.HTTPError as exc:
        return {'exit_code': 1, 'output_tail': f'HTTP {exc.code} {exc.reason} {url}'}
    if not (kind.startswith('text/') or kind in ('application/json', 'application/xml', 'application/xhtml+xml')):
        return {'exit_code': 0, 'output_tail': f'{head}\n[{kind}: not a text page; download it with the shell tool]'}
    text = body.decode(charset, errors='replace')
    text = html_to_text(text) if 'html' in kind else text
    preview = OutputPreview(number)
    preview.feed(f'{head} · {len(text):,} characters\n'.encode())
    preview.finish()
    return {'exit_code': 0, 'output_tail': f'{head}\n{text[:PAGE_CHARS]}'
                                           + ('\n[… page truncated …]' if len(text) > PAGE_CHARS else '')}


# /approval safe asks only for calls that look like they reach the internet.
NETWORK_TOOLS = set('''curl wget aria2c axel ssh scp sftp rsync ftp lftp telnet nc ncat netcat socat nmap ping ping6
    traceroute mtr dig nslookup host whois gh hf huggingface-cli aws gcloud gsutil az rclone s3cmd kubectl helm lynx
    w3m links httpie http https xh mosh eval'''.split())
NETWORK_VERBS = {tool: set(verbs.split()) for tools, verbs in {      # network only with a fetching verb
    'git': 'clone fetch pull push remote submodule ls-remote lfs', 'pip pip3': 'install download wheel',
    'uv': 'pip add sync tool python run', 'npm pnpm yarn': 'install i add update upgrade ci publish',
    'apt apt-get dnf yum': 'install update upgrade download', 'conda mamba': 'install create update',
    'cargo': 'install add update fetch publish', 'gem': 'install update', 'go': 'get install mod',
    'docker': 'pull push login build', 'brew': 'install update upgrade', 'snap': 'install refresh',
}.items() for tool in tools.split()}
NETWORK_CODE = re.compile(r'urllib|urlopen|requests\.|httpx|aiohttp|http\.client|socket|ftplib|smtplib|paramiko|'
                          r'websocket|/dev/(?:tcp|udp)/|https?://|ftp://|wss?://|\|\s*(?:ba)?sh\b', re.IGNORECASE)


def command_uses_network(command):
    """Over-inclusive guess (a false positive only asks). Not a sandbox: obfuscation defeats it."""
    if not isinstance(command, str) or NETWORK_CODE.search(command):
        return True
    words = [word.rsplit('/', 1)[-1] for word in re.findall(r'[A-Za-z0-9_./:@+-]+', command)]
    return any(word in NETWORK_TOOLS or NETWORK_VERBS.get(word, set()) & set(words[index + 1:index + 4])
               for index, word in enumerate(words))


def call_args(call):
    try:
        args = json.loads(call['function']['arguments'] or '{}')
        return args if isinstance(args, dict) else {}
    except ValueError:
        return {}


def needs_approval(call):
    name = call['function']['name']
    if S.approval != 'safe':
        return S.approval == 'on'
    return name == 'read_page' or (name == 'shell' and command_uses_network(call_args(call).get('command')))


def call_text(call):
    """Human-readable form of a call: the command, the URL, or the JSON arguments."""
    args, key = call_args(call), {'shell': 'command', 'read_page': 'url'}.get(call['function']['name'])
    if key in args:
        return str(args[key])
    return json.dumps(args, ensure_ascii=False) if args else call['function']['arguments']


def show_call(number, call):
    name = call['function']['name']
    text = ''.join(c if c.isprintable() or c == '\n' else ascii(c)[1:-1] for c in call_text(call))
    lines = text.splitlines() or ['']
    first = clip(lines[0], max(20, shutil.get_terminal_size().columns - 8))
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
            return subagents.request_kill(STATE, args['id'], args.get('reason', ''), 'main agent', direct=True)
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
                key, typed = b'p', ''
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
            elif key.lower() in (b'y', b'n', b'p'):
                OUT.write({'y': 'yes', 'n': 'no', 'p': 'pause'}[key.decode().lower()] + '\r\n')
                return key.decode().lower()
    finally:
        R.at_prompt = False
        termios.tcsetattr(fd, termios.TCSANOW, saved)


def record_result(call, number, result, seconds):
    log_event('tool', n=number, call=call, result=result, seconds=seconds)
    S.messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps(result)})
    code, error = result.get('exit_code'), result.get('error')
    failed = bool(error) or code not in (None, 0)
    if R.turn:
        R.turn['tools'] += 1
        R.turn['failed'] += failed
    if result.get('timed_out'):
        status, style = 'timed out', 'red'
    elif error:
        status, style = str(error)[:200], 'yellow' if 'denied' in error else 'red'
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
    S.held, R.soft_pause = S.held or R.soft_pause, False


def pause_now():
    S.held, R.soft_pause = True, False


# ───────────────────────────── subagents ─────────────────────────────
def spawn_subagent(args):
    """Wait for the worker's acknowledgement, then let the main agent continue."""
    started = subagents.start(STATE, args, limit=S.subagent_limits[0],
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
                item = subagents.load(STATE, job_id)[1]
                if item.get('accepted'):
                    note(f'Accepted · log {item["log"]} · report delivered when ready', 'cyan')
                    return {'id': job_id, 'status': 'accepted',
                            'report_delivery': 'automatically at the next safe boundary', 'effort': 40,
                            'warning_context': int(MAX_CONTEXT * 0.75), 'max_work_context': MAX_CONTEXT}
                if item.get('state') in TERMINAL:
                    return {'id': job_id, 'error': item.get('report') or
                            f'Subagent ended with state {item["state"]} before accepting.'}
                time.sleep(0.25)
    except Abort:
        subagents.stop(STATE, job_id, 'Spawn cancelled before acknowledgement.')
        raise


def watch_subagents():
    """Background: notice finished workers and check-in replies; wake the idle prompt for them."""
    while True:
        active = 0
        try:
            for _, item in [] if R.report_ready.is_set() else subagents.manifests(STATE):
                if item['id'] in S.reports_delivered:
                    continue
                ready = item.get('state') in TERMINAL
                if not ready:
                    active += 1
                    dead = not subagents.alive(item.get('pid'))
                    current = subagents.status(item)
                    checkin = (current.get('checkin_response') or {}).get('id')
                    ready = dead or current.get('state') in TERMINAL or bool(
                        checkin and checkin not in S.checkins_delivered)
                    # A killed worker that never reports is hard-stopped after 5 minutes.
                    if (not ready and not S.held and item.get('kill_requested_at')
                            and time.time() - item['kill_requested_at'] > 300):
                        subagents.stop(STATE, item['id'], 'Killed; the worker did not report within 5 minutes.')
                        ready = True
                if ready:
                    R.report_ready.set()
                    if R.at_prompt and not R.working and not S.held:
                        os.kill(os.getpid(), signal.SIGUSR1)
                    break
            if not R.report_ready.is_set():
                R.subagents_active = active
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(1 if active else 2)


def sync_pause():
    """Freeze or thaw all workers (and the container in Docker mode) to match S.held."""
    with R.pause_lock:
        target = (S.held, tuple(item['id'] for _, item in subagents.manifests(STATE)
                                if item.get('state') not in TERMINAL))
        if R.pause_applied != target:
            subagents.set_paused(STATE, S.held)
            R.pause_applied = target


def pause_sync_loop():
    """Background: also applies the pause state to workers started since."""
    shown = None
    while True:
        try:
            sync_pause()
            shown = None
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            if str(exc) != shown:
                note(f'[{exc}]', 'red')
            shown = str(exc)
            time.sleep(1)
        time.sleep(0.2)


def deliver_reports():
    """Add finished reports and check-in replies to the context; return how many."""
    if not R.report_ready.is_set():
        return 0
    R.report_ready.clear()
    delivered = 0
    for item in subagents.poll_jobs(STATE):
        job, checkin = item['id'], item.get('checkin_response') or {}
        if checkin.get('id') and checkin['id'] not in S.checkins_delivered:
            add_message(f'[Subagent {job} check-in response]\n{checkin.get("response") or "No check-in response."}\n'
                        '[End check-in]', 'subagent_checkin')
            S.checkins_delivered.append(checkin['id'])
            item['delivered_checkin_id'] = checkin['id']
            backend.write_json(subagents.root(STATE) / f'{job}.json', item)
            delivered += 1
            note(f'Subagent {job} check-in received.', 'cyan')
        if item.get('state') in TERMINAL and job not in S.reports_delivered:
            add_message(f'[Subagent {job} finished: {item["state"]}]\n'
                        f'{item.get("report") or "No report was produced."}\n[End subagent report]', 'subagent_report')
            S.reports_delivered.append(job)
            delivered += 1
            note(f'Subagent {job} finished ({item["state"]}); report added to context.', 'cyan')
    save()
    return delivered


def show_subagents():
    jobs = subagents.poll_jobs(STATE)
    running = sum(item.get('state') not in TERMINAL for item in jobs)
    heading('Subagents')
    note(f'Setting {limits_label()} · {running} running at top level · tree cap {subagents.MAX_WORKERS} workers'
         f' · logs in {subagents.root(STATE)}')
    if not jobs:
        note('None started.')
    for item in jobs[-12:]:
        for node in subagents.tree(item)[:1 if item.get('state') in TERMINAL else None]:
            node = {**node, **item} if node['depth'] == 0 else node
            killing = ' · kill requested' if node['kill'] and node['state'] not in TERMINAL else ''
            say(f'  {"    " * node["depth"]}{"└ " * bool(node["depth"])}{node["id"]} · {node["state"]}{killing} · '
                f'{node.get("tokens_used") or 0:,} tokens')


# ───────────────────────────── the agent loop ─────────────────────────────
def generation_step():
    deliver_reports()
    if settings_text() != S.settings_shown:     # changed settings reach the model here, never mid tool sequence
        S.settings_shown = settings_text()
        add_message('[Harness settings changed by the operator]\n' + S.settings_shown, 'settings_note')
    fit_context()
    message, usage, seconds, ttft = generate(S.messages, tools=TOOLS, pausable=True)
    S.messages.append(message)
    log_event('assistant', message=message, usage=usage, seconds=seconds, ttft_seconds=ttft)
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
    if any(hint in (message.get('content') or '') for hint in TOOL_MARKUP_HINTS):
        # The model wrote tool-call markup as plain text and no call was parsed.
        if R.malformed < MALFORMED_RETRY_LIMIT:
            R.malformed += 1
            add_message(MALFORMED_TOOL_ERROR)
            note(f'Malformed tool call: error returned to the model ({R.malformed}/{MALFORMED_RETRY_LIMIT}).',
                 'yellow')
            pause_at_boundary()
            return True
        note(f'Malformed tool call repeated {MALFORMED_RETRY_LIMIT} times; stopping for you.', 'red')
    R.malformed = 0
    S.pending_generation = False
    return False


def step():
    """One unit of work. False when the agent's turn is over."""
    if S.pending_index < len(S.pending_calls):
        run_next_call()
        return True
    if S.pending_generation and generation_step():
        return True
    if deliver_reports():       # a report that arrived meanwhile starts another generation
        S.pending_generation = True
        pause_at_boundary()
    return S.pending_generation


def run():
    """Drive the agent until its turn ends, the operator pauses, or the model fails."""
    if not ensure_online():
        return
    R.turn = R.turn or {'start': time.monotonic(), 'tools': 0, 'failed': 0, 'tokens': 0}
    R.working, finished = True, False
    R.keywatch.start()
    try:
        while not S.held and not finished:
            try:
                finished = not step()
            except Abort as abort:
                if abort.message is None:
                    raise
                steer(abort.message)
            finally:
                save()
    finally:
        R.working = R.soft_pause = False
        R.keywatch.stop()
    if finished:
        turn, R.turn = R.turn, None
        seconds = time.monotonic() - turn['start']
        duration = f'{seconds / 60:.0f}m{seconds % 60:02.0f}s' if seconds >= 60 else f'{seconds:.1f}s'
        failed = f' ({turn["failed"]} failed)' if turn['failed'] else ''
        console.rule(Text(f'turn done · {turn["tools"]} tool calls{failed} · {duration} · '
                          f'{turn["tokens"]:,} tokens out · ctx {context_label()}', style='dim'), style='dim')
    elif S.held:
        note(PAUSED_NOTE, 'yellow')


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
    S.held = R.soft_pause = False
    save()
    with activity('Resuming'):
        try:
            sync_pause()
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            note(f'[{exc}]', 'red')


def hold():
    """The pause prompt inside a running step."""
    with R.keywatch.released():
        note(PAUSED_NOTE, 'yellow')
        while S.held:
            result = safe_handle(prompt_input())
            if result is CONTINUE:
                resume()
                note('Continuing.')
            elif isinstance(result, str):
                raise Abort(message=result)


class KeyWatch:
    """While the agent works: Esc queues a pause for after the next tool result; a second Esc
    (pressed together or later) pauses at once. Prompts get the normal terminal back."""
    def __init__(self):
        self.fd = sys.stdin.fileno()
        self.saved = termios.tcgetattr(self.fd) if os.isatty(self.fd) else None
        self.stop_event, self.thread = threading.Event(), None

    def key(self, wait):
        return os.read(self.fd, 1) if select.select([self.fd], [], [], wait)[0] else None

    def start(self):
        if self.saved is None or self.thread:
            return
        tty.setcbreak(self.fd, termios.TCSANOW)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def watch(self):
        while not self.stop_event.is_set():
            key = self.key(0.05)
            if key == b'':      # stdin closed
                return
            if key == b'\x03':
                pause_now()
            if key != b'\x1b':
                continue
            following = self.key(0.4)       # a second Esc, or the rest of an arrow / function key
            if following in (b'[', b'O'):
                while self.key(0.02):
                    pass
            elif following == b'\x1b' or R.soft_pause or S.held:
                pause_now()
            else:
                R.soft_pause = True

    def stop(self):
        if self.thread:
            self.stop_event.set()
            self.thread.join(timeout=0.6)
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
COMMANDS = {}
HELP = [('Esc', 'pause after the next tool output (agent context unchanged); Enter continues'),
        ('Esc Esc / Ctrl-C', 'pause now, mid-stream or mid-command (subagents freeze too)'),
        ('(text)', 'send a message; while paused it steers the agent'),
        ('Enter', 'continue a paused or unfinished turn')]


def command(usage, text):
    """Register a /command: its handler returns a message for the agent, or None when it is done."""
    def register(function):
        COMMANDS[usage.split()[0]] = function
        HELP.append((usage, text))
        return function
    return register


def complete_command(text, index):
    prefix, matches = readline.get_line_buffer()[:readline.get_endidx()], []
    for usage, _ in HELP if prefix.startswith('/') else []:
        name, _, argument = usage.partition(' ')
        options = [f'{name} {option}' for option in argument.split('|')] if '|' in argument else [
            name + ' ' * bool(argument and not argument.startswith('['))]
        matches += [option[readline.get_begidx():] for option in options if option.startswith(prefix)]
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


def handle_input(text):
    """CONTINUE, a message for the agent, or None when handled here."""
    if text in ('', '/resume', '/continue'):
        return CONTINUE
    if not text.startswith('/'):
        return text
    name, _, rest = text.partition(' ')
    if name not in COMMANDS:
        return note(f'Unknown command {name}. /help lists commands.', 'yellow')
    return COMMANDS[name](rest.strip())


def safe_handle(text):
    """handle_input, reporting command errors and Ctrl-C instead of raising them."""
    try:
        return handle_input(text)
    except KeyboardInterrupt:
        note('Cancelled.', 'yellow')
    except (ValueError, RuntimeError, OSError, KeyError, subprocess.TimeoutExpired) as exc:
        note(f'[{type(exc).__name__}: {exc}]', 'red')


def choose(value, options, name):
    if value not in options:
        raise ValueError(f'Use {name} {"|".join(options)}.')
    return value


@command('/help', 'this list')
def cmd_help(_):
    heading('Commands')
    for usage, text in HELP:
        console.print(Text.assemble(('  ' + usage.ljust(24), 'bold'), (text, 'dim')))


@command('/summarize', 'high-level summary of the context by a separate request (not added to it)')
def cmd_summarize(_):
    parts = []       # the model's current context as labelled text: no system prompt, no thinking
    for message in S.messages:
        role, content = message['role'], message.get('content') or ''
        if role == 'user':
            parts.append(f'[{"HARNESS" if is_harness_note(content) else "OPERATOR"}]\n{content}')
        elif role == 'assistant':
            parts += [f'[AGENT]\n{content.strip()}'] * bool(content.strip())
            parts += [f'[TOOL CALL #{S.call_numbers.get(call["id"], "?")}: {call["function"]["name"]}]\n'
                      f'{call_text(call)}' for call in message.get('tool_calls') or []]
        elif role == 'tool':
            result = json.loads(content)
            if 'output_tail' in result:
                content = (f'exit {result.get("exit_code")}' + ' (timed out)' * bool(result.get('timed_out'))
                           + (f' · {result["error"]}' if result.get('error') else '') + '\n' + result['output_tail'])
            parts.append(f'[TOOL RESULT #{S.call_numbers.get(message.get("tool_call_id"), "?")}]\n{content}')
    if not parts:
        return note('Nothing to summarize yet.')
    if not ensure_online():
        return
    note('Summarizing the context in a separate request (Ctrl-C cancels)…')
    message, usage, seconds, _ = generate(
        [{'role': 'system', 'content': SUMMARY_SYSTEM},
         {'role': 'user', 'content': SUMMARY_REQUEST.format(log='\n\n'.join(parts))}],
        effort=40, show=False, label='Summarizing')
    text = (message.get('content') or '').strip() or '(The summarizer returned nothing.)'
    console.print(Panel(Markdown(text), title='Summary', title_align='left', border_style='cyan', padding=(0, 1)))
    note(f'{seconds:.0f}s · read {usage.get("prompt_tokens", 0):,} tokens · '
         f'wrote {usage.get("completion_tokens", 0):,}')


@command('/show N', 'full command and output of tool call #N')
def cmd_show(value):
    event = next((e for e in read_transcript() if e.get('kind') == 'tool' and str(e.get('n')) == value), None)
    if event is None:
        return note(f'No tool call #{value} in this transcript. Use /show N.', 'yellow')
    call, result = event['call'], event['result']
    heading(f'#{value} {call["function"]["name"]} · {event.get("seconds", 0):.1f}s', 'yellow')
    say(call_text(call), 'bold')
    if 'output_tail' in result:
        note(f'exit {result.get("exit_code")}' + ' · timed out' * bool(result.get('timed_out'))
             + (f' · {result["error"]}' if result.get('error') else ''))
        say(result['output_tail'].rstrip() or '(no output)')
    else:
        say(json.dumps(result, indent=2, ensure_ascii=False))


def first_line(text, width=70):
    return clip(next((line.strip() for line in str(text or '').splitlines() if line.strip()), ''), width)


@command('/timeline [N]', 'one line per event, last N (default 30)')
def cmd_timeline(value):
    limit, rows = int(value) if value.isdecimal() else 30, []
    for event in read_transcript():
        kind, stamp = event.get('kind'), time.strftime('%H:%M:%S', time.localtime(event.get('time', 0)))
        if kind == 'user':
            content = event['message']['content']
            who = 'harness' if is_harness_note(content) else 'operator'
            rows.append((stamp, who, first_line(content, 90), 'blue'))
        elif kind == 'assistant':
            message, calls = event['message'], len(event['message'].get('tool_calls') or [])
            parts = [f'{(event.get("usage") or {}).get("completion_tokens", "?")} tok',
                     f'{calls} call{"s" * (calls > 1)}' * bool(calls), first_line(message.get('content'))]
            rows.append((stamp, 'agent', ' · '.join(filter(None, parts)), 'green'))
        elif kind == 'tool':
            code, error = event['result'].get('exit_code'), event['result'].get('error')
            status = 'error' if error else f'exit {code}' if code is not None else 'ok'
            rows.append((stamp, f'#{event.get("n", "?")}', f'{status} · {event.get("seconds", 0):.1f}s · '
                         f'{first_line(call_text(event["call"]))}', 'red' if error or code else 'yellow'))
        elif kind in ('subagent_report', 'subagent_checkin', 'context_compacted', 'context_trim',
                      'interrupted_response', 'settings_note', 'restored', 'session_started'):
            detail = str(event.get('error') or event.get('trigger') or '')
            rows.append((stamp, kind.replace('_', ' '), detail, 'magenta'))
    heading(f'Timeline · last {min(limit, len(rows))} of {len(rows)} events')
    for stamp, who, text, style in rows[-limit:]:
        console.print(Text.assemble((f'  {stamp} ', 'dim'), (who.ljust(10), style), (text, '')), soft_wrap=True)


@command('/status', 'settings, model, pending work, transcript path')
def cmd_status(_):
    check_model()
    refresh_internet_state()
    heading('Status')
    status_line()
    note(f'Model {model_name()} · {"online" if R.online else "unavailable"} · {backend.base_url()}')
    if backend.is_openrouter() and R.online:
        info = backend.request('/key').get('data') or {}
        note(f'OpenRouter key usage ${info.get("usage", 0):.4f}'
             + (f' of ${info["limit"]:.2f} limit' if info.get('limit') else ''))
    note(f'Pending: generation {S.pending_generation} · tool calls {len(S.pending_calls) - S.pending_index}'
         f' · {len(S.messages)} messages · {S.tool_seq} tool calls so far')
    note(f'Commands {where_text()}')
    note(f'Autocompaction at {MAX_CONTEXT:,} tokens · transcript {S.transcript}')


@command('/context', 'prompt token count (last server count + estimate)')
def cmd_context(_):
    note(f'about {token_count(S.messages):,} prompt tokens (last server count + estimate) · autocompaction at '
         f'{MAX_CONTEXT:,}')


@command('/effort N', 'reasoning effort 0-100 (0 off · 1-33 low · 34-66 medium · 67-100 high)')
def cmd_effort(value):
    if value:
        if not value.isdecimal() or int(value) > 100:
            raise ValueError('Use /effort N with N from 0 to 100.')
        S.effort = int(value)
        save()
    note(f'Reasoning effort {effort_label()} · levels: 0 off · 1-33 low · 34-66 medium · 67-100 high')


@command('/approval on|safe|off', 'on: ask for every call · safe: only internet-facing calls · off: never')
def cmd_approval(value):
    if value:
        S.approval = choose(value, ('on', 'safe', 'off'), '/approval')
        save()
    note({'on': 'Approval on: every tool call asks first.',
          'safe': 'Approval safe: only internet-facing calls and page reads ask first.',
          'off': 'Approval off: every tool call runs automatically.'}[S.approval])


@command('/tools on|off', 'allow or deny all tool calls')
def cmd_tools(value):
    S.tools_enabled = choose(value, ('on', 'off'), '/tools') == 'on'
    save()
    status_line()


@command('/subagents [x,y,..]', 'show the tree, or set: x at once, each may run y, ...; [0] off · '
         '"/subagents stop ID" hard-stops one now (no report)')
def cmd_subagents(rest):
    if not rest:
        show_subagents()
    elif rest.startswith('kill '):
        cmd_kill(rest[5:])
    elif rest.startswith('stop '):
        item = subagents.load(STATE, rest[5:].strip())[1]
        if not item or item.get('state') in TERMINAL:
            return note('No such running subagent.', 'yellow')
        subagents.stop(STATE, item['id'], 'Stopped by the operator.')
        note(f'Stopped subagent {item["id"]}.')
    else:
        S.subagent_limits = subagents.parse_limits(rest)
        save()
        note(f'Subagents {limits_label()}. Applies to new spawns; running workers keep their nesting.')


@command('/kill ID [reason]', 'stop an agent in the tree; its subagents first, then it writes a final report')
def cmd_kill(rest):
    job_id, _, reason = rest.strip().partition(' ')
    result = subagents.request_kill(STATE, job_id, reason or 'Stopped by the operator.', 'operator')
    note(result.get('error') or f'Kill sent to {job_id}: {backend.KILL_THINKING_TOKENS:,} thinking tokens, then a '
         'forced report.', 'yellow' if result.get('error') else 'dim')


@command('/pause', 'pause while idle (freezes subagents and the container)')
def cmd_pause(_):
    S.held = True
    save()
    with activity('Pausing'):
        sync_pause()
    status_line()


@command('/compact', 'have the model write a continuation document and restart the context from it')
def cmd_compact(_):
    if len(S.messages) <= 2:
        return note('No conversation to compact.')
    raise Abort(action=lambda: compact('manual'))


@command('/new', 'fresh conversation and transcript, paused')
def cmd_new(_):
    def reset():
        jobs = [item for _, item in subagents.manifests(STATE)]
        S.reports_delivered = [item['id'] for item in jobs]       # earlier workers do not report into the new one
        S.checkins_delivered = [item['checkin_response']['id'] for item in jobs if item.get('checkin_response')]
        R.report_ready.clear()
        R.turn, S.held = None, True
        fresh_conversation()
        save()
        log_event('session_started', fresh=True)
        note('New conversation and transcript; paused. Pending work was discarded.')
    raise Abort(action=reset)


@command('/paste', 'multiline input; finish with .send (or end lines with \\)')
def cmd_paste(_):
    note('Paste your message. Finish with .send on its own line.')
    lines = []
    while (line := input('\001\033[2m\002  │ \001\033[0m\002')) != '.send':
        lines.append(line)
    note(f'{len(lines)} lines · {sum(map(len, lines)):,} characters')
    return '\n'.join(lines) or None


@command('/standby-file PATH', 'send a file as a message with tools denied for that turn')
def cmd_standby(path):
    text = Path(path).read_text()
    R.next_allow_tools = False
    note(f'Sending {path} ({len(text):,} characters) with tools denied for this turn.')
    return text


@command('/model NAME', 'switch model (same endpoint)')
def cmd_model(value):
    if value:
        ENV['DOGMA_MODEL'] = value
    note(f'Model {model_name()} (new subagents use it too)')


@command('/setup', 'enter a new OpenRouter key / server and model')
def cmd_setup(_):
    config = setup()
    use_endpoint(config['base_url'], config.get('api_key'), config.get('model'))
    cmd_reconnect('')
    note(f'Now using {model_name()} at {backend.base_url()}')


@command('/internet on|off', 'Docker mode: connect or disconnect the container from the network')
def cmd_internet(value):
    if not in_docker():
        return note('Commands run directly on this machine and use its network; /internet applies in Docker mode.')
    refresh_internet_state()
    if value and (choose(value, ('on', 'off'), '/internet') == 'on') != bool(R.internet):
        result = backend.docker('network', 'connect' if value == 'on' else 'disconnect', 'bridge',
                                ENV['DOGMA_CONTAINER'])
        if result.returncode:
            raise RuntimeError(result.stderr.strip()[:300])
        refresh_internet_state()
    note(f'Container internet {internet_label()}')


@command('/reconnect', 'retry the model connection')
def cmd_reconnect(_):
    note('Model online.' if check_model() else f'Model unavailable: {R.error}', 'green' if R.online else 'red')


@command('/clear', 'clear the screen')
def cmd_clear(_):
    banner()


@command('/quit', 'exit (state is saved; start with --resume to continue)')
def cmd_quit(_):
    raise SystemExit(0)


COMMANDS['/exit'] = cmd_quit


def main_loop():
    while True:
        try:
            result = safe_handle(prompt_input())
            if result is CONTINUE:
                if S.held:
                    resume()
                run() if pending_work() else note('Nothing pending. Type a message.')
            elif isinstance(result, str):
                send(result)
        except ReportWake:       # a subagent report arrived at the idle prompt
            if deliver_reports():
                S.pending_generation = True
                save()
                note('Subagent report saved while paused. Enter continues.', 'cyan') if S.held else run()
        except Abort as abort:
            if abort.action:
                abort.action()
            elif abort.message:
                send(abort.message)
        except ModelDown as exc:
            check_model()
            note(f'[{exc}] Saved; nothing was replayed. Enter retries{"" if R.online else " after /reconnect"}.', 'red')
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
        R.draft = readline.get_line_buffer() or R.draft
        OUT.write('\n')
        raise ReportWake


def start_sandbox():
    """Commands run in the working folder, or in a Docker container if the operator says y (or --sandbox docker)."""
    mode = OPTS.sandbox
    if mode == 'ask':
        answer = input('Create a Docker container to run commands in? [y/N] ').strip().lower()
        mode = 'docker' if answer in ('y', 'yes') else 'local'
    try:
        ready = mode == 'docker' and bool(shutil.which('docker')) and not backend.docker('info', timeout=10).returncode
    except (OSError, subprocess.TimeoutExpired):
        ready = False
    if mode == 'docker' and not ready:
        problem = 'Docker is not available (not installed, not running, or no permission)'
        if OPTS.sandbox == 'docker':
            raise SystemExit(f'dogma: {problem}.')
        print(f'{problem}; commands will run in this folder.')
    ENV['DOGMA_SANDBOX'] = 'docker' if ready else 'local'
    if ready:
        name = f'dogma-{uuid.uuid4().hex[:8]}'
        result = backend.docker('run', '-d', '--rm', '--name', name, '-v', f'{WORKDIR}:/work', '-w', '/work',
                                OPTS.image, 'sleep', 'infinity', timeout=600)
        if result.returncode:
            raise SystemExit('dogma: could not start the Docker container:\n' + result.stderr.strip())
        ENV['DOGMA_CONTAINER'] = name


def cleanup():
    R.keywatch.stop()
    BAR.stop()
    try:
        S.held = False
        subagents.set_paused(STATE, False)
        for _, item in subagents.manifests(STATE):
            subagents.stop(STATE, item['id'], 'The harness exited.')
    except Exception:
        pass
    if ENV.get('DOGMA_CONTAINER'):
        backend.docker('rm', '-f', ENV['DOGMA_CONTAINER'])


def main():
    start_sandbox()
    check_model()
    refresh_internet_state()
    if OPTS.resume:
        restore()        # a setting changed by a flag reaches the model as a note at its next generation
    S.tools_enabled = S.tools_enabled and not OPTS.tools_off
    S.approval, S.subagent_limits = OPTS.approval or S.approval, OPTS.subagents or S.subagent_limits
    S.effort = S.effort if OPTS.effort is None else OPTS.effort
    if not OPTS.resume:
        fresh_conversation()
    S.held = S.held or OPTS.paused or not R.online
    save()
    log_event('session_started', fresh=not OPTS.resume, held=S.held)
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
    banner()
    BAR.start()
    if OPTS.resume:
        note(f'Restored {len(S.messages)} messages. Nothing was replayed.')
    if not R.online:
        note(f'Model unavailable ({R.error}). /reconnect retries; /setup changes the key or server.', 'red')
    main_loop()


if __name__ == '__main__':
    main()
