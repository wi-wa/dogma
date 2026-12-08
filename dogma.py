#!/usr/bin/env python3
"""dogma: a small terminal agent harness for OpenAI-compatible chat models.

The model gets two tools, `shell` and `read_page`. Shell commands run in the folder you start dogma from, and you
approve each one (or, if you answer y at startup, in a throwaway Docker container). It works with any server that
speaks the OpenAI chat completions API with tool calls (vLLM, SGLang, llama.cpp server, ...) and with OpenRouter.

  python dogma.py                                          # first run: asks for an OpenRouter key and a model
  python dogma.py --base-url http://localhost:8000/v1      # self-hosted server (model auto-detected)
  python dogma.py --setup                                  # change the saved key / model

Type /help inside for commands. Ctrl-C interrupts the model or a running command and returns to the prompt.
"""
import argparse
import getpass
import codecs
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import platform
import re
import readline  # noqa: F401  (line editing and history for input())
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

from rich.console import Console
from rich.live import Live
from rich.markdown import Heading, Markdown
from rich.text import Text

VERSION = '0.1.0'
OPENROUTER_URL = 'https://openrouter.ai/api/v1'
EFFORTS = ('off', 'low', 'medium', 'high')
OUTPUT_LIMIT = 16_000        # characters of tool output the model sees (head + tail)
PAGE_LIMIT = 12_000          # characters of page text read_page returns
PREVIEW_LINES = 8
USER_AGENT = f'dogma/{VERSION}'
CONFIG = Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config') / 'dogma' / 'config.json'

SYSTEM_PROMPT = 'You are a research agent.'

TOOLS = [
    {'type': 'function', 'function': {
        'name': 'shell',
        'description': 'Run a bash command in the working directory and return its exit code and output '
                       '(stdout and stderr combined; long output is truncated to its start and end). Use it to '
                       'inspect files, run code, install packages and download data.',
        'parameters': {'type': 'object', 'properties': {
            'command': {'type': 'string', 'description': 'The bash command to run.'},
            'timeout_seconds': {'type': 'integer', 'description': 'Time limit (default 120, max 1800).'}},
            'required': ['command']}}},
    {'type': 'function', 'function': {
        'name': 'read_page',
        'description': 'Fetch a web page (http or https) and return its readable text (HTML is converted to '
                       'plain text; long pages are truncated).',
        'parameters': {'type': 'object', 'properties': {
            'url': {'type': 'string', 'description': 'The page URL.'}},
            'required': ['url']}}},
]

console = Console(highlight=False)


def say(text='', style=None):
    console.print(text, style=style, markup=False, highlight=False)


def note(text, style='dim'):
    say(text, style)


# ───────────────────────────── settings and state ─────────────────────────────
def load_config():
    try:
        return json.loads(CONFIG.read_text())
    except (OSError, ValueError):
        return {}


def save_config(config):
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG.with_suffix('.tmp')
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)   # the key file is private to you
    with os.fdopen(fd, 'w') as f:
        json.dump(config, f, indent=1)
    tmp.replace(CONFIG)


def setup():
    """Interactive first-run setup: OpenRouter key + model, or a self-hosted server URL."""
    say('\ndogma setup', 'bold cyan')
    say('  1) OpenRouter (paste an API key from https://openrouter.ai/keys)\n'
        '  2) A self-hosted OpenAI-compatible server (vLLM, SGLang, llama.cpp, ...)')
    choice = ''
    while choice not in ('1', '2'):
        choice = input('Choose 1 or 2 [1]: ').strip() or '1'
    config = {}
    if choice == '1':
        key = ''
        while not key:
            key = getpass.getpass('OpenRouter API key (input hidden): ').strip()
        model = ''
        while not model:
            model = input('Model (an OpenRouter model id, e.g. qwen/qwen3-235b-a22b): ').strip()
        config = {'base_url': OPENROUTER_URL, 'api_key': key, 'model': model}
    else:
        url = input('Server base URL [http://localhost:8000/v1]: ').strip() or 'http://localhost:8000/v1'
        key = getpass.getpass('API key, if the server needs one (Enter for none): ').strip()
        model = input('Model name (Enter to use the server\'s first model): ').strip()
        config = {'base_url': url}
        if key:
            config['api_key'] = key
        if model:
            config['model'] = model
    save_config(config)
    say(f'Saved to {CONFIG} (readable only by you).\n', 'green')
    return config


def parse_args():
    p = argparse.ArgumentParser(description='dogma: a terminal agent harness for OpenAI-compatible models.')
    p.add_argument('--base-url', help='OpenAI-compatible API base URL (default: saved setup, $DOGMA_BASE_URL, '
                                      'or OpenRouter with --openrouter)')
    p.add_argument('--openrouter', action='store_true', help='use OpenRouter (key from $OPENROUTER_API_KEY or setup)')
    p.add_argument('--api-key', help='API key (default: saved setup, $DOGMA_API_KEY or $OPENROUTER_API_KEY)')
    p.add_argument('--model', help='model name (default: saved setup or $DOGMA_MODEL; a self-hosted server\'s '
                                   'first model if omitted)')
    p.add_argument('--setup', action='store_true', help='enter (or change) the saved OpenRouter key / server and model')
    p.add_argument('--effort', choices=EFFORTS, default='medium', help='reasoning effort (default medium)')
    p.add_argument('--sandbox', choices=('ask', 'docker', 'local'), default='ask',
                   help='where shell commands run: ask at startup (default), docker (a throwaway container), or '
                        'local (directly in the working directory, no isolation)')
    p.add_argument('--image', default='python:3.12-slim', help='Docker image for the sandbox')
    p.add_argument('--workdir', default='.',
                   help='working directory (default: the current folder); mounted at /work in Docker')
    p.add_argument('--approval', choices=('on', 'off'), default='on', help='ask before each tool call (default on)')
    p.add_argument('--max-steps', type=int, default=100, help='model calls per user message before pausing')
    p.add_argument('--max-tokens', type=int, default=None, help='max output tokens per model call')
    p.add_argument('--temperature', type=float, default=None, help='sampling temperature (server default if unset)')
    p.add_argument('--system', default=None, help='file with a custom system prompt')
    p.add_argument('--session', default='.dogma/session.json', help='where the conversation is saved')
    p.add_argument('--resume', action='store_true', help='continue the saved conversation')
    p.add_argument('--no-bar', action='store_true', help='no status bar at the bottom of the terminal')
    p.add_argument('--version', action='version', version=f'dogma {VERSION}')
    a = p.parse_args()

    config = load_config()
    env_url, env_model = os.environ.get('DOGMA_BASE_URL'), os.environ.get('DOGMA_MODEL')
    if a.setup or (not config and not a.base_url and not env_url and not a.openrouter):
        config = setup()
    if a.openrouter:
        a.base_url = a.base_url or OPENROUTER_URL
    a.base_url = (a.base_url or env_url or config.get('base_url') or OPENROUTER_URL).rstrip('/')
    openrouter = 'openrouter.ai' in a.base_url
    same_target = config.get('base_url', '').rstrip('/') == a.base_url
    a.api_key = (a.api_key or (config.get('api_key') if same_target else None)
                 or (os.environ.get('OPENROUTER_API_KEY') if openrouter else os.environ.get('DOGMA_API_KEY')))
    a.model = a.model or env_model or (config.get('model') if same_target else None)
    if openrouter and not a.api_key:
        sys.exit('dogma: OpenRouter needs an API key: run with --setup, set OPENROUTER_API_KEY, or pass --api-key.')
    if openrouter and not a.model:
        sys.exit('dogma: OpenRouter needs a model: run with --setup or pass --model (e.g. qwen/qwen3-235b-a22b).')
    return a


class State:
    """What survives /quit and --resume."""
    def __init__(self, args):
        self.messages = []
        self.effort = args.effort
        self.approval = args.approval
        self.model = args.model
        self.tool_count = 0
        self.last_prompt_tokens = 0
        self.total_output_tokens = 0

    def to_dict(self):
        return {'version': 1, 'saved_at': datetime.now(timezone.utc).isoformat(), **self.__dict__}

    def load(self, data):
        for key in ('messages', 'effort', 'approval', 'model', 'tool_count', 'last_prompt_tokens',
                    'total_output_tokens'):
            if key in data:
                setattr(self, key, data[key])


# ───────────────────────────── status bar ─────────────────────────────
class StatusBar:
    """The bottom terminal row shows live status; output scrolls in the rows above it."""
    FRAMES = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'

    def __init__(self, enabled, text_fn):
        self.enabled = enabled and sys.stdout.isatty()
        self.text_fn = text_fn
        self.rows = self.cols = 0
        self.shown = None
        self.lock = threading.Lock()

    def start(self):
        if not self.enabled or not self.setup(first=True):
            self.enabled = False
            return
        # No SIGWINCH handler: replacing readline's own handler makes it wrap input at the old width.
        threading.Thread(target=self.loop, daemon=True).start()

    def setup(self, first=False):
        cols, rows = shutil.get_terminal_size()
        if rows < 6:
            return False
        old = '' if first or not self.rows else f'\0337\033[{self.rows};1H\033[2K\0338'
        self.cols, self.rows, self.shown = cols, rows, None
        sys.stdout.write(old + ('\n\033[1A' if first else '') + f'\0337\033[1;{rows - 1}r\0338')
        sys.stdout.flush()
        return True

    def render(self):
        plain = ' ' + self.text_fn()
        if len(plain) >= self.cols:
            plain = plain[:self.cols - 1]
        return f'\033[48;5;236m\033[37m{plain}{" " * max(0, self.cols - len(plain))}\033[0m'

    def loop(self):
        while True:
            time.sleep(0.25)
            try:
                with self.lock:
                    if tuple(shutil.get_terminal_size()) != (self.cols, self.rows) and not self.setup():
                        continue
                    text = self.render()
                    if text != self.shown:
                        sys.stdout.write(f'\0337\033[{self.rows};1H\033[2K{text}\0338')
                        sys.stdout.flush()
                        self.shown = text
            except Exception:
                pass

    def stop(self):
        if self.enabled and self.rows:
            sys.stdout.write(f'\0337\033[r\033[{self.rows};1H\033[2K\0338')
            sys.stdout.flush()


# ───────────────────────────── rendering ─────────────────────────────
class LeftHeading(Heading):
    def __rich_console__(self, console, options):
        self.text.justify = 'left'
        self.text.stylize('bold underline' if self.tag == 'h1' else 'bold')
        yield self.text


Markdown.elements['heading_open'] = LeftHeading


class AnswerView:
    """Streams Markdown: finished blocks print once; the open block is shown live."""
    def __init__(self):
        self.buffer, self.live, self.refreshed = '', None, 0.0

    def feed(self, text):
        self.buffer += text
        while (cut := self._block_end()) is not None:
            self._commit(self.buffer[:cut])
            self.buffer = self.buffer[cut:]
        if time.monotonic() - self.refreshed > 0.08:
            self._refresh()

    def _block_end(self):
        fence, offset = None, 0
        for line in self.buffer.splitlines(keepends=True):
            if not line.endswith('\n'):
                return None
            offset += len(line)
            stripped = line.strip()
            if fence and stripped.startswith(fence):
                return offset
            if not fence and stripped.startswith(('```', '~~~')):
                fence = stripped[:3]
            elif not fence and not stripped:
                return offset
        return None

    def _refresh(self):
        self.refreshed = time.monotonic()
        if not self.buffer.strip():
            return
        if self.live is None:
            self.live = Live(console=console, auto_refresh=False, transient=True, vertical_overflow='visible')
            self.live.start()
        self.live.update(Markdown(self.buffer), refresh=True)

    def _commit(self, block):
        self.suspend()
        if block.strip():
            console.print(Markdown(block))
            console.print()

    def suspend(self):
        if self.live is not None:
            self.live.stop()
            self.live = None

    def finish(self):
        self._commit(self.buffer)
        self.buffer = ''


class OutputPreview:
    """Shows the first lines of tool output as they arrive and the last lines at the end."""
    def __init__(self):
        self.partial, self.total, self.shown = '', 0, 0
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
            note(f'  │ … {remaining - 3} more lines')
        for line in list(self.last)[-min(remaining, 3):] if remaining > 0 else []:
            self._line(line)


# ───────────────────────────── model client ─────────────────────────────
class Client:
    def __init__(self, args):
        self.base_url, self.api_key, self.openrouter = args.base_url, args.api_key, 'openrouter.ai' in args.base_url
        self.max_tokens, self.temperature = args.max_tokens, args.temperature

    def _request(self, path, payload=None, timeout=30):
        headers = {'Content-Type': 'application/json', 'User-Agent': USER_AGENT}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        if self.openrouter:
            headers['X-Title'] = 'dogma'
        data = json.dumps(payload).encode() if payload is not None else None
        return urllib.request.urlopen(urllib.request.Request(self.base_url + path, data, headers), timeout=timeout)

    def first_model(self):
        with self._request('/models') as r:
            models = json.load(r).get('data') or []
        if not models:
            raise RuntimeError('the server lists no models')
        return models[0]['id']

    def payload(self, model, messages, effort):
        body = {'model': model, 'messages': outgoing(messages, self.openrouter), 'tools': TOOLS,
                'tool_choice': 'auto', 'stream': True, 'stream_options': {'include_usage': True}}
        if self.max_tokens:
            body['max_tokens'] = self.max_tokens
        if self.temperature is not None:
            body['temperature'] = self.temperature
        if self.openrouter:
            body['reasoning'] = {'enabled': False} if effort == 'off' else {'effort': effort}
            body['usage'] = {'include': True}
        else:
            # Self-hosted servers: chat templates that support thinking read these (vLLM passes them through);
            # templates that do not simply ignore them.
            body['chat_template_kwargs'] = {'enable_thinking': effort != 'off'}
            if effort != 'off':
                body['chat_template_kwargs']['reasoning_effort'] = effort
                body['reasoning_effort'] = effort
        return body

    def stream(self, model, messages, effort, on_reasoning, on_content, stop):
        """Stream one completion. Returns (assistant message, usage, finish_reason)."""
        response = self._request('/chat/completions', self.payload(model, messages, effort), timeout=3600)
        content = reasoning = ''
        calls, usage, finish = {}, None, None
        try:
            for raw in response:
                if stop.is_set():
                    raise KeyboardInterrupt
                if not raw.startswith(b'data: '):
                    continue
                data = raw[6:].strip()
                if data == b'[DONE]':
                    break
                event = json.loads(data)
                if event.get('error'):
                    raise RuntimeError(str(event['error']))
                usage = event.get('usage') or usage
                for choice in event.get('choices') or []:
                    delta = choice.get('delta') or {}
                    thought = delta.get('reasoning_content') or delta.get('reasoning') or ''
                    if thought:
                        reasoning += thought
                        on_reasoning(thought)
                    if delta.get('content'):
                        content += delta['content']
                        on_content(delta['content'])
                    for fragment in delta.get('tool_calls') or []:
                        call = calls.setdefault(fragment.get('index', 0),
                                                {'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}})
                        call['id'] = fragment.get('id') or call['id']
                        function = fragment.get('function') or {}
                        call['function']['name'] += function.get('name') or ''
                        call['function']['arguments'] += function.get('arguments') or ''
                    finish = choice.get('finish_reason') or finish
        finally:
            response.close()
        message = {'role': 'assistant', 'content': content or None}
        if reasoning:
            message['reasoning_content'] = reasoning
        if calls:
            message['tool_calls'] = []
            for index in sorted(calls):
                call = calls[index]
                call['id'] = call['id'] or f'call_{uuid.uuid4().hex[:12]}'
                message['tool_calls'].append(call)
        return message, usage, finish


def outgoing(messages, openrouter):
    """Messages as sent: earlier reasoning is passed back (reasoning_content for local servers, reasoning for
    OpenRouter) so models that expect it in tool loops keep their chain of thought."""
    out = []
    for m in messages:
        m = dict(m)
        if openrouter and 'reasoning_content' in m:
            m['reasoning'] = m.pop('reasoning_content')
        out.append(m)
    return out


# ───────────────────────────── tools ─────────────────────────────
def docker_ready():
    if not shutil.which('docker'):
        return False
    try:
        return subprocess.run(['docker', 'info'], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


class Sandbox:
    def __init__(self, args):
        self.kind, self.image = args.sandbox, args.image

        self.workdir = Path(args.workdir).resolve()
        self.container = None

    def choose(self):
        """--sandbox ask: default No, so commands run in the working folder (with approval prompts)."""
        if self.kind != 'ask':
            return
        answer = input('Create a Docker container to run commands in? [y/N] ').strip().lower()
        self.kind = 'local'
        if answer in ('y', 'yes'):
            if docker_ready():
                self.kind = 'docker'
            else:
                note('Docker is not available (not installed, not running, or no permission); '
                     'commands will run in this folder.', 'yellow')

    def start(self):
        self.choose()
        self.workdir.mkdir(parents=True, exist_ok=True)
        if self.kind != 'docker':
            return
        if not docker_ready():
            sys.exit('dogma: Docker is not available (not installed, not running, or no permission). Run with '
                     '--sandbox local to run commands directly on this machine instead.')
        name = f'dogma-{uuid.uuid4().hex[:8]}'
        run = ['docker', 'run', '-d', '--rm', '--name', name, '-v', f'{self.workdir}:/work', '-w', '/work',
               '--label', 'dogma=1', self.image, 'sleep', 'infinity']
        result = subprocess.run(run, capture_output=True, text=True)
        if result.returncode != 0:
            sys.exit(f'dogma: could not start the sandbox container:\n{result.stderr.strip()}')
        self.container = name

    def stop(self):
        if self.container:
            subprocess.run(['docker', 'rm', '-f', self.container], capture_output=True)
            self.container = None

    def command(self, command, timeout):
        if self.kind == 'docker':
            return ['docker', 'exec', '-w', '/work', self.container, 'timeout', '-k', '5', str(timeout),
                    'bash', '-lc', command]
        return ['bash', '-lc', command]   # local: the time limit is enforced by shell() itself

    def shell(self, args, stop):
        command = str(args.get('command') or '')
        if not command.strip():
            return {'error': 'Empty command.'}
        try:
            timeout = max(1, min(1800, int(args.get('timeout_seconds') or 120)))
        except (TypeError, ValueError):
            timeout = 120
        process = subprocess.Popen(self.command(command, timeout), cwd=self.workdir, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
        preview, output, interrupted, timed_out = OutputPreview(), bytearray(), False, False
        deadline = time.monotonic() + timeout + 10
        poller = select.poll()
        poller.register(process.stdout, select.POLLIN)
        try:
            while True:
                if stop.is_set():
                    interrupted = True
                    break
                if time.monotonic() > deadline:
                    timed_out = True
                    break
                if poller.poll(100):
                    chunk = os.read(process.stdout.fileno(), 65536)
                    if not chunk:
                        break
                    output.extend(chunk)
                    if len(output) > 4 * OUTPUT_LIMIT:
                        del output[OUTPUT_LIMIT:-2 * OUTPUT_LIMIT]   # keep the start and the end
                    preview.feed(chunk)
                elif process.poll() is not None:
                    break
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            process.stdout.close()
            preview.finish()
        text = output.decode(errors='replace')
        if len(text) > OUTPUT_LIMIT:
            half = OUTPUT_LIMIT // 2
            text = text[:half] + f'\n[… {len(text) - OUTPUT_LIMIT} characters cut …]\n' + text[-half:]
        result = {'exit_code': process.returncode, 'output': text}
        if timed_out or process.returncode == 124:
            result['timed_out'] = True
            result['error'] = f'Command stopped after the {timeout}s time limit.'
        if interrupted:
            result['error'] = 'Interrupted by the user before the command finished.'
        return result


def html_to_text(raw):
    raw = re.sub(r'(?is)<(script|style|noscript|svg|head)\b.*?</\1>', ' ', raw)
    raw = re.sub(r'(?i)<br\s*/?>|</(p|div|li|h[1-6]|tr|section|article)>', '\n', raw)
    raw = re.sub(r'(?s)<[^>]+>', ' ', raw)
    text = html.unescape(raw)
    text = re.sub(r'[ \t\r\f\v]+', ' ', text)
    return re.sub(r'\n\s*\n+', '\n\n', text).strip()


def read_page(args):
    url = str(args.get('url') or '')
    if not re.match(r'(?i)^https?://', url):
        return {'error': 'Give a full http:// or https:// URL.'}
    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT,
                                                   'Accept': 'text/html,text/plain,application/json;q=0.9,*/*;q=0.5'})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            kind = response.headers.get_content_type()
            body = response.read(2_000_000)
            charset = response.headers.get_content_charset() or 'utf-8'
            final_url, status = response.geturl(), response.status
    except urllib.error.HTTPError as exc:
        return {'error': f'HTTP {exc.code} {exc.reason}', 'url': url}
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}', 'url': url}
    if not (kind.startswith('text/') or kind in ('application/json', 'application/xml', 'application/xhtml+xml')):
        return {'error': f'Not a text page ({kind}); download it with the shell tool instead.', 'url': final_url}
    text = body.decode(charset, errors='replace')
    if 'html' in kind:
        text = html_to_text(text)
    cut = len(text) > PAGE_LIMIT
    return {'url': final_url, 'status': status, 'text': text[:PAGE_LIMIT] + ('\n[… page truncated …]' if cut else '')}


# ───────────────────────────── the harness ─────────────────────────────
class Harness:
    def __init__(self, args):
        self.args = args
        self.state = State(args)
        self.client = Client(args)
        self.sandbox = Sandbox(args)
        self.session = Path(args.session)
        self.stop = threading.Event()
        self.activity, self.activity_start = None, 0.0
        self.bar = StatusBar(not args.no_bar, self.status_text)

    # ── status ──
    def status_text(self):
        parts = []
        if self.activity:
            frame = StatusBar.FRAMES[int(time.monotonic() * 8) % len(StatusBar.FRAMES)]
            parts.append(f'{frame} {self.activity} {time.monotonic() - self.activity_start:.0f}s')
        parts += [self.state.model or '?', f'effort {self.state.effort}', f'approval {self.state.approval}',
                  f'ctx {self.state.last_prompt_tokens:,}', f'{self.state.tool_count} tools', f'sandbox {self.sandbox.kind}']
        return ' · '.join(parts)

    @contextmanager
    def busy(self, label):
        self.activity, self.activity_start = label, time.monotonic()
        try:
            yield
        finally:
            self.activity = None

    # ── persistence ──
    def save(self):
        self.session.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.session.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.state.to_dict(), ensure_ascii=False, indent=1))
        tmp.replace(self.session)

    def system_message(self):
        if self.args.system:
            text = Path(self.args.system).read_text()
        else:
            text = SYSTEM_PROMPT
        return {'role': 'system', 'content': text}

    def fresh(self):
        self.state.messages = [self.system_message()]
        self.state.tool_count = self.state.last_prompt_tokens = 0

    # ── startup ──
    def start(self):
        if self.args.resume and self.session.exists():
            self.state.load(json.loads(self.session.read_text()))
            resumed = True
        else:
            resumed = False
        if not self.state.model:
            try:
                self.state.model = self.client.first_model()
            except Exception as exc:
                sys.exit(f'dogma: could not reach {self.args.base_url}/models ({exc}). Is the server running? '
                         'Or pass --model.')
        self.sandbox.start()
        if not resumed:
            self.fresh()
        self.bar.start()
        console.print(Text.assemble(('\n◆ dogma ', 'bold cyan'),
                                    (f'{self.state.model} · {self.args.base_url} · sandbox {self.sandbox.kind}', 'dim')))
        note(f'  workdir {self.sandbox.workdir} · effort {self.state.effort} · approval {self.state.approval}')
        if resumed:
            note(f'  resumed {len(self.state.messages)} messages from {self.session}', 'yellow')
        note('  Ctrl-C interrupts · /help for commands · /quit to exit\n')

    def shutdown(self):
        self.bar.stop()
        self.sandbox.stop()
        if len(self.state.messages) > 1:
            self.save()

    # ── one model call ──
    def generate(self):
        phase = {'now': None}
        view = AnswerView()

        def on_reasoning(text):
            if phase['now'] != 'thinking':
                say('\nThinking', 'dim bold')
                phase['now'] = 'thinking'
            sys.stdout.write(f'\033[2m{text}\033[0m')
            sys.stdout.flush()

        def on_content(text):
            if phase['now'] != 'answer':
                if phase['now'] == 'thinking':
                    say()
                say('')
                phase['now'] = 'answer'
                self.activity = 'Answering'
            view.feed(text)

        start = time.monotonic()
        try:
            with self.busy('Thinking'):
                message, usage, finish = self.client.stream(self.state.model, self.state.messages,
                                                            self.state.effort, on_reasoning, on_content, self.stop)
        finally:
            view.finish()
            sys.stdout.write('\033[0m')
        if phase['now'] == 'thinking':
            say()
        seconds = time.monotonic() - start
        stats = [f'{seconds:.1f}s']
        if usage:
            self.state.last_prompt_tokens = usage.get('prompt_tokens') or self.state.last_prompt_tokens
            out = usage.get('completion_tokens') or 0
            self.state.total_output_tokens += out
            stats.append(f'{out:,} tokens · {out / max(seconds, 1e-6):.0f} tok/s · context {self.state.last_prompt_tokens:,}')
        note(' · '.join(stats))
        if finish == 'length':
            note('The reply hit the output token limit.', 'yellow')
        return message

    # ── tools ──
    def show_call(self, call, args):
        name = call['function']['name']
        if name == 'shell':
            text, marker = str(args.get('command', '')), '$'
        elif name == 'read_page':
            text, marker = str(args.get('url', '')), '→'
        else:
            text, marker = call['function']['arguments'], ''
        lines = text.splitlines() or ['']
        console.print(Text.assemble(('\n● ', 'yellow'), (f'#{self.state.tool_count + 1} {name} ', 'bold yellow'),
                                    (f'{marker} {lines[0]}'.strip(), 'bold')))
        for line in lines[1:12]:
            say(f'    {line}')
        if len(lines) > 12:
            note(f'    … {len(lines) - 12} more lines')

    def approve(self):
        """True to run, False to deny, or a string: the user's message instead."""
        if self.state.approval == 'off':
            return True
        while True:
            answer = input('\033[33m  Run it? [y]es · [n]o · [a]lways · or type a message › \033[0m').strip()
            if answer.lower() in ('y', 'yes', ''):
                return True
            if answer.lower() in ('n', 'no'):
                return False
            if answer.lower() in ('a', 'always'):
                self.state.approval = 'off'
                note('  approval off for this session (/approval on to turn it back on)')
                return True
            if answer.startswith('/'):
                self.command(answer)
                continue
            if answer:
                return answer

    def run_tool(self, call):
        try:
            args = json.loads(call['function']['arguments'] or '{}')
            if not isinstance(args, dict):
                raise ValueError('arguments must be a JSON object')
        except ValueError as exc:
            return {'error': f'Could not parse the tool arguments as JSON ({exc}).'}, None
        self.show_call(call, args)
        decision = self.approve()
        if decision is False:
            return {'error': 'The user declined this tool call.'}, None
        if isinstance(decision, str):
            return {'error': 'The user stopped this tool call to say something.'}, decision
        self.state.tool_count += 1
        name = call['function']['name']
        with self.busy(f'Running {name}'):
            if name == 'shell':
                return self.sandbox.shell(args, self.stop), None
            if name == 'read_page':
                result = read_page(args)
                if 'text' in result:
                    note(f'  │ {len(result["text"]):,} characters from {result["url"]}')
                else:
                    note(f'  │ {result.get("error")}')
                return result, None
        return {'error': f'Unknown tool: {name}'}, None

    # ── a user turn ──
    def turn(self, text=None):
        """Run the agent until it answers without tool calls. text=None continues from the current history."""
        if text is not None:
            self.state.messages.append({'role': 'user', 'content': text})
        for _ in range(self.args.max_steps):
            message = self.generate()
            self.state.messages.append(message)
            self.save()
            calls = message.get('tool_calls') or []
            if not calls:
                return
            interjection = None
            for call in calls:
                if interjection is not None:
                    result = {'error': 'Skipped: the user interrupted to say something.'}
                else:
                    result, interjection = self.run_tool(call)
                self.state.messages.append({'role': 'tool', 'tool_call_id': call['id'],
                                            'content': json.dumps(result, ensure_ascii=False)})
            self.save()
            if interjection is not None:
                self.state.messages.append({'role': 'user', 'content': interjection})
        note(f'Paused after {self.args.max_steps} model calls. Press Enter to let it continue.', 'yellow')

    def continue_turn(self):
        """Enter on an empty prompt: let the model carry on from where it stopped."""
        last = self.state.messages[-1] if self.state.messages else None
        if not last or last['role'] == 'system':
            return
        if last['role'] == 'assistant' and not last.get('tool_calls'):
            self.turn('Please continue.')
        else:
            self.turn()

    def repair_history(self):
        """After an interrupt: every tool call needs a result, or the next request is rejected."""
        msgs = self.state.messages
        answered = {m.get('tool_call_id') for m in msgs if m['role'] == 'tool'}
        for m in list(msgs):
            for call in m.get('tool_calls') or []:
                if call['id'] not in answered:
                    msgs.append({'role': 'tool', 'tool_call_id': call['id'],
                                 'content': json.dumps({'error': 'Interrupted by the user.'})})
        self.save()

    # ── commands ──
    def command(self, line):
        cmd, _, arg = line[1:].partition(' ')
        arg = arg.strip()
        if cmd in ('quit', 'exit', 'q'):
            raise EOFError
        if cmd == 'help':
            note('  /new                 start a fresh conversation\n'
                 '  /effort off|low|medium|high\n'
                 '  /approval on|off     ask before each tool call\n'
                 '  /model NAME          switch model\n'
                 '  /status              settings and token counts\n'
                 '  /setup               enter a new OpenRouter key / server and model\n'
                 '  /save                save now (it also saves after every step)\n'
                 '  /quit                exit (the conversation is kept for --resume)\n'
                 '  Enter on an empty line continues an unfinished turn. Ctrl-C interrupts.')
        elif cmd == 'new':
            self.fresh()
            self.save()
            note('  fresh conversation')
        elif cmd == 'effort' and arg in EFFORTS:
            self.state.effort = arg
            note(f'  effort {arg}')
        elif cmd == 'approval' and arg in ('on', 'off'):
            self.state.approval = arg
            note(f'  approval {arg}')
        elif cmd == 'model' and arg:
            self.state.model = arg
            note(f'  model {arg}')
        elif cmd == 'status':
            note(f'  model {self.state.model} at {self.args.base_url}\n'
                 f'  effort {self.state.effort} · approval {self.state.approval} · sandbox {self.sandbox.kind} '
                 f'({self.sandbox.workdir})\n'
                 f'  {len(self.state.messages)} messages · {self.state.tool_count} tool calls · context '
                 f'{self.state.last_prompt_tokens:,} tokens · {self.state.total_output_tokens:,} output tokens so far')
        elif cmd == 'setup':
            config = setup()
            self.args.base_url = config['base_url'].rstrip('/')
            self.client = Client(self.args)
            self.client.base_url, self.client.api_key = self.args.base_url, config.get('api_key')
            self.client.openrouter = 'openrouter.ai' in self.args.base_url
            self.state.model = config.get('model') or self.client.first_model()
            note(f'  now using {self.state.model} at {self.args.base_url}')
        elif cmd == 'save':
            self.save()
            note(f'  saved to {self.session}')
        else:
            note('  unknown command or bad argument; /help lists commands', 'yellow')

    # ── main loop ──
    def loop(self):
        while True:
            try:
                line = input('\n\033[1;36m› \033[0m')
            except KeyboardInterrupt:
                say()
                continue
            text = line.strip()
            if text.startswith('/'):
                self.command(text)
                continue
            self.stop.clear()
            try:
                if text:
                    self.turn(text)
                else:
                    self.continue_turn()
            except KeyboardInterrupt:
                self.stop.set()
                note('\n  interrupted', 'yellow')
                self.repair_history()
            except urllib.error.HTTPError as exc:
                detail = exc.read(2000).decode(errors='replace')
                note(f'\n  model request failed: HTTP {exc.code} {detail}', 'red')
                self.repair_history()
            except Exception as exc:
                note(f'\n  error: {type(exc).__name__}: {exc}', 'red')
                self.repair_history()


def main():
    if platform.system() == 'Windows':
        sys.exit('dogma needs a Unix-like terminal (Linux, macOS or WSL).')
    args = parse_args()
    harness = Harness(args)
    harness.start()
    try:
        harness.loop()
    except EOFError:
        say()
    finally:
        harness.shutdown()
        note(f'conversation saved to {harness.session} (continue with --resume)')


if __name__ == '__main__':
    main()
