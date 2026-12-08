"""Shared by the harness (dogma.py) and the subagent workers: model endpoint, command execution, small helpers.

The harness sets DOGMA_BASE_URL, DOGMA_API_KEY, DOGMA_MODEL, DOGMA_SANDBOX (local or docker), DOGMA_WORKDIR,
DOGMA_CONTAINER and DOGMA_MAX_CONTEXT before it starts a worker, so every process uses the same model and place.
"""
import http.client, json, os, select, signal, subprocess, time, uuid
from pathlib import Path
from urllib.parse import urlsplit

OPENROUTER_URL = 'https://openrouter.ai/api/v1'
TERMINAL = {'complete', 'failed', 'declined', 'budget_exhausted', 'killed'}   # final subagent states
KILL_THINKING_TOKENS = 2048
OUTPUT_TAIL = 32_000
env = os.environ.get


def base_url(): return env('DOGMA_BASE_URL', 'http://localhost:8000/v1').rstrip('/')
def is_openrouter(): return 'openrouter.ai' in base_url()
def model(): return env('DOGMA_MODEL', '')
def sandbox(): return env('DOGMA_SANDBOX', 'local')
def workdir(): return env('DOGMA_WORKDIR') or os.getcwd()
def shown_workdir(): return '/work' if sandbox() == 'docker' else workdir()


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write_json(path, value, mode=0o644):
    """Atomic: readers see the old file or the new one, never half of it."""
    temporary = Path(str(path) + '.tmp')
    with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode), 'w') as out:
        json.dump(value, out, ensure_ascii=False)
    os.replace(temporary, path)


def docker(*args, timeout=30):
    return subprocess.run(['docker', *args], capture_output=True, text=True, timeout=timeout)


# ───────────────────────────── model endpoint ─────────────────────────────
def connect(timeout):
    parts = urlsplit(base_url())
    cls = http.client.HTTPSConnection if parts.scheme == 'https' else http.client.HTTPConnection
    headers = {'Content-Type': 'application/json', 'User-Agent': 'dogma', 'X-Title': 'dogma'}
    if env('DOGMA_API_KEY'):
        headers['Authorization'] = 'Bearer ' + env('DOGMA_API_KEY')
    return cls(parts.hostname, parts.port, timeout=timeout), parts.path.rstrip('/'), headers


def request(path, timeout=10):
    """GET a JSON document from the endpoint."""
    conn, prefix, headers = connect(timeout)
    try:
        conn.request('GET', prefix + path, None, headers)
        response = conn.getresponse()
        body = response.read()
        if response.status != 200:
            raise RuntimeError(f'HTTP {response.status}: {body[:2000].decode(errors="replace")}')
        return json.loads(body) if body else {}
    finally:
        conn.close()


def effort_level(effort):
    """The harness effort scale 0-100 as the named levels servers understand."""
    return 'off' if effort <= 0 else 'low' if effort <= 33 else 'medium' if effort <= 66 else 'high'


def open_stream(messages, effort, tools=None, max_tokens=None):
    """Start a streaming chat completion. Returns (connection, response); feed the response lines to a Reply."""
    level, messages = effort_level(effort), list(messages)
    payload = {'model': model(), 'stream': True, 'stream_options': {'include_usage': True}}
    if is_openrouter():
        payload['reasoning'] = {'enabled': False} if level == 'off' else {'effort': level}
        for index, message in enumerate(messages):       # OpenRouter's name for earlier reasoning
            if 'reasoning_content' in message:
                messages[index] = message = dict(message)
                message['reasoning'] = message.pop('reasoning_content')
    else:   # self-hosted: chat templates that support thinking read these, others ignore them
        payload['chat_template_kwargs'] = {'enable_thinking': level != 'off'}
        if level != 'off':
            payload['chat_template_kwargs']['reasoning_effort'] = payload['reasoning_effort'] = level
    payload['messages'] = messages     # earlier reasoning is sent back, for models that expect it in tool loops
    if max_tokens is not None:
        payload['max_tokens'] = max_tokens
    if tools:
        payload.update(tools=tools, tool_choice='auto')
    conn, prefix, headers = connect(7200)
    conn.request('POST', prefix + '/chat/completions', json.dumps(payload), headers)
    response = conn.getresponse()
    if response.status != 200:
        detail = response.read(4000).decode(errors='replace')
        conn.close()
        raise RuntimeError(f'HTTP {response.status}: {detail}')
    return conn, response


class Reply:
    """Collects a streamed completion: feed() takes one response line and returns its (thinking, answer) text."""
    def __init__(self):
        self.content = self.reasoning = ''
        self.calls, self.usage, self.finish, self.done, self.started = {}, None, None, False, False

    def feed(self, line):
        thought = answer = ''
        if not line.startswith(b'data: '):
            return thought, answer
        if line[6:].strip() == b'[DONE]':
            self.done = True
            return thought, answer
        event = json.loads(line[6:])
        if event.get('error'):
            raise RuntimeError(str(event['error']))
        self.usage = event.get('usage') or self.usage
        for choice in event.get('choices', []):
            delta = choice.get('delta', {})
            thought += delta.get('reasoning_content') or delta.get('reasoning') or ''
            answer += delta.get('content') or ''
            for part in delta.get('tool_calls') or []:
                call = self.calls.setdefault(part.get('index', 0), {
                    'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}})
                call['id'] = part.get('id') or call['id']
                call['function']['name'] += part.get('function', {}).get('name') or ''
                call['function']['arguments'] += part.get('function', {}).get('arguments') or ''
            self.finish = choice.get('finish_reason') or self.finish
        self.reasoning += thought
        self.content += answer
        self.started = self.started or bool(thought or answer or self.calls)
        return thought, answer

    def message(self):
        message = {'role': 'assistant', 'content': self.content or None}
        if self.reasoning:
            message['reasoning_content'] = self.reasoning
        if self.calls:
            message['tool_calls'] = [self.calls[index] for index in sorted(self.calls)]
            for call in message['tool_calls']:
                call['id'] = call['id'] or f'call_{uuid.uuid4().hex[:12]}'
        return message


def estimate_tokens(messages, tools=None):
    """Rough prompt size (about 3.5 bytes per token), used between the server's real usage reports."""
    size = sum(len(json.dumps(message, ensure_ascii=False).encode()) for message in messages)
    return int((size + len(json.dumps(tools or '').encode())) / 3.5) + 16 * len(messages)


# ───────────────────────────── commands ─────────────────────────────
def run_command(command, timeout, stop=lambda: None, on_chunk=None, on_start=None):
    """Run one bash command in the working folder (or the container) with a time limit and return the tool result.
    stop() is polled; when it returns text the command is ended and the text becomes the result's error."""
    timeout = max(1, min(600, int(timeout or 30)))
    argv, grace = ['bash', '-lc', command], 0
    if sandbox() == 'docker':    # `timeout` ends it inside the container; the local limit is only a backstop
        argv = ['docker', 'exec', '-w', '/work', env('DOGMA_CONTAINER'), 'timeout', '-k', '5', str(timeout)] + argv
        grace = 10
    process = subprocess.Popen(argv, cwd=workdir(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, start_new_session=True)
    if on_start:
        on_start(process.pid)
    output, error, timed_out, start = bytearray(), None, False, time.monotonic()
    poller = select.poll()
    poller.register(process.stdout, select.POLLIN)
    try:
        while not error and not timed_out:
            if poller.poll(100):
                chunk = os.read(process.stdout.fileno(), 65536)
                if not chunk:
                    break
                output.extend(chunk)
                del output[:-OUTPUT_TAIL]
                if on_chunk:
                    on_chunk(chunk)
            elif process.poll() is not None:
                break
            error, timed_out = stop(), time.monotonic() - start > timeout + grace
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        process.stdout.close()
    result = {'exit_code': process.returncode, 'timed_out': timed_out or process.returncode == 124,
              'output_tail': output.decode(errors='replace')}
    if error:
        result['error'] = error
    return result
