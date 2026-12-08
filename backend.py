"""Model endpoint and command execution shared by the harness (dogma.py) and subagent workers.

The harness sets these environment variables before it starts any worker, so every process talks to the same model
and runs commands in the same place:
  DOGMA_BASE_URL   OpenAI-compatible base URL (e.g. http://localhost:8000/v1 or https://openrouter.ai/api/v1)
  DOGMA_API_KEY    optional bearer token
  DOGMA_MODEL      model name
  DOGMA_SANDBOX    local (commands run in DOGMA_WORKDIR on this machine) or docker (commands run in DOGMA_CONTAINER)
  DOGMA_WORKDIR    working directory (mounted at /work inside the container in docker mode)
  DOGMA_CONTAINER  container name in docker mode
"""
import http.client
import json
import os
import subprocess
from urllib.parse import urlsplit

OPENROUTER_URL = 'https://openrouter.ai/api/v1'


def base_url():
    return os.environ.get('DOGMA_BASE_URL', 'http://localhost:8000/v1').rstrip('/')


def is_openrouter():
    return 'openrouter.ai' in base_url()


def model():
    return os.environ.get('DOGMA_MODEL', '')


def sandbox():
    return os.environ.get('DOGMA_SANDBOX', 'local')


def workdir():
    return os.environ.get('DOGMA_WORKDIR') or os.getcwd()


def shown_workdir():
    return '/work' if sandbox() == 'docker' else workdir()


def connection(timeout):
    parts = urlsplit(base_url())
    cls = http.client.HTTPSConnection if parts.scheme == 'https' else http.client.HTTPConnection
    return cls(parts.hostname, parts.port, timeout=timeout), parts.path.rstrip('/')


def headers():
    out = {'Content-Type': 'application/json', 'User-Agent': 'dogma'}
    if os.environ.get('DOGMA_API_KEY'):
        out['Authorization'] = 'Bearer ' + os.environ['DOGMA_API_KEY']
    if is_openrouter():
        out['X-Title'] = 'dogma'
    return out


def request(path, payload=None, timeout=60):
    """GET (payload None) or POST JSON; returns the decoded JSON body or raises RuntimeError."""
    conn, prefix = connection(timeout)
    try:
        conn.request('GET' if payload is None else 'POST', prefix + path,
                     None if payload is None else json.dumps(payload), headers())
        response = conn.getresponse()
        body = response.read()
        if response.status != 200:
            raise RuntimeError(f'HTTP {response.status}: {body[:2000].decode(errors="replace")}')
        return json.loads(body) if body else {}
    finally:
        conn.close()


def open_stream(payload, timeout=7200):
    """POST a streaming chat completion. Returns (connection, response); the caller reads lines and closes."""
    conn, prefix = connection(timeout)
    conn.request('POST', prefix + '/chat/completions', json.dumps(payload), headers())
    return conn, conn.getresponse()


def effort_level(effort):
    """The harness effort scale 0-100 mapped to the named levels servers understand."""
    if effort <= 0:
        return 'off'
    return 'low' if effort <= 33 else 'medium' if effort <= 66 else 'high'


def effort_fields(effort):
    """Request fields for a reasoning effort: OpenRouter's `reasoning`, or for self-hosted servers
    `reasoning_effort` plus chat-template kwargs (templates without thinking support ignore them)."""
    level = effort_level(effort)
    if is_openrouter():
        return {'reasoning': {'enabled': False} if level == 'off' else {'effort': level}}
    fields = {'chat_template_kwargs': {'enable_thinking': level != 'off'}}
    if level != 'off':
        fields['chat_template_kwargs']['reasoning_effort'] = level
        fields['reasoning_effort'] = level
    return fields


def outgoing(messages):
    """Messages as sent. Earlier reasoning is passed back (reasoning_content for self-hosted servers,
    reasoning for OpenRouter) so models that expect it in tool loops keep their chain of thought."""
    if not is_openrouter():
        return messages
    out = []
    for message in messages:
        if 'reasoning_content' in message:
            message = dict(message)
            message['reasoning'] = message.pop('reasoning_content')
        out.append(message)
    return out


def estimate_tokens(messages, tools=None):
    """Rough prompt size (about 3.5 bytes per token) for budgeting between real usage reports."""
    size = sum(len(json.dumps(m, ensure_ascii=False).encode()) for m in messages)
    if tools:
        size += len(json.dumps(tools).encode())
    return int(size / 3.5) + 16 * len(messages)


def shell_argv(command, timeout):
    """The argv that runs one model command with a time limit, locally or in the container."""
    if sandbox() == 'docker':
        return ['docker', 'exec', '-w', '/work', os.environ['DOGMA_CONTAINER'],
                'timeout', '-k', '5', str(timeout), 'bash', '-lc', command]
    return ['bash', '-lc', command]   # local: the caller enforces the time limit


def docker(*args, timeout=30):
    return subprocess.run(['docker', *args], capture_output=True, text=True, timeout=timeout)
