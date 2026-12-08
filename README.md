# dogma

A small terminal research-agent harness for chat models. You talk to the model in your terminal; it can run shell
commands and read web pages to get things done, and you see its reasoning, every command and its output as it
works. By default it works in the folder you start it from and asks before every command it runs.

It works with:
- **OpenRouter**: paste an API key and pick any model that supports tool calling.
- **Any OpenAI-compatible server**: vLLM, SGLang, llama.cpp server, LM Studio, Ollama's OpenAI endpoint, ...

One Python file, one dependency (`rich`).

## Install

Needs Python 3.9+ on Linux, macOS or WSL.

```bash
git clone https://github.com/wi-wa/dogma.git
cd dogma
pip install -r requirements.txt
```

## Run with OpenRouter

```bash
python dogma.py
```

The first time, dogma asks for your OpenRouter API key (get one at https://openrouter.ai/keys; input is hidden)
and a model id, for example `qwen/qwen3-235b-a22b` or `deepseek/deepseek-v4.1-flash-1017`. Both are saved to
`~/.config/dogma/config.json`, readable only by you. Run `python dogma.py --setup` (or `/setup` inside) to change
them.

You can also skip the setup and pass things directly:

```bash
OPENROUTER_API_KEY=sk-or-... python dogma.py --openrouter --model qwen/qwen3-235b-a22b
```

## Run with your own inference server

Start any OpenAI-compatible server with tool calling enabled. For example, with vLLM:

```bash
vllm serve Qwen/Qwen3-8B --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3
```

Then point dogma at it (the model is detected automatically if you leave out `--model`):

```bash
python dogma.py --base-url http://localhost:8000/v1
python dogma.py --base-url http://my-server:8000/v1 --api-key mykey --model my-model
```

Or choose option 2 in `python dogma.py --setup` to save the server URL.

## Where commands run

At startup dogma asks:

```
Create a Docker container to run commands in? [y/N]
```

- **N (default, just press Enter):** commands run directly in the current folder, as you, with no isolation.
  Approval is on, so you confirm each command before it runs.
- **y:** commands run as root in a throwaway Docker container (`--image`, default `python:3.12-slim`) with the
  current folder mounted at `/work`. The container is removed when you quit. Needs Docker installed and running.

Skip the question with `--sandbox local` or `--sandbox docker`, and use `--workdir DIR` for another folder.

## Using it

- Type a message and press Enter. The model thinks (shown dimmed), calls tools (shown with `●`), and answers.
- Before each tool call you are asked `Run it? [y]es · [n]o · [a]lways`, or type a message instead to redirect
  the model. `--approval off` skips the question.
- **Ctrl-C** interrupts the model or a running command and returns you to the prompt.
- **Enter** on an empty line lets the model continue an unfinished turn.
- The conversation is saved after every step to `.dogma/session.json`; `python dogma.py --resume` continues it.

Commands:

| Command | |
|---|---|
| `/new` | start a fresh conversation |
| `/effort off\|low\|medium\|high` | reasoning effort |
| `/approval on\|off` | ask before each tool call |
| `/model NAME` | switch model |
| `/setup` | enter a new OpenRouter key / server and model |
| `/status` | settings and token counts |
| `/quit` | exit (the conversation is kept for `--resume`) |

## Options

```
--base-url URL       OpenAI-compatible API base URL
--openrouter         use OpenRouter
--api-key KEY        API key (or $OPENROUTER_API_KEY / $DOGMA_API_KEY)
--model NAME         model name
--setup              enter or change the saved key / server and model
--effort LEVEL       off, low, medium (default), high
--sandbox MODE       ask (default), docker, local
--image IMAGE        Docker image for the sandbox (default python:3.12-slim)
--workdir DIR        working directory (default: the current folder)
--approval on|off    ask before each tool call (default on)
--max-steps N        model calls per message before pausing (default 100)
--max-tokens N       max output tokens per model call
--temperature T      sampling temperature
--system FILE        custom system prompt
--session FILE       where the conversation is saved (default .dogma/session.json)
--resume             continue the saved conversation
--no-bar             no status bar at the bottom of the terminal
```

Environment variables: `OPENROUTER_API_KEY`, `DOGMA_BASE_URL`, `DOGMA_API_KEY`, `DOGMA_MODEL`.

## Notes

- The system prompt is just `You are a research agent.`; the model learns about its tools from their
  descriptions (sent as standard tool definitions). Use `--system FILE` for your own prompt.
- Reasoning effort is sent as OpenRouter's `reasoning.effort`, or for self-hosted servers as `reasoning_effort`
  plus `chat_template_kwargs` (`enable_thinking`, `reasoning_effort`), which chat templates that support thinking
  read and others ignore.
- Earlier reasoning is sent back with each request, so models that expect their chain of thought in tool loops
  keep it.
- Tool output shown to the model is capped at 16,000 characters (start and end kept); pages at 12,000.

## License

MIT
