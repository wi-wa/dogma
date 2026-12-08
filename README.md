# dogma

A terminal harness for a research agent. You talk to the model in your terminal; it runs shell commands, reads web
pages and can delegate work to nested subagents. You see its reasoning, every tool call and its output as it
works, approve or deny calls, pause it at any moment, steer it with a new message, and continue later.

- Works with **OpenRouter** (default model `deepseek/deepseek-v4.1-flash-1017`, high reasoning) or **any
  OpenAI-compatible server** (vLLM, SGLang, llama.cpp server, ...).
- Commands run **in the folder you start it from**, with approval on, or in a throwaway **Docker** container if you
  answer `y` at startup.
- **Subagents**: `/subagents [3,1]` lets the agent run 3 subagents at once, each of which may run 1 of its own.
- **Context management**: automatic compaction at 300k tokens (`/compact` by hand), `/summarize` for an
  overview, `/show N` and `/timeline` to inspect what happened.
- Python 3.9+, Linux / macOS / WSL, one dependency (`rich`).

## Install

```bash
git clone https://github.com/wi-wa/dogma.git
cd dogma
pip install -r requirements.txt
```

## Start

Go to the folder the agent should work in, then run dogma from there:

```bash
cd ~/some/project
python /path/to/dogma/dogma.py
```

The first time, dogma asks for your **OpenRouter API key** (from https://openrouter.ai/keys; input is hidden) and a
model (Enter keeps `deepseek/deepseek-v4.1-flash-1017`). Both are saved to `~/.config/dogma/config.json`, readable
only by you. Change them later with `python dogma.py --setup` or `/setup`.

Then it asks:

```
Create a Docker container to run commands in? [y/N]
```

- **N** (default, just press Enter): commands run directly in the current folder, as you, with no isolation.
  Approval is on, so each tool call waits for `y`/`n` before it runs.
- **y**: commands run as root in a Docker container (`--image`, default `python:3.12-slim`) with the current folder
  mounted at `/work`. The container is removed when you quit. Needs Docker installed and running.

### Self-hosted server

```bash
python dogma.py --base-url http://localhost:8000/v1                 # model detected from /models
python dogma.py --base-url http://my-server:8000/v1 --api-key KEY --model my-model
```

The server needs tool calling enabled, for example
`vllm serve Qwen/Qwen3-32B --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3`.
Option 2 in `--setup` saves the server instead of an OpenRouter key.

## Controls

| Key / command | |
|---|---|
| Esc | pause after the next tool output (the agent's context is unchanged); Enter continues |
| Esc Esc / Ctrl-C | pause now, mid-stream or mid-command (subagents freeze too) |
| (text) | send a message; while paused it steers the agent (unexecuted tool calls are cancelled) |
| Enter | continue a paused or unfinished turn |
| `/summarize` | high-level summary of the context by a separate request (not added to it) |
| `/show N` | full command and output of tool call #N |
| `/timeline [N]` | one line per event, last N (default 30) |
| `/status` | settings, model, pending work, transcript path |
| `/context` | prompt token count (last server count + estimate) |
| `/effort N` | reasoning effort 0-100 (0 off · 1-33 low · 34-66 medium · 67-100 high; default 80) |
| `/approval on\|safe\|off` | on: ask for every call · safe: only internet-facing calls · off: never |
| `/tools on\|off` | allow or deny all tool calls |
| `/subagents [x,y,..]` | show the subagent tree, or set: x at once, each may run y, ...; `[0]` off |
| `/kill ID [reason]` | stop an agent in the tree; its subagents first, then it writes a final report |
| `/subagents stop ID` | hard-stop a subagent now (no report) |
| `/pause` | pause while idle |
| `/compact` | have the model write a continuation document and restart the context from it |
| `/new` | fresh conversation and transcript, paused |
| `/paste` | multiline input; finish with `.send` (or end lines with `\`) |
| `/standby-file PATH` | send a file as a message with tools denied for that turn |
| `/model NAME` | switch model |
| `/setup` | enter a new OpenRouter key / server and model |
| `/internet on\|off` | Docker mode: connect or disconnect the container from the network |
| `/reconnect` | retry the model connection |
| `/clear` | clear the screen |
| `/quit` | exit (state is saved; start with `--resume` to continue) |

## Subagents

With `/subagents [x,y,...]` (or `--subagents 3,1`) the agent gets `subagent`, `subagent_checkin` and
`subagent_kill` tools. Each subagent is a separate background process with its own conversation, the same model and
tools, and the same working folder. It first acknowledges the task, then works on its own and finishes with a
report, which is added to the main agent's context automatically, even after the main agent ended its turn.
`subagent_checkin` asks a running subagent for a progress report. Killing a subagent stops its own subagents first;
it then gets 2,048 tokens to think and must write a final report. Subagents use effort 40, are warned at 75% of
`--max-context` and must report at 100%. At most 8 subagents run in the whole tree; logs are in
`.dogma/subagents/`. Quitting dogma stops running subagents.

## Files

dogma keeps its state in `.dogma/` inside the working folder: `latest.json` (for `--resume`), a JSONL transcript of
every event, compaction documents, and subagent directories with their logs.

## Options

```
--base-url URL        OpenAI-compatible API base URL (default: saved setup, or OpenRouter)
--openrouter          use OpenRouter
--api-key KEY         API key (or $OPENROUTER_API_KEY / $DOGMA_API_KEY)
--model NAME          model (default deepseek/deepseek-v4.1-flash-1017 on OpenRouter)
--setup               enter or change the saved key / server and model
--effort N            reasoning effort 0-100 (default 80 = high)
--max-context N       autocompaction threshold in tokens (default 300000)
--sandbox MODE        ask (default), docker, local
--image IMAGE         Docker image (default python:3.12-slim)
--workdir DIR         working directory (default: the current folder)
--approval MODE       on (default), safe, off
--subagents X,Y       subagent limits, e.g. 3,1 (default 0 = off)
--tools-off           start with tools denied
--resume              continue the saved conversation in this folder
--paused              start paused
--no-bar              no status bar
```

## How requests are sent

- Reasoning effort goes out as OpenRouter's `reasoning.effort`, or for self-hosted servers as `reasoning_effort`
  plus `chat_template_kwargs` (`enable_thinking`, `reasoning_effort`), which chat templates that support thinking
  read and others ignore.
- Earlier reasoning is sent back with every request, so models that expect their chain of thought in tool loops
  keep it.
- The system prompt is `You are a research agent.`; the tools are described in their definitions, and the current
  settings (tools, approval, subagents, where commands run) follow in a separate system message that is updated
  when you change them.

## License

MIT
