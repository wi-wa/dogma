# dogma

A terminal harness for a research agent. The model runs shell commands, reads web pages and can delegate to nested
subagents; you see everything it does, approve its tool calls, and can pause or steer it at any time.

Needs Python 3.9+ on Linux, macOS or WSL, and the `rich` package (`pip install rich`).

```bash
git clone https://github.com/wi-wa/dogma.git
cd ~/some/project                  # the folder the agent works in
python /path/to/dogma/dogma.py
```

The first start asks for an [OpenRouter API key](https://openrouter.ai/keys) and a model (Enter keeps
`deepseek/deepseek-v4.1-flash-1017`), saved in `~/.config/dogma/config.json`. Then it asks whether to create a Docker
container:

- **N** (default): commands run directly in the current folder, with no isolation. Approval is on, so every tool
  call waits for `y`/`n`.
- **y**: commands run in a throwaway container with the current folder mounted at `/work`.

To use your own OpenAI-compatible server (vLLM, SGLang, llama.cpp, ...) with tool calling enabled:

```bash
python dogma.py --base-url http://localhost:8000/v1
```

## Controls

| | |
|---|---|
| Esc | pause after the next tool output; Enter continues |
| Esc Esc / Ctrl-C | pause now, mid-stream or mid-command (subagents freeze too) |
| (text) | send a message; while paused it steers the agent |
| `/subagents [3,1]` | let the agent run 3 subagents at once, each of which may run 1; `/subagents` shows the tree |
| `/kill ID` | stop a subagent; it writes a final report first |
| `/approval on\|safe\|off` | ask before every call · only internet-facing calls · never |
| `/compact` | restart the context from a summary the model writes (automatic at 300k tokens) |
| `/summarize` · `/show N` · `/timeline` | overview of the work · one tool call in full · event list |
| `/paste` | multiline input, finished with `.send` |
| `/effort N` · `/model NAME` · `/setup` | reasoning effort 0-100 (default 80) · switch model · new key or server |
| `/help` | everything else |

`python dogma.py --help` lists the start options, for example `--subagents 3,1`, `--approval off`,
`--max-context N`, `--sandbox docker|local` and `--resume`.

The system prompt is `You are a research agent.`; the tools are described in their definitions and the current
settings follow in a second system message. State, transcripts and subagent logs are kept in `.dogma/` inside the
working folder.

## Files

- `dogma.py`: the terminal harness.
- `src/backend.py`: model endpoint and command execution.
- `src/prompts.py`: prompts and tool definitions.
- `src/subagents.py`, `src/worker.py`: starting and tracking subagents, and the subagent process itself.
