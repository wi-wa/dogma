#!/usr/bin/env python3
"""One subagent worker: a separate process started by subagent_manager.py.

It reads its task from <job dir>/spec.json, talks to the same model endpoint as the harness and runs commands in the
same place (see backend.py), and reports through <job dir>/status.json.
"""
import argparse
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backend  # noqa: E402

MAX_WORK_CONTEXT = int(os.environ.get('DOGMA_MAX_CONTEXT', '300000'))   # same limit as the main agent's
WARNING_CONTEXT = int(MAX_WORK_CONTEXT * 0.75)
LIMIT_TEXT = f'{MAX_WORK_CONTEXT:,}'
REPORT_OUTPUT_BUDGET = 4_000
KILL_THINKING_TOKENS = 2_048
KILL_REPORT_TOKENS = 2_048
SHELL_TOOL = {'type': 'function', 'function': {
    'name': 'shell',
    'description': 'Run a bash command in the shared working directory and return its exit code and output (stdout and stderr combined; output is limited). Use it for file operations, running code, installing packages and downloading data.',
    'parameters': {'type': 'object', 'properties': {
        'command': {'type': 'string'},
        'timeout_seconds': {'type': 'integer', 'minimum': 1, 'maximum': 600},
    }, 'required': ['command'], 'additionalProperties': False}}}
REPORT_TOOL = {'type': 'function', 'function': {
    'name': 'submit_report',
    'description': 'Send a concise report to the main agent. Required before any more shell calls after a check-in, and required when your context limit is reached.',
    'parameters': {'type': 'object', 'properties': {
        'response': {'type': 'string', 'description': 'Progress, findings, running processes, and any blocker.'},
    }, 'required': ['response'], 'additionalProperties': False}}}
SUBAGENT_TOOL = {'type': 'function', 'function': {
    'name': 'subagent',
    'description': 'Delegate an independent part of your task to a subagent of your own. It shares your working directory. This call returns after it accepts; its final report arrives automatically in your conversation. To wait for reports, end your reply without TASK_COMPLETE/TASK_FAILED.',
    'parameters': {'type': 'object', 'properties': {
        'task': {'type': 'string', 'description': 'What the subagent should do.'},
        'completion_criteria': {'type': 'string', 'description': 'When it should consider the task done.'},
        'report_back': {'type': 'string', 'description': 'What it should tell you when done.'},
    }, 'required': ['task', 'completion_criteria', 'report_back'], 'additionalProperties': False}}}
SUBAGENT_KILL_TOOL = {'type': 'function', 'function': {
    'name': 'subagent_kill',
    'description': f'Stop one of your running subagents early. If it has subagents of its own, they are stopped first and their reports are given to it. It then gets {KILL_THINKING_TOKENS:,} tokens to think and must write its report, which arrives automatically.',
    'parameters': {'type': 'object', 'properties': {
        'id': {'type': 'string', 'description': 'Subagent ID returned by subagent.'},
        'reason': {'type': 'string', 'description': 'Why it is being stopped (shown to the subagent).'},
    }, 'required': ['id'], 'additionalProperties': False}}}
CHILD_ACCEPT_SECONDS = 600   # unpaused seconds a new child may take to accept
CHILD_KILL_SECONDS = 900     # unpaused seconds children get to report after a kill
TERMINAL = {'complete', 'failed', 'declined', 'budget_exhausted', 'killed'}
REQUESTERS = {'operator': 'The operator', 'main agent': 'The main agent',
              'parent agent': 'Your parent agent'}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, path)


class Agent:
    def __init__(self, job_dir):
        self.job_dir = Path(job_dir)
        self.spec = json.loads((self.job_dir / 'spec.json').read_text())
        options = self.spec.get('options') or {}
        self.options = options
        # limits[0] = how many subagents this worker may run at once; the rest is
        # passed down. [] means this worker is a leaf and cannot spawn.
        self.limits = [int(x) for x in options.get('limits', []) if int(x) > 0]
        self.child_limit = self.limits[0] if self.limits else 0
        self.children = {}
        self.child_reports_delivered = set()
        self.tools = [SHELL_TOOL, REPORT_TOOL]
        if self.child_limit:
            self.tools += [SUBAGENT_TOOL, SUBAGENT_KILL_TOOL]
        if not self.child_limit:
            nesting = ' You cannot spawn subagents of your own.'
        else:
            below = (f'each of them may run up to {self.limits[1]} of its own'
                     if len(self.limits) > 1 else 'they cannot spawn further subagents')
            nesting = (f' You may run up to {self.child_limit} subagents of your own at once with the '
                       f'subagent tool ({below}). Their reports arrive automatically; to wait for them, '
                       'end your reply without TASK_COMPLETE/TASK_FAILED. You cannot finish while your '
                       'subagents are running: wait for their reports or stop them with subagent_kill. '
                       'Stopping is recursive: a stopped subagent first has its own subagents stopped '
                       'and receives their final reports.')
        settings = ' ' + options['where'] if options.get('where') else ''
        self.kill_request = None
        self.model = self.spec.get('model') or backend.model()
        self.used = 0  # Actual current context, not summed repeated API prefixes.
        self.peak_context_tokens = 0
        self.warned = False
        self.report_output_used = 0
        self.shell_pid = None
        self.checkin_id = None
        self.accepted = False
        self.responded_checkins = set()
        self.started = time.time()
        self.messages = [
            {'role': 'system', 'content': (
                'You are a research agent working as a subagent of a main agent. Your working directory is '
                f'{backend.shown_workdir()}. Use the shell tool for commands and file operations. '
                'You share the working directory with the main agent and other workers. '
                'Work only on the assigned task. When the completion criteria are met, '
                'begin your final answer with TASK_COMPLETE and include the requested report. '
                'If you cannot complete the task, begin your final answer with TASK_FAILED '
                f'and explain briefly. Your working context is limited to {LIMIT_TEXT} tokens, '
                f'counting input and output once; you are warned at {WARNING_CONTEXT:,}. At the limit '
                'you have up to 4,000 more output tokens to call submit_report, and all '
                'other tools are blocked. The main agent may send a check-in message. '
                'When it arrives, call submit_report with your answer before using shell '
                'again. An explicit user pause of the main agent pauses you too; '
                'you keep working when the main agent merely finishes a turn to wait. '
                'The operator, the main agent or your parent agent may also stop you early. '
                'If you have subagents, they are stopped first and you receive their final '
                f'reports; then you get {KILL_THINKING_TOKENS:,} tokens to think before you must write '
                'your report. An operator pause pauses you and all your subagents.' + nesting + ' '
                'Shell tool calls run '
                'without a separate approval prompt.' + settings + ' ')},
            {'role': 'user', 'content': self.assignment()},
        ]

    def assignment(self):
        return ('TASK:\n' + self.spec['task'] + '\n\nCOMPLETION CRITERIA:\n'
                + self.spec['completion_criteria'] + '\n\nREPORT BACK:\n'
                + self.spec['report_back'])

    def wait_if_paused(self):
        while (self.job_dir / 'pause.flag').exists():
            time.sleep(0.1)

    def observe_context(self, count):
        self.used = int(count)
        # Reformatting can drop prior reasoning. It must not erase a boundary
        # already reached by a real prompt plus its generated output.
        self.peak_context_tokens = max(self.peak_context_tokens, self.used)

    def work_limit_reached(self):
        return self.peak_context_tokens >= MAX_WORK_CONTEXT

    def warn_context(self):
        if self.warned or self.peak_context_tokens < WARNING_CONTEXT:
            return False
        self.warned = True
        remaining = max(0, MAX_WORK_CONTEXT - self.peak_context_tokens)
        self.messages.append({'role': 'user', 'content':
            f'Context warning: your context reached {self.peak_context_tokens:,} tokens; '
            f'about {remaining:,} remain before the {LIMIT_TEXT}-token stop. '
            'Finish urgent work and prepare a concise report. '
            'This measures a prompt plus its output, not the sum of repeated API prefixes.'})
        self.status('running')
        print(f'\n[Context warning: {self.peak_context_tokens:,}/{LIMIT_TEXT} tokens]', flush=True)
        return True

    def status(self, state, **extra):
        previous = {}
        path = self.job_dir / 'status.json'
        if path.exists():
            try:
                previous = json.loads(path.read_text())
            except (ValueError, OSError):
                pass
        previous.update({'id': self.spec['id'], 'state': state,
                         'accepted': previous.get('accepted', False),
                         'pid': os.getpid(), 'tokens_used': self.used,
                         'context_tokens': self.used, 'shell_pid': self.shell_pid,
                         'peak_context_tokens': self.peak_context_tokens,
                         'warning_issued': self.warned,
                         'report_output_tokens': self.report_output_used,
                         'updated_at': time.time(), **extra})
        write_json(path, previous)

    def count_prompt(self, conversation, tools, effort):
        """Prompt size: the last real usage report plus an estimate for messages added since."""
        if getattr(self, 'measured', None) and self.measured[1] <= len(conversation) and conversation is self.messages:
            tokens, at = self.measured
            return tokens + backend.estimate_tokens(conversation[at:])
        return backend.estimate_tokens(conversation, tools)

    def generate(self, conversation, tools, effort=40, max_tokens=None,
                 report_phase=False, prompt_tokens=None):
        self.wait_if_paused()
        if prompt_tokens is None:
            prompt_tokens = self.count_prompt(conversation, tools, effort)
        if not report_phase:
            self.observe_context(prompt_tokens)
            remaining = MAX_WORK_CONTEXT - prompt_tokens
            if remaining <= 0 or self.work_limit_reached():
                self.status('running')
                return None
            max_tokens = min(max_tokens or remaining, remaining)
            if not self.warned and prompt_tokens < WARNING_CONTEXT:
                max_tokens = min(max_tokens, WARNING_CONTEXT - prompt_tokens)
        payload = {
            'model': self.model, 'messages': backend.outgoing(conversation), 'stream': True,
            'stream_options': {'include_usage': True}, **backend.effort_fields(effort),
        }
        if max_tokens is not None:
            payload['max_tokens'] = max_tokens
        if tools:
            payload.update(tools=tools, tool_choice='auto')
        conn = None
        content, reasoning, calls, usage = '', '', {}, None
        phase = None
        complete = False
        checkin_interrupt = False
        kill_interrupt = False
        last_checkin_poll = 0.0
        finish_reason = None
        try:
            conn, response = backend.open_stream(payload)
            if response.status != 200:
                raise RuntimeError(f'Model HTTP {response.status}: {response.read(1000)!r}')
            for line in response:
                self.wait_if_paused()
                if (self.accepted and not report_phase and
                        time.monotonic() - last_checkin_poll >= 0.2):
                    last_checkin_poll = time.monotonic()
                    if self.pending_kill():
                        kill_interrupt = True
                        print('\n[Generation stopped: kill requested]', flush=True)
                        break
                    if not self.checkin_id and self.pending_checkin():
                        checkin_interrupt = True
                        print('\n[Generation held for main agent check-in]', flush=True)
                        break
                if not line.startswith(b'data: '):
                    continue
                raw = line[6:].strip()
                if raw == b'[DONE]':
                    complete = True
                    break
                event = json.loads(raw)
                if event.get('error'):
                    raise RuntimeError(str(event['error']))
                if event.get('usage'):
                    usage = event['usage']
                for choice in event.get('choices', []):
                    delta = choice.get('delta', {})
                    thought = delta.get('reasoning_content') or delta.get('reasoning') or ''
                    answer = delta.get('content') or ''
                    if thought:
                        if phase != 'thinking':
                            print('\n[Thinking]', flush=True)
                            phase = 'thinking'
                        reasoning += thought
                        print(thought, end='', flush=True)
                    if answer:
                        if phase != 'answer':
                            print('\n[Assistant]', flush=True)
                            phase = 'answer'
                        content += answer
                        print(answer, end='', flush=True)
                    for fragment in delta.get('tool_calls', []):
                        index = fragment.get('index', 0)
                        call = calls.setdefault(index, {'id': '', 'type': 'function',
                                                        'function': {'name': '', 'arguments': ''}})
                        if fragment.get('id'):
                            call['id'] = fragment['id']
                        function = fragment.get('function', {})
                        call['function']['name'] += function.get('name') or ''
                        call['function']['arguments'] += function.get('arguments') or ''
                    finish_reason = choice.get('finish_reason') or finish_reason
            if not complete and not checkin_interrupt and not kill_interrupt:
                raise RuntimeError('Model stream ended before [DONE].')
            if usage is not None:
                completion_tokens = int(usage['completion_tokens'])
                prompt_tokens = int(usage.get('prompt_tokens', prompt_tokens))
            else:
                # A missing streamed usage block must not bypass the budget.
                completion_tokens = len((content + reasoning + json.dumps(calls)).encode('utf-8'))
            self.observe_context(prompt_tokens + completion_tokens)
            if conversation is self.messages:
                self.measured = (prompt_tokens + completion_tokens, len(conversation) + 1)
            if report_phase:
                self.report_output_used += completion_tokens
            self.status('reporting' if report_phase else 'running')
            if checkin_interrupt or kill_interrupt:
                calls = {}
            if finish_reason == 'length' and calls:
                # A budget boundary can cut through JSON arguments. Discard
                # that incomplete call; the model may retry after the warning.
                calls = {}
                print('\n[Incomplete tool call discarded at context boundary]', flush=True)
            result = {'role': 'assistant', 'content': content or None}
            if reasoning:
                result['reasoning_content'] = reasoning
            if calls:
                result['tool_calls'] = [calls[i] for i in sorted(calls)]
                for number, call in enumerate(result['tool_calls']):
                    call['id'] = call['id'] or f'call_{os.getpid()}_{int(time.time() * 1000)}_{number}'
            print(f'\n[{self.used:,} context tokens]', flush=True)
            return result
        finally:
            if conn is not None:
                conn.close()

    def shell(self, arguments):
        self.wait_if_paused()
        if self.pending_checkin():
            return {'error': 'Main agent check-in pending. Call submit_report first.'}
        command = arguments['command']
        timeout = max(1, min(600, int(arguments.get('timeout_seconds', 30))))
        print('\n[Shell] ' + command.splitlines()[0][:160], flush=True)
        started = time.monotonic()
        process = subprocess.Popen(backend.shell_argv(command, timeout),
                                   cwd=backend.workdir(), stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        self.shell_pid = process.pid
        self.status('running')
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        output = bytearray()
        try:
            while True:
                if time.monotonic() - started > timeout + 10:
                    os.killpg(process.pid, signal.SIGTERM)
                    break
                if self.pending_kill():
                    os.killpg(process.pid, signal.SIGTERM)
                    output.extend(b'\n[Command interrupted: you are being stopped]')
                    break
                events = selector.select(0.2)
                if events:
                    chunk = os.read(process.stdout.fileno(), 4096)
                    if not chunk:
                        break
                    output.extend(chunk)
                    if len(output) > 32_000:
                        del output[:-32_000]
                elif process.poll() is not None:
                    break
        finally:
            selector.close()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            process.stdout.close()
            self.shell_pid = None
            self.status('running')
        return {'exit_code': process.returncode,
                'output_tail': output.decode(errors='replace'),
                'timed_out': process.returncode == 124 or time.monotonic() - started > timeout + 10}

    def pending_checkin(self):
        path = self.job_dir / 'checkin.json'
        if not path.exists():
            return None
        try:
            item = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        if item.get('id') in self.responded_checkins:
            return None
        self.checkin_id = item.get('id')
        return item

    def pending_kill(self):
        if self.kill_request is None:
            path = self.job_dir / 'kill.json'
            if path.exists():
                try:
                    self.kill_request = json.loads(path.read_text())
                except (OSError, ValueError):
                    self.kill_request = {}
        return self.kill_request

    def kill_report(self):
        """Stopped early: 2,048 thinking tokens, then a forced report with thinking off."""
        request = self.kill_request or {}
        who = REQUESTERS.get(request.get('requested_by'), 'The main agent')
        reason = (request.get('reason') or '').strip()
        print(f'\n[Kill requested by {who.lower()}; reporting]', flush=True)
        self.status('reporting', kill_requested=True)
        prefix = self.terminate_children('Your parent agent is being stopped.')
        self.messages.append({'role': 'user', 'content': prefix +
            f'STOP. {who} is terminating you now.' + (f' Reason: {reason}' if reason else '') + '\n'
            f'You have {KILL_THINKING_TOKENS:,} tokens of reasoning left. When they run out you will be '
            'cut off and forced to write your report immediately, with no further thinking. '
            'Do not start or continue any work. No tool other than submit_report is available. '
            'Use the remaining tokens only to decide what to report, then call submit_report with: '
            'what you did, what you found, the current state of files and any processes you '
            'left running, and what remains unfinished.'})

        def report_from(result):
            for call in result.get('tool_calls', []):
                if call.get('function', {}).get('name') != 'submit_report':
                    continue
                try:
                    text = str(json.loads(call['function']['arguments']).get('response', '')).strip()
                except (ValueError, TypeError):
                    text = ''
                if text:
                    return text
            return ''

        fallback = ''
        result = self.generate(self.messages, [REPORT_TOOL], 40,
                               max_tokens=KILL_THINKING_TOKENS, report_phase=True)
        self.messages.append(result)
        report = report_from(result)
        fallback = (result.get('content') or '').strip()
        if not report:
            for call in result.get('tool_calls', []):
                self.messages.append({'role': 'tool', 'tool_call_id': call['id'],
                    'content': json.dumps({'error': 'Reasoning budget exhausted.'})})
            self.messages.append({'role': 'user', 'content':
                'Your reasoning budget is spent. You are stopped. Write your report now: '
                'call submit_report immediately with what you did and the current state.'})
            result = self.generate(self.messages, [REPORT_TOOL], 0,
                                   max_tokens=KILL_REPORT_TOKENS, report_phase=True)
            self.messages.append(result)
            report = report_from(result) or (result.get('content') or '').strip()
        self.finish('killed', report or fallback[:1200] or
                    'Stopped early; the worker did not produce a report.')

    # ---- subagents of this worker (local processes) ----
    def child_status(self, child_id):
        try:
            return json.loads((self.children[child_id]['dir'] / 'status.json').read_text())
        except (OSError, ValueError, KeyError):
            return {}

    def child_state(self, child_id):
        status = self.child_status(child_id)
        state = status.get('state', 'starting')
        process = self.children[child_id]['process']
        if state not in TERMINAL and process.poll() is not None:
            # The process ended without a final status: record that as a failure.
            state = 'failed'
            status.update(state='failed', report=status.get('report') or
                          f'Subagent process exited (code {process.returncode}) without a report.')
            write_json(self.children[child_id]['dir'] / 'status.json', status)
        return state

    def active_children(self):
        return [cid for cid in self.children if self.child_state(cid) not in TERMINAL]

    def undelivered_reports(self):
        found = []
        for cid in self.children:
            if cid in self.child_reports_delivered or self.child_state(cid) not in TERMINAL:
                continue
            status = self.child_status(cid)
            found.append((cid, status.get('state'), (status.get('report') or 'No report was produced.').strip()))
        return found

    def deliver_child_reports(self):
        reports = self.undelivered_reports()
        for cid, state, report in reports:
            self.messages.append({'role': 'user', 'content':
                f'[Subagent {cid} finished: {state}]\n{report}\n[End subagent report]'})
            self.child_reports_delivered.add(cid)
            print(f'\n[Subagent {cid} finished ({state}); report added]', flush=True)
        return len(reports)

    def unpaused_sleep(self, seconds):
        """Sleep; return the time that counted (pauses do not count toward deadlines)."""
        paused = (self.job_dir / 'pause.flag').exists()
        time.sleep(seconds)
        return 0 if paused else seconds

    def spawn_child(self, args):
        for field in ('task', 'completion_criteria', 'report_back'):
            if not isinstance(args.get(field), str) or not args[field].strip():
                return {'error': f'Subagent requires a nonempty {field}.'}
        active = self.active_children()
        if len(active) >= self.child_limit:
            return {'error': f'{len(active)} of your subagents are running; your limit is '
                             f'{self.child_limit}. Wait for a report or stop one first.'}
        child_id = f'{self.spec["id"]}_s{len(self.children) + 1}'
        directory = self.job_dir / 'children' / child_id
        directory.mkdir(parents=True, exist_ok=False)
        write_json(directory / 'spec.json', {
            'id': child_id, 'parent': self.spec['id'], 'task': args['task'],
            'completion_criteria': args['completion_criteria'], 'report_back': args['report_back'],
            'effort': 40, 'model': self.model,
            'options': dict(self.options, limits=self.limits[1:])})
        log = (directory / 'worker.log').open('ab')
        process = subprocess.Popen(
            [sys.executable, '-u', str(Path(__file__).resolve()),
             '--job-dir', str(directory)],
            cwd=backend.workdir(), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        log.close()
        self.children[child_id] = {'dir': directory, 'process': process}
        self.status(self.status_state(), children=sorted(self.children))
        print(f'\n[Spawned subagent {child_id}; awaiting acknowledgement]', flush=True)
        waited = 0.0
        while waited < CHILD_ACCEPT_SECONDS:
            if self.pending_kill() is not None:
                return {'id': child_id, 'error': 'You are being stopped; the subagent will be stopped too.'}
            status = self.child_status(child_id)
            if status.get('accepted'):
                return {'id': child_id, 'status': 'accepted',
                        'report_delivery': 'automatically in your conversation'}
            if self.child_state(child_id) in TERMINAL:
                self.child_reports_delivered.add(child_id)
                return {'id': child_id, 'error': self.child_status(child_id).get('report')
                        or 'Subagent ended before accepting.'}
            waited += self.unpaused_sleep(0.25)
        self.kill_child(child_id, 'No acknowledgement in time.', 'parent agent')
        return {'id': child_id, 'error': 'Subagent did not acknowledge in time; it is being stopped.'}

    def status_state(self):
        try:
            return json.loads((self.job_dir / 'status.json').read_text()).get('state', 'running')
        except (OSError, ValueError):
            return 'running'

    def kill_child(self, child_id, reason, requested_by='parent agent'):
        if child_id not in self.children:
            return {'error': 'No such subagent of yours: ' + str(child_id)}
        if self.child_state(child_id) in TERMINAL:
            return {'error': 'Subagent already finished; its report arrives automatically.'}
        path = self.children[child_id]['dir'] / 'kill.json'
        if not path.exists():
            write_json(path, {'reason': str(reason or '').strip()[:2000],
                              'requested_by': requested_by, 'time': time.time()})
        return {'id': child_id, 'status': 'kill sent',
                'detail': 'Its subagents (if any) are stopped first; then it reports. '
                          'The report arrives automatically.'}

    def terminate_children(self, reason):
        """Recursive kill: stop every running child, wait for their reports, return the prefix."""
        active = self.active_children()
        if active:
            print(f'\n[Stopping {len(active)} subagent(s) first]', flush=True)
            self.status('reporting', kill_requested=True, stopping_children=active)
        for cid in active:
            self.kill_child(cid, reason, 'parent agent')
        waited = 0.0
        while self.active_children() and waited < CHILD_KILL_SECONDS:
            waited += self.unpaused_sleep(0.5)
        for cid in self.active_children():
            process = self.children[cid]['process']
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
            status = self.child_status(cid)
            status.update(state='failed', report='Stopped without a report (no response in time).')
            write_json(self.children[cid]['dir'] / 'status.json', status)
        reports = self.undelivered_reports()
        self.child_reports_delivered.update(cid for cid, _, _ in reports)
        if not reports:
            return ''
        lines = ['Your subagents terminated and gave these finishing reports:']
        for number, (cid, state, report) in enumerate(reports, 1):
            lines.append(f'Report {number} ({cid}, {state}): {report}')
        return '\n'.join(lines) + '\n——————\n'

    def wait_for_child_report(self):
        while not self.undelivered_reports():
            if self.pending_kill() is not None or self.pending_checkin():
                return
            self.wait_if_paused()
            time.sleep(0.5)

    def checkin_message(self):
        item = self.pending_checkin()
        if item and self.checkin_id != getattr(self, 'injected_checkin_id', None):
            self.messages.append({'role': 'user', 'content':
                'MAIN AGENT CHECK-IN: ' + item['message'] + '\n'
                'Before any more shell commands, call submit_report with your response. '
                'Then continue your assigned task.'})
            self.injected_checkin_id = self.checkin_id
            print('\n[Main agent check-in received; shell gated until report]', flush=True)
        return item

    def submit_checkin(self, arguments):
        if not self.checkin_id:
            return {'error': 'No check-in is pending.'}
        response = str(arguments.get('response', '')).strip()
        if not response:
            return {'error': 'A nonempty response is required.'}
        item = {'id': self.checkin_id, 'response': response, 'time': time.time()}
        self.responded_checkins.add(self.checkin_id)
        self.checkin_id = None
        self.status('running', checkin_response=item)
        print('\n[Check-in report sent to main agent]', flush=True)
        return {'delivered': True}

    def budget_report(self):
        """Allow only a 4k-output report, with no shell access."""
        print(f'\n[{LIMIT_TEXT}-token context limit; reporting to main agent]', flush=True)
        self.status('reporting')
        prefix = self.terminate_children('Your parent agent reached its context limit.')
        self.messages.append({'role': 'user', 'content': prefix +
            f'Your {LIMIT_TEXT}-token working context is exhausted. Stop the task now. '
            'You have at most 4,000 output tokens to call submit_report with a short '
            'failure/progress report for the main agent. Include current state, running '
            'processes, findings and blockers. No other tool call is permitted.'})
        fallback = ''
        while self.report_output_used < REPORT_OUTPUT_BUDGET:
            remaining = REPORT_OUTPUT_BUDGET - self.report_output_used
            result = self.generate(self.messages, [REPORT_TOOL], 40,
                                   max_tokens=remaining, report_phase=True)
            self.messages.append(result)
            fallback = (result.get('content') or fallback).strip()
            calls = result.get('tool_calls', [])
            for call in calls:
                name = call.get('function', {}).get('name')
                try:
                    arguments = json.loads(call['function']['arguments'])
                    report = str(arguments.get('response', '')).strip()
                except (ValueError, TypeError):
                    report = ''
                if name == 'submit_report' and report:
                    self.finish('budget_exhausted', report)
                    return
                self.messages.append({'role': 'tool', 'tool_call_id': call['id'],
                    'content': json.dumps({'error': 'Only submit_report is permitted.'})})
            self.messages.append({'role': 'user', 'content':
                'Call submit_report now with your short report. Do not call any other tool.'})
        self.finish('budget_exhausted', fallback[:1200] or
                    'Context limit reached; the worker did not submit a report.')

    def finish(self, state, report):
        report = report.strip() or 'No report was produced.'
        (self.job_dir / 'report.txt').write_text(report + '\n')
        self.status(state, report=report, finished_at=time.time())
        print('\n[Finished: ' + state + ']\n' + report, flush=True)

    def run(self):
        self.status('starting')
        handshake = [
            {'role': 'system', 'content': self.messages[0]['content']
             + '\n\nTask to assess:\n' + self.assignment()},
            {'role': 'user', 'content': (
                'Do not perform the task yet. Reply with exactly ACCEPTED if you will '
                'take it, or DECLINED: followed by a brief reason. This reply is only '
                'an acknowledgement.')},
        ]
        answer = self.generate(handshake, [], 40)
        if answer is None:
            self.budget_report()
            return
        acceptance = (answer.get('content') or '').strip()
        if not acceptance.startswith('ACCEPTED'):
            self.finish('declined', (acceptance or 'No acceptance response from model.')[:2_000])
            return
        self.messages.append(answer)
        self.accepted = True
        self.status('accepted', accepted=True, acceptance=acceptance)
        print('\n[Accepted. Working on task.]', flush=True)
        self.messages.append({'role': 'user', 'content': 'Proceed with the assigned task. Use TASK_COMPLETE or TASK_FAILED for your final report.'})
        self.status('running', accepted=True)
        while True:
            self.wait_if_paused()
            if self.pending_kill() is not None:
                self.kill_report()
                return
            self.deliver_child_reports()
            self.checkin_message()
            available_tools = [REPORT_TOOL] if self.checkin_id else self.tools
            context = self.count_prompt(self.messages, available_tools, 40)
            self.observe_context(context)
            self.status('running')
            if self.work_limit_reached():
                self.budget_report()
                return
            if self.warn_context():
                continue
            result = self.generate(self.messages, available_tools, 40,
                                   prompt_tokens=context)
            if self.pending_kill() is not None:
                if result is not None and not result.get('tool_calls'):
                    self.messages.append(result)
                self.kill_report()
                return
            if result is None:
                self.budget_report()
                return
            self.messages.append(result)
            calls = result.get('tool_calls', [])
            if calls:
                for call in calls:
                    name = call.get('function', {}).get('name')
                    try:
                        arguments = json.loads(call['function']['arguments'])
                        self.pending_checkin()
                        if name == 'submit_report' and self.work_limit_reached():
                            report = str(arguments.get('response', '')).strip()
                            if report:
                                self.finish('budget_exhausted', report)
                                return
                        if self.work_limit_reached():
                            outcome = {'error': f'{LIMIT_TEXT}-token context limit reached; only final report is permitted.'}
                        elif self.pending_kill() is not None:
                            outcome = {'error': 'You are being stopped; no further tools run.'}
                        elif name == 'shell' and self.checkin_id:
                            outcome = {'error': 'Main agent check-in pending. Call submit_report first.'}
                        elif name == 'shell':
                            outcome = self.shell(arguments)
                        elif name == 'submit_report':
                            outcome = self.submit_checkin(arguments)
                        elif name == 'subagent' and self.child_limit:
                            outcome = self.spawn_child(arguments)
                        elif name == 'subagent_kill' and self.child_limit:
                            outcome = self.kill_child(str(arguments.get('id', '')),
                                                      arguments.get('reason', ''), 'parent agent')
                        else:
                            outcome = {'error': 'Unknown tool: ' + str(name)}
                    except Exception as exc:
                        outcome = {'error': str(exc)}
                    self.messages.append({'role': 'tool', 'tool_call_id': call['id'],
                                          'content': json.dumps(outcome)})
                    self.observe_context(self.count_prompt(self.messages, self.tools, 40))
                    tool_state = outcome.get('audit', outcome.get('exit_code', 'ok' if outcome.get('delivered') else 'error'))
                    print(f'\n[Tool {name}: {tool_state}]', flush=True)
                if self.pending_kill() is not None:
                    self.kill_report()
                    return
                if self.work_limit_reached():
                    self.budget_report()
                    return
            else:
                content = (result.get('content') or '').strip()
                if self.work_limit_reached():
                    self.budget_report()
                    return
                if self.checkin_id:
                    continue
                running = self.active_children()
                if running and (content.startswith('TASK_COMPLETE') or content.startswith('TASK_FAILED')):
                    self.messages.append({'role': 'user', 'content': (
                        f'You cannot finish yet: your subagents {", ".join(running)} are still running. '
                        'End your reply without TASK_COMPLETE/TASK_FAILED to wait for their reports, '
                        'or stop them with subagent_kill.')})
                    continue
                if running or self.undelivered_reports():
                    print('\n[Waiting for subagent reports]', flush=True)
                    self.status('waiting')
                    self.wait_for_child_report()
                    continue
                if content.startswith('TASK_COMPLETE'):
                    self.finish('complete', content.removeprefix('TASK_COMPLETE').strip(' :\n'))
                    return
                if content.startswith('TASK_FAILED'):
                    self.finish('failed', content.removeprefix('TASK_FAILED').strip(' :\n'))
                    return
                self.messages.append({'role': 'user', 'content': (
                    'Continue working. If the completion criteria are met, start your final '
                    'reply with TASK_COMPLETE; if impossible, start with TASK_FAILED.')})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job-dir', required=True)
    args = parser.parse_args()
    agent = Agent(args.job_dir)
    try:
        agent.run()
    except BaseException as exc:
        for child in agent.children.values():
            if child['process'].poll() is None:
                child['process'].terminate()
        agent.finish('failed', f'Subagent stopped: {type(exc).__name__}: {str(exc)[:500]}')
        raise


if __name__ == '__main__':
    main()
