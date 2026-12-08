#!/usr/bin/env python3
"""One subagent worker: `worker.py JOB_DIR`, started by subagents.py or by a parent worker.

It reads its task from JOB_DIR/spec.json, uses the same model and runs commands in the same place as the harness
(backend.py), reports through JOB_DIR/status.json and logs to JOB_DIR/worker.log.
"""
import json, os, sys, time
from pathlib import Path

import backend, subagents
from backend import KILL_THINKING_TOKENS, TERMINAL, read_json, write_json
from prompts import SHELL, SUBAGENT_KILL, SUBMIT_REPORT, WORKER_SUBAGENT

LIMIT = int(os.environ.get('DOGMA_MAX_CONTEXT', '300000'))   # working context, the same as the main agent's
WARN = int(LIMIT * 0.75)
REPORT_BUDGET = 4_000        # output tokens for the report once the limit is reached
EFFORT = 40
CHILD_ACCEPT_SECONDS = 600   # unpaused seconds a new child may take to accept
CHILD_KILL_SECONDS = 900     # unpaused seconds children get to report after a kill
REQUESTERS = {'operator': 'The operator', 'main agent': 'The main agent', 'parent agent': 'Your parent agent'}
DONE, FAILED = 'TASK_COMPLETE', 'TASK_FAILED'


def say(text):
    print('\n' + text, flush=True)


def user(text):
    return {'role': 'user', 'content': text}


def report_in(result):
    """The text of a submit_report call in an assistant message, or ''."""
    for call in result.get('tool_calls', []):
        try:
            text = str(json.loads(call['function']['arguments']).get('response', '')).strip()
        except (ValueError, TypeError, AttributeError):
            continue
        if call['function']['name'] == 'submit_report' and text:
            return text
    return ''


class Agent:
    def __init__(self, job_dir):
        self.dir = Path(job_dir)
        self.spec = read_json(self.dir / 'spec.json')
        self.options = self.spec.get('options') or {}
        # limits[0] = how many subagents this worker may run at once; the rest is passed down. [] = a leaf.
        self.limits = [int(x) for x in self.options.get('limits', []) if int(x) > 0]
        self.reports_delivered = set()
        self.tools = [SHELL, SUBMIT_REPORT] + ([WORKER_SUBAGENT, SUBAGENT_KILL] if self.limits else [])
        self.used = self.peak = self.report_used = 0           # context now, its peak, report output tokens
        self.measured = (0, 0)                                 # last real token count, and at how many messages
        self.warned = self.accepted = False
        self.shell_pid = self.checkin_id = self.injected_checkin = self.kill_request = None
        self.answered_checkins = set()
        nesting = ' You cannot spawn subagents of your own.'
        if self.limits:
            below = (f'each of them may run up to {self.limits[1]} of its own' if len(self.limits) > 1
                     else 'they cannot spawn further subagents')
            nesting = (f' You may run up to {self.limits[0]} subagents of your own at once with the subagent tool '
                       f'({below}). Their reports arrive automatically; to wait for them, end your reply without '
                       f'{DONE}/{FAILED}. You cannot finish while your subagents are running: wait for their reports '
                       'or stop them with subagent_kill. Stopping is recursive: a stopped subagent first has its own '
                       'subagents stopped and receives their final reports.')
        self.task = '\n\n'.join(f'{title}:\n{self.spec[key]}' for title, key in (
            ('TASK', 'task'), ('COMPLETION CRITERIA', 'completion_criteria'), ('REPORT BACK', 'report_back')))
        self.messages = [{'role': 'system', 'content': (
            'You are a research agent working as a subagent of a main agent. Your working directory is '
            f'{backend.shown_workdir()}. Use the shell tool for commands and file operations. You share the working '
            'directory with the main agent and other workers. Work only on the assigned task. When the completion '
            f'criteria are met, begin your final answer with {DONE} and include the requested report. If you cannot '
            f'complete the task, begin your final answer with {FAILED} and explain briefly. Your working context is '
            f'limited to {LIMIT:,} tokens, counting input and output once; you are warned at {WARN:,}. At the limit '
            'you have up to 4,000 more output tokens to call submit_report, and all other tools are blocked. The '
            'main agent may send a check-in message. When it arrives, call submit_report with your answer before '
            'using shell again. An explicit operator pause of the main agent pauses you and all your subagents; you '
            'keep working when the main agent merely finishes a turn to wait. The operator, the main agent or your '
            'parent agent may also stop you early. If you have subagents, they are stopped first and you receive '
            f'their final reports; then you get {KILL_THINKING_TOKENS:,} tokens to think before you must write your '
            f'report.{nesting} Shell tool calls run without a separate approval prompt. '
            + self.options.get('where', ''))}, user(self.task)]

    # ---- state shared with the harness ----
    def paused(self):
        return (self.dir / 'pause.flag').exists()

    def wait_if_paused(self):
        while self.paused():
            time.sleep(0.1)

    def status(self, state=None, **extra):
        current = read_json(self.dir / 'status.json', {})
        current.update({'id': self.spec['id'], 'state': state or current.get('state', 'running'),
                        'accepted': current.get('accepted', False), 'pid': os.getpid(), 'shell_pid': self.shell_pid,
                        'tokens_used': self.used, 'peak_context_tokens': self.peak, 'updated_at': time.time(), **extra})
        write_json(self.dir / 'status.json', current)

    def finish(self, state, report):
        report = report.strip() or 'No report was produced.'
        (self.dir / 'report.txt').write_text(report + '\n')
        self.status(state, report=report, finished_at=time.time())
        say(f'[Finished: {state}]\n{report}')

    def pending_checkin(self):
        item = read_json(self.dir / 'checkin.json')
        if not item or item.get('id') in self.answered_checkins:
            return None
        self.checkin_id = item.get('id')
        return item

    def pending_kill(self):
        if self.kill_request is None and (self.dir / 'kill.json').exists():
            self.kill_request = read_json(self.dir / 'kill.json', {})
        return self.kill_request is not None

    # ---- model ----
    def observe(self, tokens):
        # The peak is kept: a later, smaller count must not erase a limit that was already reached.
        self.used, self.peak = int(tokens), max(self.peak, int(tokens))

    def count(self, conversation, tools):
        """Prompt size: the last real usage report plus an estimate for the messages added since."""
        tokens, at = self.measured
        if tokens and conversation is self.messages and at <= len(conversation):
            return tokens + backend.estimate_tokens(conversation[at:])
        return backend.estimate_tokens(conversation, tools)

    def generate(self, conversation, tools, effort=EFFORT, max_tokens=None, report_phase=False):
        """One completion as an assistant message, or None when the working context is used up."""
        self.wait_if_paused()
        prompt = self.count(conversation, tools)
        if not report_phase:
            self.observe(prompt)
            if self.peak >= LIMIT:
                return None
            max_tokens = (LIMIT if self.warned or prompt >= WARN else WARN) - prompt     # stop at the next boundary
        conn, response = backend.open_stream(conversation, effort, tools, max_tokens)
        reply, phase, polled, cut = backend.Reply(), None, 0.0, None
        try:
            for line in response:
                self.wait_if_paused()
                if self.accepted and not report_phase and time.monotonic() - polled >= 0.2:
                    polled = time.monotonic()
                    cut = ('kill requested' if self.pending_kill() else
                           'main agent check-in' if not self.checkin_id and self.pending_checkin() else None)
                    if cut:
                        say(f'[Generation stopped: {cut}]')
                        break
                for kind, text in zip(('Thinking', 'Assistant'), reply.feed(line)):
                    if text:
                        if phase != kind:
                            say(f'[{kind}]')
                            phase = kind
                        print(text, end='', flush=True)
                if reply.done:
                    break
        finally:
            conn.close()
        if not reply.done and not cut:
            raise RuntimeError('Model stream ended before [DONE].')
        usage = reply.usage or {}     # without a usage report, bytes are a safe overestimate of the output
        output = int(usage.get('completion_tokens')
                     or len((reply.content + reply.reasoning + json.dumps(reply.calls)).encode()))
        self.observe(int(usage.get('prompt_tokens') or prompt) + output)
        if conversation is self.messages:
            self.measured = (self.used, len(conversation) + 1)
        self.report_used += output if report_phase else 0
        self.status('reporting' if report_phase else 'running')
        if cut or reply.finish == 'length':
            reply.calls = {}          # interrupted, or the token limit cut through a call's JSON arguments
        say(f'[{self.used:,} context tokens]')
        return reply.message()

    def ask_report(self, effort, max_tokens):
        """One report-only generation: (assistant message, submitted report or '', plain reply text)."""
        result = self.generate(self.messages, [SUBMIT_REPORT], effort, max_tokens, report_phase=True)
        self.messages.append(result)
        return result, report_in(result), (result.get('content') or '').strip()

    def refuse_calls(self, result, error):
        for call in result.get('tool_calls', []):
            self.messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps({'error': error})})

    def kill_report(self):
        """Stopped early: subagents first, then thinking tokens, then a forced report with thinking off."""
        who = REQUESTERS.get(self.kill_request.get('requested_by'), 'The main agent')
        reason = (self.kill_request.get('reason') or '').strip()
        say(f'[Kill requested by {who.lower()}; reporting]')
        self.status('reporting', kill_requested=True)
        self.messages.append(user(
            self.terminate_children('Your parent agent is being stopped.')
            + f'STOP. {who} is terminating you now.' + (f' Reason: {reason}' if reason else '') + '\n'
            f'You have {KILL_THINKING_TOKENS:,} tokens of reasoning left. When they run out you will be cut off and '
            'forced to write your report immediately, with no further thinking. Do not start or continue any work. '
            'No tool other than submit_report is available. Use the remaining tokens only to decide what to report, '
            'then call submit_report with: what you did, what you found, the current state of files and any '
            'processes you left running, and what remains unfinished.'))
        result, report, fallback = self.ask_report(EFFORT, KILL_THINKING_TOKENS)
        if not report:
            self.refuse_calls(result, 'Reasoning budget exhausted.')
            self.messages.append(user('Your reasoning budget is spent. You are stopped. Write your report now: call '
                                      'submit_report immediately with what you did and the current state.'))
            _, report, text = self.ask_report(0, KILL_THINKING_TOKENS)
            report = report or text
        self.finish('killed', report or fallback[:1200] or 'Stopped early; the worker did not produce a report.')

    def budget_report(self):
        """The context limit is reached: only a short report is allowed, with no shell access."""
        say(f'[{LIMIT:,}-token context limit; reporting]')
        self.status('reporting')
        self.messages.append(user(
            self.terminate_children('Your parent agent reached its context limit.')
            + f'Your {LIMIT:,}-token working context is exhausted. Stop the task now. You have at most 4,000 output '
            'tokens to call submit_report with a short failure/progress report for the main agent. Include current '
            'state, running processes, findings and blockers. No other tool call is permitted.'))
        fallback = ''
        while self.report_used < REPORT_BUDGET:
            result, report, text = self.ask_report(EFFORT, REPORT_BUDGET - self.report_used)
            if report:
                return self.finish('budget_exhausted', report)
            fallback = text or fallback
            self.refuse_calls(result, 'Only submit_report is permitted.')
            self.messages.append(user('Call submit_report now with your short report. Do not call any other tool.'))
        self.finish('budget_exhausted', fallback[:1200] or 'Context limit reached; the worker did not submit a report.')

    # ---- this worker's own subagents: run by subagents.py, with the job directory as their state directory ----
    def children(self, running=True):
        return [job for job in subagents.poll_jobs(self.dir) if (job['state'] not in TERMINAL) == running]

    def new_reports(self, deliver=True):
        """(id, state, report) of finished children whose reports this worker has not seen yet."""
        found = [(job['id'], job['state'], (job.get('report') or 'No report was produced.').strip())
                 for job in self.children(running=False) if job['id'] not in self.reports_delivered]
        if deliver:
            self.reports_delivered.update(cid for cid, _, _ in found)
        return found

    def unpaused_sleep(self, seconds):
        """Sleep; return the time that counts toward a deadline (pauses do not)."""
        paused = self.paused()
        time.sleep(seconds)
        return 0 if paused else seconds

    def spawn_child(self, args):
        started = subagents.start(self.dir, args, self.limits[0], dict(self.options, limits=self.limits[1:]))
        if started.get('error'):
            return started
        child_id, waited = started['id'], 0.0
        say(f'[Spawned subagent {child_id}; awaiting acknowledgement]')
        while waited < CHILD_ACCEPT_SECONDS:
            if self.pending_kill():
                return {'id': child_id, 'error': 'You are being stopped; the subagent will be stopped too.'}
            job = subagents.load(self.dir, child_id)[1]
            if job.get('accepted'):
                return {'id': child_id, 'status': 'accepted', 'report_delivery': 'automatically in your conversation'}
            if job['state'] in TERMINAL:
                self.reports_delivered.add(child_id)
                return {'id': child_id, 'error': job.get('report') or 'Subagent ended before accepting.'}
            waited += self.unpaused_sleep(0.25)
        self.kill_child(child_id, 'No acknowledgement in time.')
        return {'id': child_id, 'error': 'Subagent did not acknowledge in time; it is being stopped.'}

    def kill_child(self, child_id, reason):
        return subagents.request_kill(self.dir, child_id, reason, 'parent agent', direct=True)

    def terminate_children(self, reason):
        """Recursive kill: stop every running child, wait for their reports, return them as a message prefix."""
        active, waited = [job['id'] for job in self.children()], 0.0
        if active:
            say(f'[Stopping {len(active)} subagent(s) first]')
            self.status('reporting', kill_requested=True, stopping_children=active)
        for cid in active:
            self.kill_child(cid, reason)
        while self.children() and waited < CHILD_KILL_SECONDS:
            waited += self.unpaused_sleep(0.5)
        for job in self.children():
            subagents.stop(self.dir, job['id'], 'Stopped without a report (no response in time).')
        reports = self.new_reports()
        if not reports:
            return ''
        return '\n'.join(['Your subagents terminated and gave these finishing reports:'] + [
            f'Report {n} ({cid}, {state}): {report}' for n, (cid, state, report) in enumerate(reports, 1)]
        ) + '\n——————\n'

    # ---- tools and the main loop ----
    def shell(self, args):
        say('[Shell] ' + args['command'].splitlines()[0][:160])

        def started(pid):       # recorded so a pause can freeze the command and a hard stop can end it
            self.shell_pid = pid
            self.status()
        try:
            return backend.run_command(args['command'], args.get('timeout_seconds'), on_start=started, stop=lambda: (
                'Command interrupted: you are being stopped.' if self.pending_kill() else None))
        finally:
            self.shell_pid = None
            self.status()

    def submit_checkin(self, args):
        response = str(args.get('response', '')).strip()
        if not self.checkin_id or not response:
            return {'error': 'A nonempty response is required.' if self.checkin_id else 'No check-in is pending.'}
        self.answered_checkins.add(self.checkin_id)
        self.status('running', checkin_response={'id': self.checkin_id, 'response': response, 'time': time.time()})
        self.checkin_id = None
        say('[Check-in report sent to main agent]')
        return {'delivered': True}

    def call_tool(self, name, args):
        self.pending_checkin()
        if self.peak >= LIMIT:
            return {'error': f'{LIMIT:,}-token context limit reached; only the final report is permitted.'}
        if self.pending_kill():
            return {'error': 'You are being stopped; no further tools run.'}
        if name == 'shell' and self.checkin_id:
            return {'error': 'Main agent check-in pending. Call submit_report first.'}
        if name == 'shell':
            return self.shell(args)
        if name == 'submit_report':
            return self.submit_checkin(args)
        if name == 'subagent' and self.limits:
            return self.spawn_child(args)
        if name == 'subagent_kill' and self.limits:
            return self.kill_child(str(args.get('id', '')), args.get('reason', ''))
        return {'error': f'Unknown tool: {name}'}

    def run(self):
        self.status('starting')
        answer = self.generate([
            {'role': 'system', 'content': self.messages[0]['content'] + '\n\nTask to assess:\n' + self.task},
            user('Do not perform the task yet. Reply with exactly ACCEPTED if you will take it, or DECLINED: followed '
                 'by a brief reason. This reply is only an acknowledgement.')], [])
        if answer is None:
            return self.budget_report()
        acceptance = (answer.get('content') or '').strip()
        if not acceptance.startswith('ACCEPTED'):
            return self.finish('declined', (acceptance or 'No acceptance response from model.')[:2000])
        self.messages += [answer, user(f'Proceed with the assigned task. Use {DONE} or {FAILED} for your final report.')]
        self.accepted = True
        self.status('running', accepted=True)
        say('[Accepted. Working on task.]')
        while True:
            self.wait_if_paused()
            if self.pending_kill():
                return self.kill_report()
            for cid, state, report in self.new_reports():
                self.messages.append(user(f'[Subagent {cid} finished: {state}]\n{report}\n[End subagent report]'))
                say(f'[Subagent {cid} finished ({state}); report added]')
            checkin = self.pending_checkin()
            if checkin and self.checkin_id != self.injected_checkin:
                self.injected_checkin = self.checkin_id
                self.messages.append(user(f'MAIN AGENT CHECK-IN: {checkin["message"]}\nBefore any more shell '
                                          'commands, call submit_report with your response. Then continue your '
                                          'assigned task.'))
                say('[Main agent check-in received; shell gated until report]')
            tools = [SUBMIT_REPORT] if self.checkin_id else self.tools
            self.observe(self.count(self.messages, tools))
            self.status('running')
            if self.peak >= LIMIT:
                return self.budget_report()
            if not self.warned and self.peak >= WARN:
                self.warned = True
                self.messages.append(user(
                    f'Context warning: your context reached {self.peak:,} tokens; about {LIMIT - self.peak:,} remain '
                    f'before the {LIMIT:,}-token stop. Finish urgent work and prepare a concise report.'))
                say(f'[Context warning: {self.peak:,}/{LIMIT:,} tokens]')
                continue
            result = self.generate(self.messages, tools)
            if self.pending_kill():
                if result and not result.get('tool_calls'):
                    self.messages.append(result)
                return self.kill_report()
            if result is None:
                return self.budget_report()
            self.messages.append(result)
            for call in result.get('tool_calls', []):
                name = call['function']['name']
                try:
                    args = json.loads(call['function']['arguments'])
                    if name == 'submit_report' and self.peak >= LIMIT and report_in(result):
                        return self.finish('budget_exhausted', report_in(result))
                    outcome = self.call_tool(name, args)
                except Exception as exc:
                    outcome = {'error': str(exc) or type(exc).__name__}
                self.messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps(outcome)})
                self.observe(self.count(self.messages, self.tools))
                say(f'[Tool {name}: {outcome.get("exit_code", "ok" if outcome.get("delivered") else "error")}]')
            content = (result.get('content') or '').strip()
            if self.pending_kill():
                return self.kill_report()
            if self.peak >= LIMIT:
                return self.budget_report()
            if result.get('tool_calls') or self.checkin_id:
                continue
            running = [job['id'] for job in self.children()]
            if running and content.startswith((DONE, FAILED)):
                self.messages.append(user(
                    f'You cannot finish yet: your subagents {", ".join(running)} are still running. End your reply '
                    f'without {DONE}/{FAILED} to wait for their reports, or stop them with subagent_kill.'))
            elif running or self.new_reports(deliver=False):
                say('[Waiting for subagent reports]')
                self.status('waiting')
                while not (self.new_reports(deliver=False) or self.pending_kill() or self.pending_checkin()):
                    self.wait_if_paused()
                    time.sleep(0.5)
            elif content.startswith((DONE, FAILED)):
                done = content.startswith(DONE)
                return self.finish('complete' if done else 'failed', content[len(DONE if done else FAILED):].strip(' :\n'))
            else:
                self.messages.append(user(f'Continue working. If the completion criteria are met, start your final '
                                          f'reply with {DONE}; if impossible, start with {FAILED}.'))


if __name__ == '__main__':
    agent = Agent(sys.argv[1])
    try:
        agent.run()
    except BaseException as exc:
        for job in agent.children():
            subagents.stop(agent.dir, job['id'], 'Its parent agent failed.')
        agent.finish('failed', f'Subagent stopped: {type(exc).__name__}: {str(exc)[:500]}')
        raise
