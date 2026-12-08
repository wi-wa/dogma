"""Launch and track subagent workers as local background processes.

Each top-level worker gets a job directory <state>/subagents/<id>/ with spec.json; the worker writes status.json
there and reads checkin.json, kill.json and pause.flag. Its own subagents live under <job dir>/children/<child id>/
with the same files. The harness keeps one manifest per top-level worker in <state>/subagents/<id>.json.
"""
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from contextlib import contextmanager

import backend

ROOT = Path(__file__).resolve().parent
TERMINAL = {'complete', 'failed', 'declined', 'budget_exhausted', 'killed'}
MAX_SUBAGENTS = 8
KILL_THINKING_TOKENS = 2048
# Nested setting [x, y, z]: main runs x, each of those runs y, each of those z, the last level is a leaf.
# All levels share this machine, so the whole tree is capped.
MAX_TOTAL_WORKERS = 8
MAX_DEPTH = 4
TOP_ID = r'\d{8}T\d{6}_[0-9a-f]{6}'


def parse_limits(text):
    """'[2,1]', '2,1', '2 1' or '3' -> [2, 1] / [3]; '[0]' or '0' -> [0] (off)."""
    cleaned = str(text).strip().strip('[]').replace(',', ' ').split()
    if not cleaned or not all(part.isdecimal() for part in cleaned):
        raise ValueError('Use /subagents [x,y,...] with whole numbers, e.g. [2,1]; [0] turns subagents off')
    values = [int(part) for part in cleaned]
    while len(values) > 1 and values[-1] == 0:
        values.pop()
    if values == [0]:
        return [0]
    if 0 in values:
        raise ValueError('0 may only appear as [0] (off) or at the end')
    if len(values) > MAX_DEPTH:
        raise ValueError(f'At most {MAX_DEPTH} levels')
    if total_workers(values) > MAX_TOTAL_WORKERS:
        raise ValueError(f'{values} allows {total_workers(values)} workers in total; the limit '
                         f'is {MAX_TOTAL_WORKERS} (x + x*y + x*y*z ...)')
    return values


def total_workers(limits):
    total, width = 0, 1
    for value in limits:
        width *= value
        total += width
    return total


def describe_limits(limits):
    if not limits or limits == [0]:
        return 'OFF. Subagent tools are unavailable.'
    plural = lambda n: f'{n} subagent' + ('' if n == 1 else 's')
    parts = [f'you may run up to {plural(limits[0])} at once']
    for depth, value in enumerate(limits[1:], 1):
        who = 'each of your subagents' if depth == 1 else 'each of their subagents'
        parts.append(f'{who} may run up to {plural(value)} of its own')
    parts.append('the last level cannot spawn any' if len(limits) > 1
                 else 'your subagents cannot spawn their own')
    return f'setting {limits}: ' + '; '.join(parts) + '.'


def split_id(node_id):
    match = re.fullmatch(rf'({TOP_ID})((?:_s\d{{1,3}}){{0,{MAX_DEPTH}}})', str(node_id))
    if not match:
        return None, []
    return match.group(1), re.findall(r'_s\d+', match.group(2))


def node_dir(item, node_id):
    top, suffixes = split_id(node_id)
    path, current = Path(item['job_dir']), top
    for suffix in suffixes:
        current += suffix
        path = path / 'children' / current
    return path


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, path)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def local_root(state):
    directory = Path(state) / 'subagents'
    directory.mkdir(parents=True, exist_ok=True)
    return directory


@contextmanager
def locked(state):
    directory = local_root(state)
    with (directory / '.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield directory
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def manifests(state):
    for path in sorted(local_root(state).glob('*.json')):
        item = read_json(path)
        if isinstance(item, dict) and item.get('id') and item.get('job_dir'):
            yield path, item


def job_ids(state):
    return {item['id'] for _, item in manifests(state)}


def pid_alive(pid):
    if not isinstance(pid, int) or pid <= 1:
        return False
    try:
        done, _ = os.waitpid(pid, os.WNOHANG)   # reap our own finished children
        if done == pid:
            return False
    except ChildProcessError:
        pass
    except OSError:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def run_alive(item):
    return pid_alive(item.get('pid'))


def status_of(item):
    return read_json(Path(item['job_dir']) / 'status.json')


def poll_one(path, item):
    if item.get('state') in TERMINAL:
        return item
    status = status_of(item)
    if status:
        item.update({key: status.get(key, item.get(key)) for key in
                     ('state', 'accepted', 'report', 'tokens_used', 'context_tokens',
                      'peak_context_tokens', 'warning_issued', 'report_output_tokens',
                      'checkin_response', 'updated_at', 'finished_at')})
        if (item.get('checkin_pending') and
                (status.get('checkin_response') or {}).get('id') == item['checkin_pending']):
            item.pop('checkin_pending', None)
    if item.get('state') not in TERMINAL and not run_alive(item):
        status = status_of(item) or {}
        if status.get('state') in TERMINAL:
            item.update(state=status['state'], report=status.get('report'))
        else:
            item.update(state='failed', report=item.get('report') or 'Subagent process ended before writing a report.')
    atomic_json(path, item)
    return item


def poll_jobs(state):
    return [poll_one(path, item) for path, item in list(manifests(state))]


def start(state, args, limit=MAX_SUBAGENTS, options=None):
    limit = max(0, min(MAX_SUBAGENTS, int(limit)))
    if limit == 0:
        return {'error': 'Subagents are disabled by the operator (limit 0).'}
    for field in ('task', 'completion_criteria', 'report_back'):
        if not isinstance(args.get(field), str) or not args[field].strip():
            raise ValueError(f'Subagent requires a nonempty {field}.')
    with locked(state) as directory:
        jobs = poll_jobs(state)
        busy = [job for job in jobs if job.get('state') not in TERMINAL]
        if len(busy) >= limit:
            return {'error': f'{len(busy)} subagents are running and the operator limit is {limit}. '
                             'Wait for a report before spawning another.'}
        job_id = time.strftime('%Y%m%dT%H%M%S', time.gmtime()) + '_' + os.urandom(3).hex()
        job_dir = directory / job_id
        job_dir.mkdir()
        atomic_json(job_dir / 'spec.json', {'id': job_id, 'task': args['task'],
                                           'completion_criteria': args['completion_criteria'],
                                           'report_back': args['report_back'], 'effort': 40,
                                           'options': options or {}, 'model': backend.model()})
        item = {'id': job_id, 'state': 'starting', 'accepted': False, 'job_dir': str(job_dir),
                'run_name': f'subagent {job_id}', 'log': str(job_dir / 'worker.log'), 'started_at': time.time()}
        path = directory / f'{job_id}.json'
        try:
            with open(job_dir / 'worker.log', 'ab') as log:
                process = subprocess.Popen([sys.executable, '-u', str(ROOT / 'subagent_worker.py'),
                                            '--job-dir', str(job_dir)],
                                           cwd=backend.workdir(), stdin=subprocess.DEVNULL, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
            item['pid'] = process.pid
            atomic_json(path, item)
        except Exception as exc:
            item.update(state='failed', report=str(exc))
            atomic_json(path, item)
            return {'error': str(exc), 'id': job_id}
    return {'id': job_id, 'state': 'starting', 'run_name': item['run_name']}


def request_checkin(state, job_id, message):
    if not isinstance(job_id, str) or not re.fullmatch(r'[A-Za-z0-9_]{1,80}', job_id):
        return {'error': 'Invalid subagent ID.'}
    if not message.strip():
        return {'error': 'Check-in message must be nonempty.'}
    with locked(state) as directory:
        path = directory / f'{job_id}.json'
        if not path.exists():
            return {'error': 'No such subagent.'}
        item = poll_one(path, json.loads(path.read_text()))
        if item.get('state') in TERMINAL:
            return {'error': 'Subagent already finished.', 'report': item.get('report')}
        if item.get('checkin_pending'):
            return {'error': 'A previous check-in is still pending.'}
        response_id = (item.get('checkin_response') or {}).get('id')
        if response_id and item.get('delivered_checkin_id') != response_id:
            return {'error': 'The previous check-in response has not reached the main agent yet.'}
        checkin_id = os.urandom(6).hex()
        atomic_json(Path(item['job_dir']) / 'checkin.json', {'id': checkin_id, 'message': message})
        item['checkin_pending'] = checkin_id
        atomic_json(path, item)
        return {'id': job_id, 'checkin_id': checkin_id,
                'status': 'sent; shell calls blocked until submit_report',
                'report_delivery': 'automatically at the next safe boundary'}


def request_kill(state, job_id, reason, requested_by):
    """Tell a worker to stop: 2,048 thinking tokens, then a forced report."""
    top, suffixes = split_id(job_id)
    if top is None:
        return {'error': 'Invalid subagent ID.'}
    if suffixes:
        return request_nested_kill(state, top, job_id, reason, requested_by)
    with locked(state) as directory:
        path = directory / f'{job_id}.json'
        if not path.exists():
            return {'error': 'No such subagent.'}
        item = poll_one(path, json.loads(path.read_text()))
        if item.get('state') in TERMINAL:
            return {'error': 'Subagent already finished.', 'state': item.get('state')}
        if item.get('kill_requested_at'):
            return {'id': job_id, 'status': 'kill already requested; report pending'}
        atomic_json(Path(item['job_dir']) / 'kill.json',
                    {'reason': str(reason or '').strip()[:2000], 'requested_by': requested_by,
                     'time': time.time(), 'thinking_tokens': KILL_THINKING_TOKENS})
        item['kill_requested_at'] = time.time()
        item['kill_requested_by'] = requested_by
        atomic_json(path, item)
    return {'id': job_id, 'status': 'kill sent',
            'detail': f'The worker gets {KILL_THINKING_TOKENS:,} thinking tokens, then must write '
                      'its report. The report arrives automatically.'}


def request_nested_kill(state, top, node_id, reason, requested_by):
    item = read_json(local_root(state) / f'{top}.json')
    if not item:
        return {'error': 'No such subagent.'}
    directory = node_dir(item, node_id)
    status = read_json(directory / 'status.json')
    if status is None:
        return {'error': 'No such subagent.'}
    if status.get('state') in TERMINAL:
        return {'error': 'Subagent already finished.', 'state': status.get('state')}
    atomic_json(directory / 'kill.json', {'reason': str(reason or '').strip()[:2000],
                                          'requested_by': requested_by, 'time': time.time()})
    return {'id': node_id, 'status': 'kill sent',
            'detail': 'Its subagents (if any) are stopped first; then it reports to its parent.'}


def nodes(item):
    """The job directory of a top-level worker and every descendant's, depth-first."""
    root = Path(item['job_dir'])
    return [root] + sorted(spec.parent for spec in root.rglob('spec.json') if spec.parent != root)


def tree(item):
    """Every node under a top-level worker, depth-first, as dicts (depth 0 = the worker)."""
    root, out = Path(item['job_dir']), []
    for node in nodes(item):
        status = read_json(node / 'status.json') or {}
        out.append({'id': node.name, 'depth': len(node.relative_to(root).parts) // 2,
                    'state': status.get('state', 'starting'), 'tokens_used': status.get('tokens_used', 0),
                    'kill': (node / 'kill.json').exists()})
    return out


def signal_group(pid, signum):
    if isinstance(pid, int) and pid > 1:
        try:
            os.killpg(pid, signum)
        except (ProcessLookupError, PermissionError):
            pass


def signal_pid(pid, signum):
    if isinstance(pid, int) and pid > 1:
        try:
            os.kill(pid, signum)
        except (ProcessLookupError, PermissionError):
            pass


def set_paused(state, should_pause):
    """Pause or resume every running worker and its descendants (pause flag, plus SIGSTOP/SIGCONT for the
    worker and its running shell command)."""
    results = []
    for _, item in manifests(state):
        if item.get('state') in TERMINAL:
            continue
        for node in nodes(item):
            flag = node / 'pause.flag'
            if should_pause:
                flag.touch()
            else:
                flag.unlink(missing_ok=True)
            status = read_json(node / 'status.json') or {}
            pid, shell_pid = status.get('pid'), status.get('shell_pid')
            signum = signal.SIGSTOP if should_pause else signal.SIGCONT
            if should_pause:
                signal_group(shell_pid, signum)
                signal_pid(pid, signum)
            else:
                signal_pid(pid, signum)
                signal_group(shell_pid, signum)
        results.append((item['id'], 0, ''))
    return results


def set_sandbox_paused(should_pause):
    """Docker mode: freeze the container itself, including background jobs started by tool calls."""
    if backend.sandbox() != 'docker':
        return
    result = backend.docker('pause' if should_pause else 'unpause', os.environ['DOGMA_CONTAINER'], timeout=15)
    if result.returncode and 'not paused' not in result.stderr and 'already paused' not in result.stderr:
        raise OSError('Container pause sync failed: ' + result.stderr.strip()[:300])


def get(state, job_id):
    if not isinstance(job_id, str) or not re.fullmatch(r'[A-Za-z0-9_]{1,80}', job_id):
        return None
    path = local_root(state) / f'{job_id}.json'
    if not path.exists():
        return None
    return poll_one(path, json.loads(path.read_text()))


def stop(state, job_id, reason):
    """Hard-stop a worker and all its descendants now (no report)."""
    if not isinstance(job_id, str) or not re.fullmatch(r'[A-Za-z0-9_]{1,80}', job_id):
        return
    path = local_root(state) / f'{job_id}.json'
    item = read_json(path)
    if not item or item.get('state') in TERMINAL:
        return
    for node in reversed(nodes(item)):
        status = read_json(node / 'status.json') or {}
        for pid in (status.get('shell_pid'),):
            signal_group(pid, signal.SIGTERM)
            signal_group(pid, signal.SIGCONT)
        signal_pid(status.get('pid'), signal.SIGTERM)
        signal_pid(status.get('pid'), signal.SIGCONT)
    signal_pid(item.get('pid'), signal.SIGTERM)
    signal_pid(item.get('pid'), signal.SIGCONT)
    item.update(state='failed', report=reason, finished_at=time.time(), cleaned=True)
    atomic_json(path, item)


def stop_all(state, reason):
    for _, item in manifests(state):
        if item.get('state') not in TERMINAL:
            stop(state, item['id'], reason)


def cleanup_finished(state, item):
    if item.get('state') not in TERMINAL or item.get('cleaned'):
        return
    if run_alive(item):
        return
    item['cleaned'] = True
    atomic_json(local_root(state) / f"{item['id']}.json", item)
