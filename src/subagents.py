"""Launch and track subagent workers as local background processes, for the harness and for workers alike.

A parent with state directory S keeps each of its workers in a job directory S/subagents/<id>/ holding spec.json. The
worker writes status.json there and reads checkin.json, kill.json and pause.flag; the parent keeps a manifest
S/subagents/<id>.json. A worker's job directory is in turn the state directory for its own subagents.
"""
from contextlib import contextmanager
import fcntl, math, os, re, signal, subprocess, sys, time
from pathlib import Path

import backend
from backend import KILL_THINKING_TOKENS, TERMINAL, read_json, write_json

MAX_WORKERS = 8      # in the whole tree: every level shares this machine
MAX_DEPTH = 4
ID = r'\d{8}T\d{6}_[0-9a-f]{6}'
WORKER = Path(__file__).resolve().parent / 'worker.py'
STATUS_KEYS = ('state', 'accepted', 'report', 'tokens_used', 'checkin_response', 'finished_at')


def parse_limits(text):
    """'[2,1]', '2,1' or '3' -> [2, 1] / [3]: main runs 2 at once, each of those 1; '0' -> [0] (off)."""
    parts = str(text).strip().strip('[]').replace(',', ' ').split()
    if not parts or not all(part.isdecimal() for part in parts):
        raise ValueError('Use /subagents [x,y,...] with whole numbers, e.g. [2,1]; [0] turns subagents off')
    values = [int(part) for part in parts]
    while len(values) > 1 and values[-1] == 0:
        values.pop()
    total = sum(math.prod(values[:depth + 1]) for depth in range(len(values)))
    if 0 in values and values != [0]:
        raise ValueError('0 may only appear as [0] (off) or at the end')
    if len(values) > MAX_DEPTH or total > MAX_WORKERS:
        raise ValueError(f'{values} allows {total} workers on {len(values)} levels; the limits are {MAX_WORKERS} '
                         f'workers in total (x + x*y + ...) and {MAX_DEPTH} levels')
    return values


def describe_limits(limits):
    if limits == [0]:
        return 'OFF. Subagent tools are unavailable.'
    count = lambda n: f'{n} subagent' + ('' if n == 1 else 's')
    parts = [f'you may run up to {count(limits[0])} at once']
    for depth, value in enumerate(limits[1:], 1):
        parts.append(f'each of {"your" if depth == 1 else "their"} subagents may run up to {count(value)} of its own')
    parts.append('the last level cannot spawn any' if len(limits) > 1 else 'your subagents cannot spawn their own')
    return f'setting {limits}: ' + '; '.join(parts) + '.'


def root(state):
    directory = Path(state) / 'subagents'
    directory.mkdir(parents=True, exist_ok=True)
    return directory


@contextmanager
def locked(state):
    with (root(state) / '.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def manifests(state):
    for path in sorted(root(state).glob('*.json')):
        item = read_json(path)
        if isinstance(item, dict) and item.get('id') and item.get('job_dir'):
            yield path, item


def alive(pid):
    if not isinstance(pid, int) or pid <= 1:
        return False
    try:
        if os.waitpid(pid, os.WNOHANG)[0] == pid:   # reap our own finished child
            return False
    except OSError:
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def status(item):
    return read_json(Path(item['job_dir']) / 'status.json', {})


def poll_one(path, item):
    """Bring a manifest up to date with what its worker last wrote."""
    if item.get('state') in TERMINAL:
        return item
    dead = not alive(item.get('pid'))     # checked before reading, so a final status written on exit is not missed
    current = status(item)
    item.update({key: current[key] for key in STATUS_KEYS if key in current})
    if (current.get('checkin_response') or {}).get('id') == item.get('checkin_pending'):
        item.pop('checkin_pending', None)
    if dead and item.get('state') not in TERMINAL:
        item.update(state='failed', report=item.get('report') or 'Subagent process ended before writing a report.')
    write_json(path, item)
    return item


def poll_jobs(state):
    return [poll_one(path, item) for path, item in list(manifests(state))]


def load(state, job_id):
    """(manifest path, up-to-date manifest) of one of this parent's workers, or (None, None)."""
    path = root(state) / f'{job_id}.json'
    if not re.fullmatch(ID, str(job_id)) or not path.exists():
        return None, None
    return path, poll_one(path, read_json(path))


def start(state, args, limit, options):
    if limit <= 0:
        return {'error': 'Subagents are disabled by the operator (limit 0).'}
    for field in ('task', 'completion_criteria', 'report_back'):
        if not isinstance(args.get(field), str) or not args[field].strip():
            raise ValueError(f'Subagent requires a nonempty {field}.')
    with locked(state):
        busy = sum(job.get('state') not in TERMINAL for job in poll_jobs(state))
        if busy >= limit:
            return {'error': f'{busy} subagents are running and the limit is {limit}. Wait for a report or stop '
                             'one before spawning another.'}
        job_id = time.strftime('%Y%m%dT%H%M%S', time.gmtime()) + '_' + os.urandom(3).hex()
        job_dir = root(state) / job_id
        job_dir.mkdir()
        write_json(job_dir / 'spec.json', {'id': job_id, 'options': options,
                                          **{field: args[field] for field in ('task', 'completion_criteria', 'report_back')}})
        with open(job_dir / 'worker.log', 'ab') as log:
            process = subprocess.Popen([sys.executable, '-u', str(WORKER), str(job_dir)], cwd=backend.workdir(),
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        write_json(root(state) / f'{job_id}.json', {
            'id': job_id, 'state': 'starting', 'accepted': False, 'job_dir': str(job_dir), 'pid': process.pid,
            'log': str(job_dir / 'worker.log'), 'started_at': time.time()})
    return {'id': job_id, 'state': 'starting'}


def request_checkin(state, job_id, message):
    with locked(state):
        path, item = load(state, job_id)
        if not item:
            return {'error': 'No such subagent.'}
        if item.get('state') in TERMINAL:
            return {'error': 'Subagent already finished.', 'report': item.get('report')}
        if not message.strip():
            return {'error': 'Check-in message must be nonempty.'}
        answered = (item.get('checkin_response') or {}).get('id')
        if item.get('checkin_pending') or (answered and item.get('delivered_checkin_id') != answered):
            return {'error': 'The previous check-in is still pending or its response has not reached you yet.'}
        item['checkin_pending'] = os.urandom(6).hex()
        write_json(Path(item['job_dir']) / 'checkin.json', {'id': item['checkin_pending'], 'message': message})
        write_json(path, item)
        return {'id': job_id, 'status': 'sent; shell calls blocked until submit_report',
                'report_delivery': 'automatically at the next safe boundary'}


def request_kill(state, node_id, reason, requested_by, direct=False):
    """Tell a worker to stop: its subagents first, then thinking tokens and a forced report. An agent may only
    stop its direct subagents; the operator may name any worker in the tree."""
    path, item = load(state, node_id)
    directory = Path(item['job_dir']) if item else None if direct or not re.fullmatch(ID, str(node_id)) else next(
        (spec.parent for spec in root(state).rglob('spec.json') if spec.parent.name == node_id), None)
    if not directory:
        return {'error': 'No such subagent' + (' of yours. You can only stop your own subagents; stopping is '
                                               'recursive, so stop its parent instead.' if direct else '.')}
    current = item or read_json(directory / 'status.json', {})
    if current.get('state') in TERMINAL:
        return {'error': 'Subagent already finished.', 'state': current.get('state')}
    if (directory / 'kill.json').exists():
        return {'id': node_id, 'status': 'kill already requested; report pending'}
    write_json(directory / 'kill.json', {'reason': str(reason or '').strip()[:2000], 'requested_by': requested_by,
                                        'time': time.time()})
    if item:
        item['kill_requested_at'] = time.time()
        write_json(path, item)
    return {'id': node_id, 'status': 'kill sent',
            'detail': f'Its subagents (if any) are stopped first; then it gets {KILL_THINKING_TOKENS:,} thinking '
                      'tokens and must write its report, which arrives automatically.'}


def nodes(item):
    """The job directory of a top-level worker and of every descendant, parents first."""
    top = Path(item['job_dir'])
    return [top] + sorted(spec.parent for spec in top.rglob('spec.json') if spec.parent != top)


def tree(item):
    """Every node under a top-level worker as dicts (depth 0 = the worker itself)."""
    top = Path(item['job_dir'])
    return [{'id': node.name, 'depth': len(node.relative_to(top).parts) // 2, 'kill': (node / 'kill.json').exists(),
             **{'state': 'starting', 'tokens_used': 0, **read_json(node / 'status.json', {})}} for node in nodes(item)]


def signal_tree(item, *signums):
    """Signal every worker under a top-level worker (deepest first) and the shell command each is running."""
    for node in reversed(nodes(item)):
        current = read_json(node / 'status.json', {})
        worker = current.get('pid') or (item.get('pid') if node == Path(item['job_dir']) else None)
        for signum in signums:
            for pid, send in ((current.get('shell_pid'), os.killpg), (worker, os.kill)):
                try:
                    if isinstance(pid, int) and pid > 1:
                        send(pid, signum)
                except (ProcessLookupError, PermissionError):
                    pass


def set_paused(state, paused):
    """Freeze or thaw every running worker and its descendants, and in Docker mode the container itself."""
    for _, item in manifests(state):
        if item.get('state') not in TERMINAL:
            for node in nodes(item):      # the flag covers workers that are between signals
                (node / 'pause.flag').touch() if paused else (node / 'pause.flag').unlink(missing_ok=True)
            signal_tree(item, signal.SIGSTOP if paused else signal.SIGCONT)
    if backend.sandbox() == 'docker':
        result = backend.docker('pause' if paused else 'unpause', os.environ['DOGMA_CONTAINER'], timeout=15)
        if result.returncode and 'paused' not in result.stderr:    # "already paused" / "not paused" are fine
            raise OSError('Container pause failed: ' + result.stderr.strip()[:300])


def stop(state, job_id, reason):
    """Hard-stop one of this parent's workers and all its descendants now (no report)."""
    path, item = load(state, job_id)
    if item and item.get('state') not in TERMINAL:
        signal_tree(item, signal.SIGTERM, signal.SIGCONT)
        item.update(state='failed', report=reason, finished_at=time.time())
        write_json(path, item)
