"""Expose an active Agent sensor recording to its local RViz session, read only."""
import fcntl
import json
from pathlib import Path


def publish_task_bag(command_socket, master, status_file, revision):
    """The Agent holds this lock only while its recorder is writing."""
    path = Path(command_socket).resolve()
    if path.name not in ('commands.sock','command.sock') or not path.is_socket():
        raise ValueError('Agent recording is not associated with a live command socket')
    link = (path.parent / 'agent_bag_link.json').open('a+', encoding='utf-8')
    try:
        fcntl.flock(link, fcntl.LOCK_EX | fcntl.LOCK_NB)
        link.seek(0)
        link.truncate()
        json.dump(dict(ros_master_uri=master, status_file=str(status_file), revision=revision), link)
        link.flush()
        return link
    except BaseException:
        link.close()
        raise


def current_task_bag(session_output, ros_master_uri):
    """A stale link, a different session/master or an already closing bag is ineligible."""
    endpoint = (Path(session_output) / 'run' / 'commands.sock').resolve()
    if not endpoint.is_socket():
        return None
    path = endpoint.parent / 'agent_bag_link.json'
    try:
        with path.open(encoding='utf-8') as link:
            try:
                fcntl.flock(link, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                info = json.load(link)
            else:
                return None
            if info['ros_master_uri'] != ros_master_uri:
                return None
            status = Path(info['status_file'])
            record = json.loads(status.read_text(encoding='utf-8'))
            if (record.get('status') != 'recording' or not Path(record['bag'] + '.active').is_file()
                    or not Path(record['capture_report']).is_file()):
                return None
            return dict(status='recording', bag=record['bag'], capture_report=record['capture_report'],
                        status_file=str(status), agent_output=str(status.parent), revision=info['revision'])
    except (OSError, ValueError, TypeError, KeyError):
        return None
