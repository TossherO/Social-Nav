"""Local sensor bringup and raw bag recording; no navigation or chassis output."""
import argparse
from collections import deque
from contextlib import contextmanager
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
from uuid import uuid4

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
RECORDER = '/opt/ros/noetic/lib/rosbag/record'
MIN_FREE = 5*1024**3
RGB_TOPIC = '/camera/color/image_raw'
TOPICS = {
    '/rslidar_points': 'sensor_msgs/PointCloud2',
    '/camera/imu': 'sensor_msgs/Imu',
    RGB_TOPIC: 'sensor_msgs/Image',
    '/camera/color/camera_info': 'sensor_msgs/CameraInfo',
    '/tf_static': 'tf2_msgs/TFMessage',
}
TOPICS_WITHOUT_IMAGES = {topic: kind for topic, kind in TOPICS.items()
                         if kind not in ('sensor_msgs/Image', 'sensor_msgs/CompressedImage')}
STOP = threading.Event()


def now():
    return datetime.datetime.now().astimezone().isoformat()


def save(path, value):
    temporary = path.with_name('.'+path.name+'-'+uuid4().hex)
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def recording_status(args, status, **fields):
    if getattr(args,'status_file',None):
        save(Path(args.status_file),dict(status=status,updated_at=now(),**fields))


def stop_when_parent_exits(parent_pid):
    """An orphaned recorder finishes normally instead of recording indefinitely."""
    while not STOP.wait(.25):
        if os.getppid()!=parent_pid:
            STOP.set()
            return


@contextmanager
def exclusive(name):
    lock_dir = ROOT/'outputs/local_capture'
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir/('.'+name+'.lock')).open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('已有同类采集脚本运行，请复用原终端或先正常停止它。')
        yield lambda: fcntl.flock(stream, fcntl.LOCK_UN)


def master():
    import rosgraph
    previous = socket.getdefaulttimeout()
    socket.setdefaulttimeout(2.)
    try:
        value = rosgraph.Master('/social_nav_local_capture')
        value.getPid()
        return value
    finally:
        socket.setdefaulttimeout(previous)


def wall_clock(value):
    if value.hasParam('/use_sim_time') and value.getParam('/use_sim_time'):
        raise RuntimeError('当前 ROS master 启用了 /use_sim_time。请先停止 bag 回放，再切换到真实采集时钟。')


def stop_process(process, *, grace=30.):
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=grace)
        return
    except subprocess.TimeoutExpired:
        print('进程未在期限内正常关闭，尝试终止；请检查是否留下 .bag.active。', flush=True)
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=5.)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def sensors(args):
    command = [sys.executable, '-B', '-m', 'perception.sensors',
               '--serial-front', args.serial_front, '--fps', str(args.fps)]
    if args.dry_run:
        print(json.dumps(dict(command=command, auto_start_master_if_absent=True,
                              default_front_camera=args.serial_front, opens_chassis=False), ensure_ascii=False, indent=2))
        return 0
    with exclusive('sensors'):
        owned_master = driver = None
        try:
            try:
                value = master()
            except (OSError, RuntimeError):
                from urllib.parse import urlparse
                host = urlparse(os.environ.get('ROS_MASTER_URI', 'http://localhost:11311')).hostname
                if host not in ('localhost', '127.0.0.1', '::1'):
                    raise RuntimeError('远程 ROS master 不可达，不会替你启动或替换远程 master。')
                owned_master = subprocess.Popen(['roscore'], start_new_session=True)
                deadline = time.monotonic()+15.
                while not STOP.is_set():
                    try:
                        value = master()
                        break
                    except (OSError, RuntimeError):
                        if owned_master.poll() is not None or time.monotonic() > deadline:
                            raise RuntimeError('ROS master 启动失败。')
                        STOP.wait(.2)
                else:
                    return 130
            wall_clock(value)
            publishers = value.getSystemState()[0]
            active = [topic for topic, nodes in publishers if topic in TOPICS and nodes]
            if active:
                raise RuntimeError('已有传感器话题发布者，避免重复启动：'+', '.join(active))
            import rospkg
            packages = rospkg.RosPack()
            selected = Path(packages.get_path('wheelchair_sensors')).resolve()
            if selected != ROOT/'perception/sensors/ros/wheelchair_sensors':
                raise RuntimeError('未选中当前项目的 wheelchair_sensors 配置。')
            packages.get_path('realsense2_camera')
            packages.get_path('rslidar_sdk')
            print('启动雷达和前视相机，图像 {} FPS；Ctrl+C 停止。请先在录包终端结束录制。'.format(args.fps), flush=True)
            driver = subprocess.Popen(command, start_new_session=True)
            while driver.poll() is None and not STOP.wait(.2):
                pass
            return 0 if STOP.is_set() else driver.returncode
        finally:
            stop_process(driver)
            stop_process(owned_master, grace=10.)


class RgbSampler:
    """Sample on the camera clock without accumulating frame jitter."""
    def __init__(self, hz):
        self.period = round(1e9 / hz)
        self.last = self.due = None

    def accept(self, stamp):
        if self.last is None or stamp < self.last:
            self.due = stamp
        self.last = stamp
        if stamp < self.due:
            return False
        self.due += (1 + (stamp - self.due) // self.period) * self.period
        return True


def topic_preflight(timeout, topics, rgb_relay=None, rgb_hz=None):
    import rospy
    rospy.init_node('social_nav_capture_check', anonymous=True, disable_signals=True)
    received = {}
    lock = threading.Lock()
    if rgb_relay:
        from sensor_msgs.msg import Image
        sampler = RgbSampler(rgb_hz)
        publisher = rospy.Publisher(rgb_relay, Image, queue_size=2)

    def callback(message, topic):
        if rgb_relay and topic == RGB_TOPIC:
            if not sampler.accept(message.header.stamp.to_nsec()):
                return
            publisher.publish(message)
        # Host receipt freshness only, never a sensor measurement timestamp.
        with lock:
            received[topic] = time.monotonic()
    listeners = [rospy.Subscriber(topic, Image if rgb_relay and topic == RGB_TOPIC else rospy.AnyMsg,
                                 callback, callback_args=topic, queue_size=1, buff_size=2**22)
                 for topic in topics]
    if rgb_relay:
        listeners.append(publisher)
    deadline = time.monotonic()+timeout
    try:
        while not STOP.is_set():
            with lock:
                missing = [topic for topic in topics if topic not in received or
                           topic != '/tf_static' and time.monotonic()-received[topic] > 2.]
            if not missing:
                return listeners
            if time.monotonic() >= deadline:
                raise RuntimeError('以下话题没有收到数据，请先启动传感器：'+', '.join(missing))
            STOP.wait(.1)
        raise RuntimeError('已取消录制，尚未创建 bag。')
    except BaseException:
        for listener in listeners:
            listener.unregister()
        raise


def available(path):
    values = os.statvfs(path)
    return values.f_bavail*values.f_frsize


def finish_bag(bag, output, report, clock_group, *, managed=False):
    import rosbag
    active = Path(str(bag)+'.active')
    if not bag.is_file() or bag.is_symlink() or active.exists() or active.is_symlink():
        raise RuntimeError('未得到正常关闭的 bag。保留现场文件，不自动 reindex 或截断。')
    with bag.open('rb') as stream:
        os.fsync(stream.fileno())
    with rosbag.Bag(str(bag), 'r') as data:
        types = data.get_type_and_topic_info().topics
        counts = {key: value.message_count for key, value in types.items()}
        first, last = data.get_start_time(), data.get_end_time()
        report['bag_info'] = dict(first_record_stamp_s=first, last_record_stamp_s=last, duration_s=last-first,
                                  messages=data.get_message_count(), topic_counts=counts)
        missing = [key for key in report['topics'] if counts.get(key, 0) == 0]
        if missing:
            raise RuntimeError('已保存 bag，但缺少必要话题：'+', '.join(missing))
    print('文件已关闭，正在计算完整 SHA256 并刷盘，请等待完成。', flush=True)
    digest = hashlib.sha256()
    size = 0
    with bag.open('rb') as stream:
        while True:
            block = stream.read(8*1024*1024)
            if not block:
                break
            digest.update(block)
            size += len(block)
    report.update(size_bytes=size, sha256=digest.hexdigest(), bag_closed_and_index_readable=True,
                  validation_scope='indexed_open_required_topic_counts_full_file_sha256_not_full_payload_or_sensor_accuracy')
    with (output/'SHA256SUMS').open('x') as stream:
        stream.write('{}  {}\n'.format(digest.hexdigest(), bag.name))
        stream.flush()
        os.fsync(stream.fileno())
    if clock_group:
        from perception.sensors.clock_session import record_bag_session
        record_bag_session(bag, clock_group)
    report['finished_at'] = now()
    save(output/'capture.json', report)
    files = (output/'capture.json', output/'record.log') if managed else output.iterdir()
    for path in files:
        if path.is_file():
            with path.open('rb') as stream:
                os.fsync(stream.fileno())
    descriptor = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def record(args):
    # Resolve and announce local output before any writes; never replace a bag.
    segment_directory = getattr(args, 'segment_directory', None)
    if segment_directory is not None:
        output = Path(segment_directory).absolute()
        requested = output.parent
        bag = output/'navigation.bag'
        if args.kind != 'navigation' or output.resolve() != output or not output.is_dir():
            raise ValueError('分段录制需要导航类型及已存在的专用目录')
        if Path(args.status_file or '') != output/'capture_status.json' or args.clock_group is not None:
            raise ValueError('分段录制需要在专用目录内保存状态')
    elif args.output_bag is None:
        requested = Path(args.output_root).expanduser().absolute()
        output = requested/(args.kind+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        bag = output/(args.kind+'.bag')
    else:
        bag = Path(args.output_bag).expanduser().absolute()
        output = bag.parent
        requested = output.parent
        if bag.suffix != '.bag' or bag.resolve() != bag:
            raise ValueError('--output-bag 需要以 .bag 结尾的真实文件路径')
        if output.exists():
            raise FileExistsError('录包需要一个新的专用子目录，目录已存在：'+str(output))
    if requested.resolve() != requested:
        raise ValueError('输出根目录含软链接，请显式传入其真实路径：'+str(requested.resolve()))
    include_rgb = args.with_rgb
    if include_rgb is None:
        include_rgb = args.kind == 'navigation' and segment_directory is None
    topics = TOPICS if include_rgb else TOPICS_WITHOUT_IMAGES
    if args.rgb_hz and not include_rgb:
        raise ValueError('--rgb-hz 仅适用于包含 RGB 的录制')
    rgb_relay = '/social_nav_capture/rgb_'+uuid4().hex if args.rgb_hz else None
    command = [RECORDER, '--lz4', '--buffsize', '512', '--min-space', '1G', '-O', str(bag)]
    if args.duration is not None:
        command += ['--duration', str(args.duration)]
    command += list(topics)
    if rgb_relay:
        # ROS remaps only this recorder's subscription. The bag keeps the original name.
        command.append(RGB_TOPIC+':='+rgb_relay)
    if args.dry_run:
        print(json.dumps(dict(command=command, output=str(output), topics=topics, rgb_hz=args.rgb_hz,
                              free_space_reserve_bytes=MIN_FREE, opens_chassis=False), ensure_ascii=False, indent=2))
        return 0
    if not Path(RECORDER).is_file():
        raise RuntimeError('找不到 ROS bag 录制程序：'+RECORDER)
    recording_status(args,'preparing')
    with exclusive('recorder') as release_recorder:
        value = master()
        wall_clock(value)
        published = dict(value.getPublishedTopics('/'))
        wrong = [topic for topic, kind in topics.items() if topic in published and published[topic] != kind]
        if wrong:
            raise RuntimeError('话题类型与采集要求不符：'+', '.join(wrong))
        print('检查录制话题是否有数据：'+', '.join(topics), flush=True)
        listeners = topic_preflight(args.topic_timeout, topics, rgb_relay, args.rgb_hz)
        try:
            if STOP.is_set():
                raise RuntimeError('已取消录制，尚未创建 bag。')
            requested.mkdir(parents=True, exist_ok=True)
            if available(requested) < MIN_FREE:
                raise RuntimeError('可用空间不足 5 GiB，未开始录制。')
            if segment_directory is None:
                output.mkdir(exist_ok=False)
            else:
                for filename in ('navigation.bag', 'navigation.bag.active', 'capture.json',
                                 'record.log', 'SHA256SUMS'):
                    candidate = output/filename
                    if candidate.exists() or candidate.is_symlink():
                        raise FileExistsError('分段录制文件已存在：'+str(candidate))
            report = dict(kind=args.kind, bag=str(bag), started_at=now(), note=args.note,
                          topics=topics, clock_group=args.clock_group, command=command, rgb_hz=args.rgb_hz,
                          complete=False, status='recording', autonomous_navigation=False)
            if segment_directory is not None:
                del report['autonomous_navigation']
                report['navigation_index'] = str(output/'index.json')
            save(output/'capture.json', report)
            recording_status(args,'starting',bag=str(bag),capture_report=str(output/'capture.json'))
            process = None
            reason = 'recorder_finished'
            try:
                with (output/'record.log').open('x') as log:
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                               start_new_session=True)
                    print('正在录制：{}\n按 Ctrl+C 正常结束，随后会自动检查和刷盘。'.format(bag), flush=True)
                    next_status = time.monotonic()+10.
                    ready=False
                    while process.poll() is None:
                        if STOP.wait(.25):
                            reason = 'operator_stop'
                            break
                        if available(output) < MIN_FREE:
                            reason = 'low_disk_space'
                            print('剩余空间低于 5 GiB，正在正常停止录制。', flush=True)
                            break
                        active=Path(str(bag)+'.active')
                        # The file header alone does not prove that any message
                        # reached the recorder. Wait until recorded data exists.
                        try:active_size=active.stat().st_size
                        except FileNotFoundError:active_size=0
                        if not ready and active_size>8192:
                            ready=True
                            recording_status(args,'recording',bag=str(bag),capture_report=str(output/'capture.json'))
                        if time.monotonic() >= next_status:
                            active = Path(str(bag)+'.active')
                            size = active.stat().st_size if active.exists() else 0
                            print('录制中：{:.2f} GiB；剩余 {:.1f} GiB'.format(size/1024**3, available(output)/1024**3), flush=True)
                            next_status = time.monotonic()+10.
                    recording_status(args,'finalizing',bag=str(bag),capture_report=str(output/'capture.json'))
                    stop_process(process)
                if segment_directory is not None:
                    # Hashing and validating the closed file no longer use the recorder.
                    release_recorder()
                    recording_status(args,'validating',bag=str(bag),capture_report=str(output/'capture.json'))
                report.update(recorder_exit_code=process.returncode, stop_reason=reason)
                warnings = []
                tail = deque(maxlen=12)
                with (output/'record.log').open() as log:
                    for line in log:
                        tail.append(line.rstrip())
                        lower = line.lower()
                        if any(token in lower for token in ('buffer exceeded', 'dropping oldest', 'not enough space')):
                            if len(warnings) < 20:
                                warnings.append(line.rstrip())
                report['recording_warnings'] = warnings
                report['complete'] = process.returncode == 0 and reason != 'low_disk_space' and not warnings
                report['status'] = 'saved' if report['complete'] else 'needs_review'
                finish_bag(bag, output, report, args.clock_group, managed=segment_directory is not None)
                recording_status(args,report['status'],bag=str(bag),capture_report=str(output/'capture.json'))
                if not report['complete']:
                    print('文件已保留，但录制存在异常或丢帧警告，请检查 record.log。\n'+ '\n'.join(tail), flush=True)
                    return 1
                print('采集完成：{}\nSHA256：{}\n记录：{}'.format(bag, report['sha256'], output/'capture.json'), flush=True)
                return 0
            except BaseException as error:
                report.update(complete=False, status='failed', error=type(error).__name__+': '+str(error))
                save(output/'capture.json', report)
                recording_status(args,'failed',bag=str(bag),capture_report=str(output/'capture.json'),error=str(error)[:300])
                raise
            finally:
                stop_process(process)
        finally:
            for listener in listeners:
                listener.unregister()
            import rospy
            rospy.signal_shutdown('recording finished')


def positive(value):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError('必须为有限正数')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    sensor = commands.add_parser('sensors', help='启动本机雷达和前视相机，缺少本机 master 时自动启动')
    sensor.add_argument('--serial-front', default='112322077158')
    sensor.add_argument('--fps', type=int, choices=(15, 30), default=30)
    sensor.add_argument('--dry-run', action='store_true', help='只打印计划，不启动 master 或设备')
    capture = commands.add_parser('record', help='录制原始传感器话题，Ctrl+C 后自动检查和生成摘要')
    capture.add_argument('kind', choices=('mapping', 'navigation'))
    rgb = capture.add_mutually_exclusive_group()
    rgb.add_argument('--with-rgb', action='store_true', help='录制前视 RGB 图像')
    rgb.add_argument('--without-rgb', dest='with_rgb', action='store_false', help='不录制前视 RGB 图像，保留相机内参')
    capture.set_defaults(with_rgb=None)
    capture.add_argument('--rgb-hz', type=int, choices=(10,), help='仅对录包的前视图像按采集时间降采样至 10 Hz')
    destination = capture.add_mutually_exclusive_group()
    destination.add_argument('--output-root', default='/home/tl/rosbag', help='新采集目录的父目录')
    destination.add_argument('--output-bag', help='指定 bag 文件路径，其直接父目录由录制程序新建')
    destination.add_argument('--segment-directory', help=argparse.SUPPRESS)
    capture.add_argument('--duration', type=positive, help='可选自动停止秒数；默认由 Ctrl+C 停止')
    capture.add_argument('--topic-timeout', type=positive, default=10., help='等待录制话题数据的秒数')
    capture.add_argument('--clock-group', help='可选：由操作者明确声明的连续驱动会话标识')
    capture.add_argument('--note', default='', help='地点、雷达起点位置与朝向等人工记录')
    capture.add_argument('--dry-run', action='store_true', help='只打印计划，不连接 ROS 或创建 bag')
    capture.add_argument('--status-file', help=argparse.SUPPRESS)
    capture.add_argument('--parent-pid', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.command == 'record' and args.clock_group is not None:
        from perception.sensors.clock_session import clock_group
        clock_group(args.clock_group)
    STOP.clear()
    if args.command=='record' and args.status_file:
        status=Path(args.status_file)
        if status.exists() or status.is_symlink() or not status.parent.is_dir():
            raise ValueError('录制状态文件必须是已有目录下的新文件')
    if args.command=='record' and args.parent_pid is not None:
        if args.parent_pid!=os.getppid():raise ValueError('录制父进程身份不匹配')
        threading.Thread(target=stop_when_parent_exits,args=(args.parent_pid,),daemon=True).start()
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, lambda *_: STOP.set())
    try:
        return sensors(args) if args.command == 'sensors' else record(args)
    except Exception as error:
        if args.command=='record':
            try:
                path=Path(args.status_file) if args.status_file else None
                previous=json.loads(path.read_text()) if path and path.is_file() else {}
                recording_status(args,'failed',error=str(error)[:300],
                                 **{k:previous[k] for k in ('bag','capture_report') if k in previous})
            except OSError:pass
        print('采集失败：'+str(error), file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
