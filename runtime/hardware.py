"""Best-effort host telemetry for the navigation timing trace."""

import ctypes as ct
from pathlib import Path
import time


def _read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ''


def _number(path, scale=1):
    value = _read(path)
    return int(value) * scale if value.lstrip('-').isdigit() else None


def _cpu_ticks():
    fields = _read(Path('/proc/stat')).splitlines()
    if not fields:
        return None
    # Exclude guest ticks, already included in user and nice.
    ticks = list(map(int, fields[0].split()[1:9]))
    return (sum(ticks), sum(ticks[3:5])) if len(ticks)==8 else None


def _gpu_reader(uuid):
    """Use the selected CUDA device UUID even when CUDA_VISIBLE_DEVICES remaps indices."""
    lib = ct.CDLL('libnvidia-ml.so.1')
    if lib.nvmlInit_v2() != 0:
        return
    try:
        handle = ct.c_void_p()
        if lib.nvmlDeviceGetHandleByUUID(uuid.encode('ascii'), ct.byref(handle)) != 0:
            return

        def query(fn, *args):
            # nvmlUtilization_t contains GPU and memory utilization, in that order.
            result = (ct.c_uint * 2)()
            if fn(handle, *args, result) == 0:
                return result[0]

        while True:
            yield dict(gpu_uuid=uuid, gpu_temperature_c=query(lib.nvmlDeviceGetTemperature, 0),
                       gpu_sm_mhz=query(lib.nvmlDeviceGetClockInfo, 1),
                       gpu_memory_mhz=query(lib.nvmlDeviceGetClockInfo, 2),
                       gpu_utilization_pct=query(lib.nvmlDeviceGetUtilizationRates))
    finally:
        lib.nvmlShutdown()


def sample_hardware(metrics, stop, uuid):
    cpu = Path('/sys/devices/system/cpu')
    paths = {p.parents[1].name[3:]: p for p in cpu.glob('cpu[0-9]*/cpufreq/scaling_cur_freq')}
    # The wheelchair PC has one CPU package. Its throttle counter is
    # mirrored on sibling CPUs, so never sum it across logical processors.
    throttle = cpu/'cpu0/thermal_throttle/package_throttle_count'
    sensor = next((p.with_name(p.name.replace('_label','_input'))
                   for p in Path('/sys/class/hwmon').glob('hwmon*/temp*_label')
                   if _read(p)=='Package id 0'), None)
    gpu = _gpu_reader(uuid) if uuid else iter(())
    previous = None
    try:
        while not stop.is_set():
            start = time.monotonic()
            wall = time.time()
            ticks = _cpu_ticks()
            usage = None
            if previous and ticks and ticks[0] > previous[0]:
                usage = 100 * (1 - (ticks[1]-previous[1]) / (ticks[0]-previous[0]))
            previous = ticks
            sample = dict(cpu_busy_pct=usage, cpu_package_c=_number(sensor,.001) if sensor else None,
                          package_throttle_count=_number(throttle),
                          cpu_mhz={key:_number(path,.001) for key,path in paths.items()})
            try:
                sample.update(next(gpu, {}))
            except (OSError, AttributeError):
                pass  # No NVML library or unsupported driver. Keep recording CPU data.
            if stop.is_set():
                break
            metrics.trace('hardware_sample', wall_s=wall, started_mono=start,
                          sample_ms=1000*(time.monotonic()-start), **sample)
            stop.wait(max(.1, 1.-(time.monotonic()-start)))
    finally:
        if uuid:
            gpu.close()
