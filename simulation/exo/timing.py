import time


def wait_until(t_start, t):
    """Wait until t seconds after t_start (a time.perf_counter() value): sleep most of it, spin the last ~2 ms."""
    dt = t - (time.perf_counter() - t_start)
    if dt > 0.003:
        time.sleep(dt - 0.002)
    while time.perf_counter() - t_start < t:
        pass
