import asyncio
import time

from voice_agent.core.loopwatch import LoopWatch


def _hog() -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.15:  # busy Python code on the loop thread
        pass


def test_stall_is_reported_and_dumped(tmp_path):
    dump = tmp_path / "stall_dumps.txt"
    watch = LoopWatch(threshold_ms=50, dump_path=dump)

    async def main() -> None:
        task = asyncio.create_task(watch.heartbeat())
        await asyncio.sleep(0.05)
        _hog()  # the loop cannot tick for 150 ms
        await asyncio.sleep(0.1)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(main())
    assert watch.stalls >= 1
    text = dump.read_text()
    assert "_hog" in text  # faulthandler caught the loop thread inside the hog
    assert "=LOOP" in text  # and the thread-name line follows
