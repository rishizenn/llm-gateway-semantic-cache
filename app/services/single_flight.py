"""Single-flight: when identical requests arrive together, one does the work and the rest share it."""
import asyncio
from collections.abc import Awaitable, Callable, Hashable


class SingleFlight:
    """Works inside one gateway process. Finished work is forgotten: the cache takes over from there."""

    def __init__(self):
        self.running: dict[Hashable, asyncio.Task] = {}

    async def run(self, key: Hashable, work: Callable[[], Awaitable]):
        """Returns (result, shared). shared=True means another request did the work."""
        task = self.running.get(key)
        shared = task is not None
        if not shared:
            task = self.running[key] = asyncio.create_task(work())
            task.add_done_callback(lambda done: self.forget(key, done))
        # shield: if one waiting client is cancelled, the work goes on for the others.
        return await asyncio.shield(task), shared

    def forget(self, key: Hashable, task: asyncio.Task):
        del self.running[key]
        if not task.cancelled():
            task.exception()  # Marks the error as seen, in case nobody is waiting any more.
