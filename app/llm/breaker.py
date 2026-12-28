"""Circuit breaker: stop calling a provider that is clearly down, then check if it is back.

closed  --(too many failed tries in a row)--> open  --(skip time passes)--> testing
testing --(the one test request works)--> closed, or --(it fails)--> open again
"""
import time


class CircuitBreaker:
    """One per provider. Runs only on the event loop, so it needs no lock."""

    def __init__(self, max_failures: int, skip_seconds: float, clock=time.monotonic):
        self.max_failures = max_failures
        self.skip_seconds = skip_seconds
        self.clock = clock
        self.state = "closed"
        self.failures = 0
        self.opened_at = 0.0
        self.test_running = False
        self.round = 0  # Goes up on every state change, so late results can be recognised.

    @property
    def seconds_left(self) -> float:
        """How long the provider will still be skipped."""
        if self.state != "open":
            return 0
        return max(0, self.opened_at + self.skip_seconds - self.clock())

    @property
    def status(self) -> str:
        if self.state == "closed":
            return "ok"
        return "skipped" if self.seconds_left else "testing"

    def start(self) -> int | None:
        """Ask to call the provider. None means skip it; otherwise pass the ticket to finish()."""
        if self.state == "open" and not self.seconds_left:
            self.change("testing")
        if self.state == "open" or self.test_running:
            return None
        self.test_running = self.state == "testing"
        return self.round

    def finish(self, ticket: int, worked: bool | None):
        """worked=None means the result says nothing about the provider's health."""
        if ticket != self.round:
            return  # This call began before the last state change, so its result is out of date.
        self.test_running = False
        if worked:
            self.failures = 0
            if self.state == "testing":
                self.change("closed")
        elif worked is False:
            self.failures += 1
            if self.state == "testing" or self.failures >= self.max_failures:
                self.opened_at = self.clock()
                self.change("open")

    def change(self, state: str):
        self.state = state
        self.failures = 0
        self.test_running = False
        self.round += 1
