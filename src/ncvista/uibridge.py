"""The page and a client as one session.

The browser page keeps what the user sees -- layers, colours, projection, the
error on screen -- in the browser. A client that drives ncvista over HTTP could
neither read that nor change it. The bridge joins them:

- the page `report`s its state, and long-polls `next` for commands;
- a client reads `snapshot` and `submit`s a command, which waits until the page
  has applied it and answers with the page's own result (its new state, or the
  error text the page showed).

One page answers at a time (the last to poll). With no page polling, `submit`
says so and points at `/api/view`, which holds a headless view.
"""

from __future__ import annotations

import threading
import time

#: how many past states a client may ask the changes since (`/api/ui/snapshot?since=`)
HISTORY = 16
NO_PAGE = ("no ncvista page is open on this server to drive: open the address "
           "the server printed in a browser, or use /api/view for a view "
           "that needs no page")

#: a page that has not polled for this long is gone (its long-poll lasts <= 25 s)
CONNECTED_FOR = 40.0
MAX_WAIT = 25.0


class Bridge:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._state: dict | None = None
        self._reported = 0.0
        self._polled = 0.0
        self._queue: list[dict] = []
        self._results: dict[int, dict] = {}
        self._count = 0
        self._seq = 0
        self._history: dict[int, dict] = {}

    # -- the page ----------------------------------------------------------------

    def _note(self, state: dict) -> None:
        """Keep `state` as the page's latest; a state that differs is a new `seq`."""
        self._reported = time.time()
        if state != self._state:
            self._seq += 1
            self._history[self._seq] = state
            for old in sorted(self._history)[:-HISTORY]:
                del self._history[old]
        self._state = state

    def report(self, state: dict) -> None:
        with self._cond:
            self._note(state)

    def next(self, wait: float = MAX_WAIT) -> dict | None:
        """The next command for the page, waiting up to `wait` seconds for one."""
        end = time.time() + min(max(wait, 0.0), MAX_WAIT)
        with self._cond:
            while True:
                self._polled = time.time()
                if self._queue:
                    return self._queue.pop(0)
                left = end - time.time()
                if left <= 0:
                    return None
                self._cond.wait(left)

    def done(self, ident: int, result: dict) -> None:
        with self._cond:
            if ident in self._results:        # a result a client is waiting for
                if isinstance(result.get("state"), dict):
                    self._note(result["state"])      # the next read starts from it
                self._results[ident] = result
                self._cond.notify_all()

    # -- a client ----------------------------------------------------------------

    def connected(self) -> bool:
        return time.time() - self._polled < CONNECTED_FOR

    def snapshot(self) -> dict:
        with self._cond:
            connected = self.connected()
            return {"connected": connected, "state": self._state, "seq": self._seq,
                    "reported": round(time.time() - self._reported, 1)
                    if self._reported else None}

    def past(self, seq: int) -> dict | None:
        """The state as it was at `seq`, while it is still remembered."""
        with self._cond:
            return self._history.get(seq)

    def require(self) -> None:
        """Raises the 400 a command gets when no page is polling."""
        if not self.connected():
            raise ValueError(NO_PAGE)

    def submit(self, command: dict, timeout: float = 45.0) -> dict:
        """Hand `command` to the page and wait for its result: `{ok, error?, state}`.
        Raises ValueError (a 400) saying what to do when no page can take it."""
        with self._cond:
            self.require()
            self._count += 1
            ident = self._count
            self._results[ident] = {}
            self._queue.append({**command, "id": ident})
            self._cond.notify_all()
            end = time.time() + timeout
            try:
                while not self._results[ident]:
                    left = end - time.time()
                    if left <= 0:
                        raise ValueError(
                            "the page did not answer in time: it may be drawing a "
                            "large view, or its tab is hidden; read /api/ui and retry")
                    self._cond.wait(left)
                return self._results[ident]
            finally:
                self._results.pop(ident, None)
                self._queue[:] = [c for c in self._queue if c["id"] != ident]
