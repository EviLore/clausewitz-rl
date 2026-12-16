"""Python access to the same campaign engine used by the browser.

Run from a source checkout with Node 22+ on PATH. Treat save files as privileged
simulator state. Pass only observations and the public terrain to a policy.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Literal, Self

_WORKER = Path(__file__).resolve().parents[1] / "docs" / "grand" / "worker.cjs"
Orders = list[dict[str, int | str | None]] | Literal["staff", "historical"] | dict[str, int]


class GrandEnv:
    """One persistent Node worker per environment. Use as a context manager."""

    def __init__(self) -> None:
        if not _WORKER.is_file():
            raise FileNotFoundError("GrandEnv requires the source checkout with docs/grand")
        self._proc = subprocess.Popen(
            ["node", str(_WORKER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        self.terrain: dict[str, Any] = {}
        self.last_issued: list[list[dict[str, Any]]] = [[], []]

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        self._proc.communicate()

    def _request(self, op: str, **payload: Any) -> dict[str, Any]:
        proc = self._proc
        assert proc.stdin and proc.stdout
        proc.stdin.write(json.dumps(dict(op=op, **payload), allow_nan=False) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Campaign worker terminated with status {proc.wait()}")
        reply = json.loads(line)
        if "error" in reply:
            raise ValueError(reply["error"])
        return reply["result"]

    def reset(
        self,
        *,
        site: str = "waterloo",
        size: int = 64,
        seed: int = 1815,
        side: int = 0,
        edition: Literal["campaign", "sustained", "logistics", "strategic", "control", "pilot"] = "campaign",
    ) -> dict[str, Any]:
        config = dict(site=site, width=size, seed=seed, edition=edition)
        result = self._request("reset", config=config, side=side)
        self.terrain = result["terrain"]
        return result["observation"]

    def step(
        self, orders: Orders, *, opponent: Orders = "staff"
    ) -> tuple[dict[str, Any], int, bool]:
        """Resolve simultaneous plans. Empty lists keep existing standing orders."""
        result = self._request("step", orders=orders, opponent=opponent)
        self.last_issued = result.get("issued", [[], []])
        return result["observation"], result["reward"], result["done"]

    def view(self, side: int) -> dict[str, Any]:
        return self._request("view", side=side)

    def save(self) -> dict[str, Any]:
        return self._request("save")

    def restore(self, state: dict[str, Any], *, side: int = 0) -> dict[str, Any]:
        result = self._request("restore", state=state, side=side)
        self.terrain = result["terrain"]
        return result["observation"]
