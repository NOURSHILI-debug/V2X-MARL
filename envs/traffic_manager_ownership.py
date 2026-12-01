"""Fail-closed ownership lifecycle for an experiment-local CARLA Traffic Manager.

CARLA 0.9.16 has no public TM synchronous-mode getter and ``get_trafficmanager``
may return either a TM server or a client proxy. On Windows, verify that the
configured TCP RPC listener belongs to this process before issuing any setter
or shutdown command. Unsupported platforms fail closed.
"""

from __future__ import annotations

import ctypes
import os
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable


class TrafficManagerOwnershipError(RuntimeError):
    """Raised when exclusive local ownership cannot be established safely."""


@dataclass(frozen=True)
class EndpointSnapshot:
    listening_pids: frozenset[int]
    established_peers: tuple[str, ...]
    external_carla_clients: tuple[str, ...] = ()
    carla_rpc_listener_pids: frozenset[int] = frozenset()


def inspect_local_tcp_endpoint(port: int, rpc_port: int = 2000) -> EndpointSnapshot:
    """Inspect local TM ownership and CARLA RPC peers through the Windows TCP table."""
    if os.name != "nt":
        raise TrafficManagerOwnershipError(
            "TM process ownership verification is supported only on Windows"
        )

    class TcpRowOwnerPid(ctypes.Structure):
        _fields_ = [
            ("state", ctypes.c_uint32),
            ("local_addr", ctypes.c_uint32),
            ("local_port", ctypes.c_uint32),
            ("remote_addr", ctypes.c_uint32),
            ("remote_port", ctypes.c_uint32),
            ("owning_pid", ctypes.c_uint32),
        ]

    get_table = ctypes.windll.iphlpapi.GetExtendedTcpTable
    size = ctypes.c_ulong(0)
    # ERROR_INSUFFICIENT_BUFFER (122) is expected for the sizing call.
    result = get_table(None, ctypes.byref(size), False, 2, 5, 0)
    if result not in (0, 122):
        raise TrafficManagerOwnershipError(
            f"GetExtendedTcpTable sizing failed with Windows error {result}"
        )
    buffer = ctypes.create_string_buffer(size.value)
    result = get_table(buffer, ctypes.byref(size), False, 2, 5, 0)
    if result != 0:
        raise TrafficManagerOwnershipError(
            f"GetExtendedTcpTable failed with Windows error {result}"
        )

    row_count = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_uint32)).contents.value
    rows = ctypes.cast(
        ctypes.addressof(buffer) + ctypes.sizeof(ctypes.c_uint32),
        ctypes.POINTER(TcpRowOwnerPid),
    )
    listeners: set[int] = set()
    peers: set[str] = set()
    rpc_listener_pids: set[int] = set()
    rpc_server_peers: set[tuple[int, str]] = set()
    rpc_client_peers: set[tuple[int, str]] = set()
    requested_port = int(port)
    requested_rpc_port = int(rpc_port)
    for index in range(row_count):
        row = rows[index]
        local_port = socket.ntohs(int(row.local_port) & 0xFFFF)
        remote_port = socket.ntohs(int(row.remote_port) & 0xFFFF)
        remote_addr = socket.inet_ntoa(struct.pack("<I", int(row.remote_addr)))
        if local_port != requested_port:
            if local_port == requested_rpc_port and row.state == 2:
                rpc_listener_pids.add(int(row.owning_pid))
            if local_port == requested_rpc_port and row.state == 5:
                rpc_server_peers.add((remote_port, remote_addr))
            if remote_port == requested_rpc_port and row.state == 5 and row.owning_pid == os.getpid():
                rpc_client_peers.add((local_port, remote_addr))
            continue
        if row.state == 2:  # MIB_TCP_STATE_LISTEN
            listeners.add(int(row.owning_pid))
        elif row.state == 5:  # MIB_TCP_STATE_ESTABLISHED
            peers.add(remote_addr)

    external_rpc_peers = rpc_server_peers - rpc_client_peers
    return EndpointSnapshot(
        frozenset(listeners),
        tuple(sorted(peers)),
        tuple(sorted(f"{address}:{peer_port}" for peer_port, address in external_rpc_peers)),
        frozenset(rpc_listener_pids),
    )


class TrafficManagerLease:
    """Own, initialize, use, and dispose one verified local TM server.

    The port is an explicit dedicated port. It must be locally free before
    CARLA lookup, and the resulting TM must bind a listener owned by this
    process with no attached TCP peers. Only then may mode setters be called.
    """

    _ports_lock = threading.Lock()
    _reserved_ports: set[int] = set()

    def __init__(
        self,
        tm: Any,
        port: int,
        *,
        endpoint_inspector: Callable[[int], EndpointSnapshot],
        rpc_port: int = 2000,
    ) -> None:
        self.tm = tm
        self.port = int(port)
        self.owner_pid = os.getpid()
        self._inspect = endpoint_inspector
        self.rpc_port = int(rpc_port)
        self.initialization_mode_requested: bool | None = None
        self.episode_mode_requested: bool | None = None
        self.mode_calls: list[dict[str, Any]] = []
        self.exclusive_checks = 0
        self.ownership_failures: list[str] = []
        self._disposed = False
        self._dispose_report: dict[str, Any] | None = None
        self._released = False

    @classmethod
    def acquire(
        cls,
        client: Any,
        port: int,
        *,
        endpoint_inspector: Callable[[int], EndpointSnapshot] | None = None,
        rpc_port: int = 2000,
        wait_seconds: float = 2.0,
    ) -> "TrafficManagerLease":
        port = int(port)
        if not 1024 <= port <= 65535:
            raise TrafficManagerOwnershipError("dedicated TM port must be in [1024, 65535]")
        if endpoint_inspector is None:
            endpoint_inspector = lambda tm_port: inspect_local_tcp_endpoint(tm_port, rpc_port)

        with cls._ports_lock:
            if port in cls._reserved_ports:
                raise TrafficManagerOwnershipError(
                    f"TM port {port} is already leased in this process"
                )
            cls._reserved_ports.add(port)
        try:
            before = endpoint_inspector(port)
            if before.listening_pids or before.established_peers:
                raise TrafficManagerOwnershipError(
                    f"TM port {port} is already occupied; refusing to attach or alter it: "
                    f"listeners={sorted(before.listening_pids)}, peers={before.established_peers}"
                )
            if before.external_carla_clients:
                raise TrafficManagerOwnershipError(
                    "CARLA RPC is shared with unrelated clients; refusing to change "
                    f"world/TM state: {before.external_carla_clients}"
                )
            if not before.carla_rpc_listener_pids or os.getpid() in before.carla_rpc_listener_pids:
                raise TrafficManagerOwnershipError(
                    f"could not verify a separate local CARLA RPC server on port {rpc_port}"
                )

            tm = client.get_trafficmanager(port)
            get_port = getattr(tm, "get_port", None)
            if not callable(get_port) or int(get_port()) != port:
                raise TrafficManagerOwnershipError(
                    f"CARLA TM did not report the requested dedicated port {port}"
                )

            deadline = time.monotonic() + max(0.0, float(wait_seconds))
            while True:
                snapshot = endpoint_inspector(port)
                if snapshot.listening_pids:
                    break
                if time.monotonic() >= deadline:
                    raise TrafficManagerOwnershipError(
                        f"TM port {port} did not create a local listener; the API may have "
                        "returned a remote TM-client, so no settings were changed"
                    )
                time.sleep(0.05)

            if snapshot.listening_pids != frozenset({os.getpid()}):
                raise TrafficManagerOwnershipError(
                    f"TM port {port} listener is not exclusively owned by this process: "
                    f"{sorted(snapshot.listening_pids)}"
                )
            if snapshot.established_peers:
                raise TrafficManagerOwnershipError(
                    f"TM port {port} already has connected clients: {snapshot.established_peers}"
                )
            return cls(tm, port, endpoint_inspector=endpoint_inspector, rpc_port=rpc_port)
        except Exception:
            with cls._ports_lock:
                cls._reserved_ports.discard(port)
            raise

    def _require_exclusive_owner(self) -> EndpointSnapshot:
        snapshot = self._inspect(self.port)
        if snapshot.listening_pids != frozenset({self.owner_pid}):
            raise TrafficManagerOwnershipError(
                f"lost exclusive TM listener ownership on port {self.port}: "
                f"{sorted(snapshot.listening_pids)}"
            )
        if snapshot.established_peers:
            raise TrafficManagerOwnershipError(
                f"TM port {self.port} has external clients: {snapshot.established_peers}"
            )
        if snapshot.external_carla_clients:
            raise TrafficManagerOwnershipError(
                "CARLA RPC has unrelated connected clients: "
                f"{snapshot.external_carla_clients}"
            )
        if not snapshot.carla_rpc_listener_pids or self.owner_pid in snapshot.carla_rpc_listener_pids:
            raise TrafficManagerOwnershipError(
                f"could not verify a separate local CARLA RPC server on port {self.rpc_port}"
            )
        return snapshot

    def verify_exclusive(self) -> dict[str, Any]:
        """Recheck local ownership and peer absence at an episode boundary."""
        self.exclusive_checks += 1
        try:
            snapshot = self._require_exclusive_owner()
        except Exception as exc:
            self.ownership_failures.append(f"{type(exc).__name__}: {exc}")
            raise
        return {
            "listener_pids": sorted(snapshot.listening_pids),
            "external_peers": list(snapshot.established_peers),
            "verified": True,
        }

    def set_synchronous_mode(self, enabled: bool, *, purpose: str) -> dict[str, Any]:
        self._require_exclusive_owner()
        try:
            self.tm.set_synchronous_mode(bool(enabled))
        except Exception as exc:
            self.mode_calls.append({
                "enabled": bool(enabled), "purpose": purpose,
                "status": "rpc_failed", "error": f"{type(exc).__name__}: {exc}",
            })
            raise TrafficManagerOwnershipError(
                f"TM synchronous-mode request failed on port {self.port}: {exc}"
            ) from exc
        after = self._require_exclusive_owner()
        record = {
            "enabled": bool(enabled), "purpose": purpose,
            "status": "request_accepted_by_owned_local_server",
            "listener_pids_after": sorted(after.listening_pids),
            "external_peers_after": list(after.established_peers),
            "state_readback_available": False,
        }
        self.mode_calls.append(record)
        if purpose == "initialize":
            self.initialization_mode_requested = bool(enabled)
        elif purpose == "episode":
            self.episode_mode_requested = bool(enabled)
        return record

    def diagnostics(self) -> dict[str, Any]:
        """Return serializable acquisition and requested-mode provenance."""
        try:
            snapshot = self._require_exclusive_owner()
            ownership_status = "verified_local_listener_no_peers"
            listeners = sorted(snapshot.listening_pids)
            peers = list(snapshot.established_peers)
            carla_peers = list(snapshot.external_carla_clients)
            carla_listener_pids = sorted(snapshot.carla_rpc_listener_pids)
        except Exception as exc:
            ownership_status = "failed"
            listeners = []
            peers = []
            carla_peers = []
            carla_listener_pids = []
            ownership_error = f"{type(exc).__name__}: {exc}"
        result = {
            "port": self.port,
            "owner_pid": self.owner_pid,
            "ownership_status": ownership_status,
            "listener_pids": listeners,
            "external_peers": peers,
            "external_carla_clients": carla_peers,
            "carla_rpc_listener_pids": carla_listener_pids,
            "initialize_mode_requested": self.initialization_mode_requested,
            "episode_mode_requested": self.episode_mode_requested,
            "mode_calls": list(self.mode_calls),
            "episode_exclusive_checks": self.exclusive_checks,
            "ownership_failures": list(self.ownership_failures),
            "state_readback_available": False,
            "manager_disposed": self._disposed,
        }
        if ownership_status == "failed":
            result["ownership_error"] = ownership_error
        return result

    def dispose(self) -> dict[str, Any]:
        if self._dispose_report is not None:
            return dict(self._dispose_report)
        report: dict[str, Any] = {
            "port": self.port,
            "owner_pid": self.owner_pid,
            "mode_calls": list(self.mode_calls),
            "state_readback_available": False,
            "shutdown_attempted": False,
            "listener_absence_verified": False,
            "external_peers_at_disposal": None,
            "status": "failed",
            "error": None,
        }
        mode_sequence_valid = (
            self.initialization_mode_requested is False
            and self.episode_mode_requested is True
            and self.exclusive_checks > 0
            and not any(call.get("status") == "rpc_failed" for call in self.mode_calls)
        )
        report["required_mode_requests_accepted"] = bool(mode_sequence_valid)
        report["episode_exclusive_checks"] = self.exclusive_checks
        report["ownership_failures"] = list(self.ownership_failures)
        try:
            snapshot = self._require_exclusive_owner()
            report["external_peers_at_disposal"] = list(snapshot.established_peers)
            # This is an owned server, so explicitly set its baseline before
            # disposing it. This does not assume the manager's constructor state.
            try:
                baseline = self.set_synchronous_mode(False, purpose="dispose_baseline")
                report["disposal_mode_request"] = baseline
            except Exception as exc:
                # Still dispose a server we own; record that state restoration
                # failed, but do not leave an owned TM alive solely for retry.
                report["disposal_mode_request"] = {
                    "status": "rpc_failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            report["mode_calls"] = list(self.mode_calls)
            self._require_exclusive_owner()
            self.tm.shut_down()
            report["shutdown_attempted"] = True
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                remaining = self._inspect(self.port)
                if not remaining.listening_pids:
                    report["listener_absence_verified"] = True
                    break
                if remaining.listening_pids != frozenset({self.owner_pid}):
                    raise TrafficManagerOwnershipError(
                        "TM listener ownership changed during shutdown: "
                        f"{sorted(remaining.listening_pids)}"
                    )
                time.sleep(0.05)
            if not report["listener_absence_verified"]:
                raise TrafficManagerOwnershipError(
                    f"TM server did not release port {self.port} after shut_down()"
                )
            report["status"] = "success" if mode_sequence_valid else "failed"
            if not mode_sequence_valid:
                report["error"] = (
                    "required initialize-false and episode-true requests, an in-episode "
                    "exclusive ownership check, or an RPC-success condition was missing"
                )
            self._disposed = True
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
        self._dispose_report = report
        if report.get("listener_absence_verified"):
            with self._ports_lock:
                self._reserved_ports.discard(self.port)
            self._released = True
        return dict(report)


__all__ = [
    "EndpointSnapshot",
    "TrafficManagerLease",
    "TrafficManagerOwnershipError",
    "inspect_local_tcp_endpoint",
]

