"""CARLA-free TM ownership, control, and disposal contract tests."""
from __future__ import annotations

import os
import threading

import pytest

from envs.traffic_manager_ownership import (
    EndpointSnapshot,
    TrafficManagerLease,
    TrafficManagerOwnershipError,
)


PORT = 18321


class Endpoint:
    def __init__(self):
        self.pid = os.getpid()
        self.listening = False
        self.peers = ()
        self.carla_peers = ()

    def __call__(self, _port):
        return EndpointSnapshot(
            frozenset({self.pid}) if self.listening else frozenset(),
            tuple(self.peers),
            tuple(self.carla_peers),
            frozenset({self.pid + 1}),
        )


class FakeTM:
    def __init__(self, endpoint, *, setter_error=None, shutdown_error=None):
        self.endpoint = endpoint
        self.setter_error = setter_error
        self.shutdown_error = shutdown_error
        self.modes = []
        self.shutdown_calls = 0

    def get_port(self):
        return PORT

    def set_synchronous_mode(self, enabled):
        if self.setter_error:
            raise self.setter_error
        self.modes.append(bool(enabled))

    def shut_down(self):
        self.shutdown_calls += 1
        if self.shutdown_error:
            raise self.shutdown_error
        self.endpoint.listening = False


class FakeClient:
    def __init__(self, endpoint, tm):
        self.endpoint, self.tm = endpoint, tm
        self.calls = []

    def get_trafficmanager(self, port):
        self.calls.append(port)
        if getattr(self.tm, "create_server", True):
            self.endpoint.listening = True
        return self.tm


@pytest.fixture(autouse=True)
def clear_process_leases():
    with TrafficManagerLease._ports_lock:
        TrafficManagerLease._reserved_ports.discard(PORT)
    yield
    with TrafficManagerLease._ports_lock:
        TrafficManagerLease._reserved_ports.discard(PORT)


def make_lease(*, setter_error=None, shutdown_error=None):
    endpoint = Endpoint()
    tm = FakeTM(endpoint, setter_error=setter_error, shutdown_error=shutdown_error)
    client = FakeClient(endpoint, tm)
    lease = TrafficManagerLease.acquire(
        client, PORT, endpoint_inspector=endpoint, wait_seconds=0
    )
    return lease, endpoint, tm, client


def test_owned_manager_initializes_controls_and_disposes_cleanly():
    lease, endpoint, tm, client = make_lease()
    assert client.calls == [PORT]
    lease.set_synchronous_mode(False, purpose="initialize")
    lease.set_synchronous_mode(True, purpose="episode")
    lease.verify_exclusive()

    report = lease.dispose()
    assert tm.modes == [False, True, False]
    assert tm.shutdown_calls == 1
    assert endpoint.listening is False
    assert report["status"] == "success"
    assert report["listener_absence_verified"] is True
    assert report["required_mode_requests_accepted"] is True
    assert report["state_readback_available"] is False


def test_port_conflict_fails_before_connecting_or_mutating_tm():
    endpoint = Endpoint()
    endpoint.listening = True
    tm = FakeTM(endpoint)
    client = FakeClient(endpoint, tm)
    with pytest.raises(TrafficManagerOwnershipError, match="already occupied"):
        TrafficManagerLease.acquire(client, PORT, endpoint_inspector=endpoint)
    assert client.calls == []
    assert tm.modes == []
    assert tm.shutdown_calls == 0


def test_unrelated_carla_rpc_client_fails_closed_before_tm_creation():
    endpoint = Endpoint()
    endpoint.carla_peers = ("192.0.2.20:53000",)
    tm = FakeTM(endpoint)
    client = FakeClient(endpoint, tm)
    with pytest.raises(TrafficManagerOwnershipError, match="CARLA RPC is shared"):
        TrafficManagerLease.acquire(client, PORT, endpoint_inspector=endpoint)
    assert client.calls == []
    assert tm.modes == []


def test_tm_client_without_local_listener_is_rejected_without_setters():
    endpoint = Endpoint()
    tm = FakeTM(endpoint)
    tm.create_server = False
    client = FakeClient(endpoint, tm)
    with pytest.raises(TrafficManagerOwnershipError, match="TM-client"):
        TrafficManagerLease.acquire(
            client, PORT, endpoint_inspector=endpoint, wait_seconds=0
        )
    assert tm.modes == []
    assert tm.shutdown_calls == 0


def test_external_tm_client_blocks_mode_changes_and_shutdown():
    lease, endpoint, tm, _ = make_lease()
    endpoint.peers = ("127.0.0.1",)
    with pytest.raises(TrafficManagerOwnershipError, match="external clients"):
        lease.set_synchronous_mode(False, purpose="initialize")
    report = lease.dispose()
    assert report["status"] == "failed"
    assert report["shutdown_attempted"] is False
    assert tm.modes == []
    assert tm.shutdown_calls == 0


def test_step_boundary_ownership_check_rejects_a_new_peer():
    lease, endpoint, _, _ = make_lease()
    assert lease.verify_exclusive()["verified"] is True
    endpoint.peers = ("192.0.2.8",)
    with pytest.raises(TrafficManagerOwnershipError, match="external clients"):
        lease.verify_exclusive()
    assert lease.diagnostics()["episode_exclusive_checks"] == 2
    assert lease.diagnostics()["ownership_failures"]
    endpoint.peers = ()
    lease.dispose()


def test_mode_rpc_failure_does_not_claim_state_and_owned_server_is_disposed():
    lease, endpoint, tm, _ = make_lease(setter_error=TimeoutError("TM RPC timeout"))
    with pytest.raises(TrafficManagerOwnershipError, match="request failed"):
        lease.set_synchronous_mode(False, purpose="initialize")
    report = lease.dispose()
    assert report["status"] == "failed"
    assert report["shutdown_attempted"] is True
    assert report["listener_absence_verified"] is True
    assert endpoint.listening is False
    assert tm.shutdown_calls == 1


def test_shutdown_rpc_failure_keeps_isolation_unverified():
    lease, endpoint, tm, _ = make_lease(shutdown_error=ConnectionError("lost TM RPC"))
    lease.set_synchronous_mode(False, purpose="initialize")
    lease.set_synchronous_mode(True, purpose="episode")
    report = lease.dispose()
    assert report["status"] == "failed"
    assert report["listener_absence_verified"] is False
    assert report["error"].startswith("ConnectionError:")
    assert endpoint.listening is True
    assert tm.shutdown_calls == 1


def test_process_local_duplicate_lease_is_rejected():
    lease, _, _, _ = make_lease()
    with pytest.raises(TrafficManagerOwnershipError, match="already leased"):
        TrafficManagerLease.acquire(
            FakeClient(Endpoint(), FakeTM(Endpoint())), PORT,
            endpoint_inspector=lambda port: EndpointSnapshot(frozenset(), ()),
        )
    lease.dispose()


def test_mode_sequence_must_be_established_before_isolation_can_pass():
    lease, _, _, _ = make_lease()
    # The manager is disposed, but no episode synchronous-mode request was
    # acknowledged, so disposal cannot certify this as a valid run lifecycle.
    lease.set_synchronous_mode(False, purpose="initialize")
    report = lease.dispose()
    assert report["listener_absence_verified"] is True
    assert report["required_mode_requests_accepted"] is False
    assert report["status"] == "failed"

