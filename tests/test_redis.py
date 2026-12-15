"""The gateway keeps answering while Redis doesn't."""
import asyncio
import socket
import threading
import time

import pytest
import redis as redis_library

import main
import state
from state import ModelState


class Server:
    """Says +OK to every command while it is answering."""

    def __init__(self):
        self.answering = False
        self.socket = socket.create_server(("127.0.0.1", 0))
        self.port = self.socket.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            connection, _ = self.socket.accept()
            threading.Thread(target=self._talk, args=(connection,), daemon=True).start()

    def _talk(self, connection):
        while data := connection.recv(65536):
            if self.answering:
                commands = sum(line.startswith(b"*") for line in data.split(b"\r\n"))
                connection.sendall(b"+OK\r\n" * commands)


@pytest.fixture
def server():
    server = Server()
    yield server
    server.answering = True  # so the client's thread stops trying


@pytest.fixture
def client(server, monkeypatch):
    client = state._Redis("127.0.0.1", server.port)
    monkeypatch.setattr(state, "redis_client", client)
    return client


def seconds(action):
    start = time.monotonic()
    action()
    return time.monotonic() - start


def test_nothing_waits_for_a_redis_that_doesnt_answer(client):
    def use():
        for _ in range(20):
            state.get_state("fast")
            state.increment_pending("fast")
            state.update_last_request("fast")
    assert seconds(use) < 0.5


def test_starting_the_gateway_waits_briefly(client):
    assert 0.1 < seconds(lambda: client.connect(wait=0.2)) < 1


def test_chats_are_answered_without_redis(client, cluster, ask):
    cluster.running("fast")
    assert ask("fast").status_code == 200
    assert cluster.created == []  # it finds the model that is already there


def test_redis_is_used_once_it_answers(client, server):
    with pytest.raises(redis_library.ConnectionError):
        client.get("key")
    server.answering = True
    client.connect(wait=10)
    assert client.get("key") == "OK"


def test_redis_stopping_to_answer_costs_one_timeout(client, server):
    server.answering = True
    client.connect(wait=10)
    server.answering = False
    assert seconds(lambda: state.get_state("fast")) < 4
    assert seconds(lambda: state.get_state("fast")) < 0.5
    server.answering = True
    client.connect(wait=10)
    assert client.get("key") == "OK"


def test_it_reconnects_before_the_next_command(client, server):
    server.answering = True
    client.connect(wait=10)
    server.answering = False
    state.get_state("fast")
    server.answering = True
    assert client._reachable.wait(10)


def test_startup_goes_on_without_redis(client):
    async def start():
        before = asyncio.all_tasks()
        await main.start_watcher()
        for task in asyncio.all_tasks() - before:
            task.cancel()
    assert seconds(lambda: asyncio.run(start())) < 5
