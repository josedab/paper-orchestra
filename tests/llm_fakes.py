import asyncio
import threading
import time
from types import SimpleNamespace


class JsonRpcError(Exception):
    def __init__(self, code, message, data=None):
        self.code = code
        self.message = message
        self.data = data
        super().__init__(f"JSON-RPC Error {code}: {message}")


class RuntimeCrash(RuntimeError):
    def __init__(self):
        super().__init__("Session closed before response completed")


def copilot_model(model_id, *, vision=False, policy=None):
    return SimpleNamespace(
        id=model_id,
        capabilities=SimpleNamespace(supports=SimpleNamespace(vision=vision)),
        policy=None if policy is None else SimpleNamespace(state=policy),
    )


class FakeCopilot:
    def __init__(self, models=(), *, authenticated=True, reply="ok", client_class=None):
        self.models = list(models)
        self.authenticated = authenticated
        self.reply = reply
        self.client_class = client_class or FakeCopilotClient
        self.replies = []
        self.start_errors = []
        self.abort_error = None
        self.delete_error = None
        self.hanging = set()
        self.factory_delay = 0.0
        self.stop_delay = 0.0
        self.delete_delay = 0.0
        self.gate = threading.Event()
        self.gate.set()
        self.session_gate = threading.Event()
        self.session_gate.set()
        self.clients = []
        self.factory_threads = []
        self.base_directories = []
        self.calls = []
        self.finished = []
        self.created = []
        self.sends = []
        self.aborted = []
        self.deleted = []
        self.spawns = 0
        self.in_flight = 0
        self.max_in_flight = 0

    def factory(self, base_directory):
        self.factory_threads.append(threading.current_thread().name)
        time.sleep(self.factory_delay)
        self.base_directories.append(base_directory)
        client = self.client_class(self)
        self.clients.append(client)
        return client

    @property
    def sessions(self):
        return {
            session_id: session
            for client in self.clients
            for session_id, session in client.sessions.items()
        }

    def crash(self):
        self.clients[-1].connected = False

    def count(self, name):
        return sum(call == name for call, _ in self.calls)

    def record(self, name):
        self.calls.append((name, threading.current_thread()))


class FakeCopilotClient:
    def __init__(self, service):
        self.service = service
        self.connected = False
        self._rpc = None
        self.sessions = {}

    @property
    def rpc(self):
        if self._rpc is None:
            raise RuntimeError("Client is not connected. Call start() first.")
        return self._rpc

    async def _hang_while_listed(self, name):
        while name in self.service.hanging:
            await asyncio.sleep(0.005)

    def _disconnect(self):
        self.connected = False
        self._rpc = None
        self.sessions.clear()

    async def start(self):
        self.service.record("start")
        await self._hang_while_listed("start")
        if self.service.start_errors:
            raise self.service.start_errors.pop(0)
        if not self.connected:
            self.connected = True
            self._rpc = object()
            self.service.spawns += 1

    async def stop(self):
        self.service.record("stop")
        await self._hang_while_listed("stop")
        await asyncio.sleep(self.service.stop_delay)
        self._disconnect()
        self.service.finished.append("stop")

    async def force_stop(self):
        self.service.record("force_stop")
        await self._hang_while_listed("force_stop")
        self._disconnect()
        self.service.finished.append("force_stop")

    async def ping(self, message=None):
        self.service.record("ping")
        if self._rpc is None:
            await self.start()
        if not self.connected:
            raise RuntimeError("Client not connected")

    async def get_auth_status(self):
        self.service.record("get_auth_status")
        return SimpleNamespace(
            is_authenticated=self.service.authenticated,
            login="octocat",
            auth_type="token",
        )

    async def list_models(self):
        self.service.record("list_models")
        return list(self.service.models)

    async def create_session(
        self, *, model, system_message, tools, state, working_directory
    ):
        service = self.service
        service.record("create_session")
        while not service.session_gate.is_set():
            await asyncio.sleep(0.005)
        if self._rpc is None:
            await self.start()
        if not self.connected:
            raise RuntimeError("Client not connected")
        service.created.append(
            {
                "model": model,
                "system_message": system_message,
                "tools": tools,
                "state": state,
                "working_directory": working_directory,
            }
        )
        session = FakeSession(self, f"session-{len(service.created)}")
        self.sessions[session.session_id] = session
        return session

    async def delete_session(self, session_id):
        service = self.service
        service.record("delete_session")
        if self._rpc is None:
            await self.start()
        await asyncio.sleep(service.delete_delay)
        if service.delete_error is not None:
            raise service.delete_error
        self.sessions.pop(session_id, None)
        service.deleted.append(session_id)


class FakeSession:
    def __init__(self, client, session_id):
        self._client = client
        self._service = client.service
        self.session_id = session_id

    async def send_and_wait(self, prompt, *, attachments=None, timeout=60.0):
        service = self._service
        service.record("send_and_wait")
        service.sends.append({"prompt": prompt, "attachments": attachments})
        outcome = service.replies.pop(0) if service.replies else service.reply
        service.in_flight += 1
        service.max_in_flight = max(service.max_in_flight, service.in_flight)
        try:
            return await asyncio.wait_for(self._play(outcome), timeout)
        except TimeoutError:
            raise TimeoutError(
                f"Timeout after {timeout}s waiting for session.idle"
            ) from None
        finally:
            service.in_flight -= 1

    async def _play(self, outcome):
        while not self._service.gate.is_set():
            await asyncio.sleep(0.005)
        if isinstance(outcome, RuntimeCrash):
            self._client.connected = False
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome is None:
            return None
        return SimpleNamespace(data=SimpleNamespace(content=outcome))

    async def abort(self):
        self._service.record("abort")
        if self._service.abort_error is not None:
            raise self._service.abort_error
        self._service.aborted.append(self.session_id)
