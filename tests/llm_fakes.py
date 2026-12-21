import asyncio
import threading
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


class FakeCopilotClient:
    def __init__(self, models=(), *, authenticated=True, reply="ok"):
        self.models = list(models)
        self.authenticated = authenticated
        self.reply = reply
        self.replies = []
        self.start_errors = []
        self.abort_error = None
        self.delete_error = None
        self.hanging = set()
        self.stop_delay = 0.0
        self.connected = False
        self._rpc = None
        self.spawns = 0
        self.gate = threading.Event()
        self.gate.set()
        self.session_gate = threading.Event()
        self.session_gate.set()
        self.base_directories = []
        self.calls = []
        self.finished = []
        self.created = []
        self.sessions = {}
        self.sends = []
        self.aborted = []
        self.deleted = []
        self.in_flight = 0
        self.max_in_flight = 0

    def factory(self, base_directory):
        self.base_directories.append(base_directory)
        return self

    def count(self, name):
        return sum(call == name for call, _ in self.calls)

    def _record(self, name):
        self.calls.append((name, threading.current_thread()))

    async def _hang_while_listed(self, name):
        while name in self.hanging:
            await asyncio.sleep(0.005)

    def _disconnect(self):
        self.connected = False
        self._rpc = None
        self.sessions.clear()

    @property
    def rpc(self):
        if self._rpc is None:
            raise RuntimeError("Client is not connected. Call start() first.")
        return self._rpc

    async def start(self):
        self._record("start")
        await self._hang_while_listed("start")
        if self.start_errors:
            raise self.start_errors.pop(0)
        if not self.connected:
            self.connected = True
            self._rpc = object()
            self.spawns += 1

    async def stop(self):
        self._record("stop")
        await self._hang_while_listed("stop")
        await asyncio.sleep(self.stop_delay)
        self._disconnect()
        self.finished.append("stop")

    async def force_stop(self):
        self._record("force_stop")
        await self._hang_while_listed("force_stop")
        self._disconnect()
        self.finished.append("force_stop")

    async def get_auth_status(self):
        self._record("get_auth_status")
        return SimpleNamespace(
            is_authenticated=self.authenticated, login="octocat", auth_type="token"
        )

    async def list_models(self):
        self._record("list_models")
        return list(self.models)

    async def create_session(
        self, *, model, system_message, tools, state, working_directory
    ):
        self._record("create_session")
        while not self.session_gate.is_set():
            await asyncio.sleep(0.005)
        if not self.connected:
            raise RuntimeError("Client not connected")
        self.created.append(
            {
                "model": model,
                "system_message": system_message,
                "tools": tools,
                "state": state,
                "working_directory": working_directory,
            }
        )
        session = FakeSession(self, f"session-{len(self.created)}")
        self.sessions[session.session_id] = session
        return session

    async def delete_session(self, session_id):
        self._record("delete_session")
        if self.delete_error is not None:
            raise self.delete_error
        self.sessions.pop(session_id, None)
        self.deleted.append(session_id)


class FakeSession:
    def __init__(self, client, session_id):
        self._client = client
        self.session_id = session_id

    async def send_and_wait(self, prompt, *, attachments=None, timeout=60.0):
        client = self._client
        client._record("send_and_wait")
        client.sends.append({"prompt": prompt, "attachments": attachments})
        outcome = client.replies.pop(0) if client.replies else client.reply
        client.in_flight += 1
        client.max_in_flight = max(client.max_in_flight, client.in_flight)
        try:
            return await asyncio.wait_for(self._play(outcome), timeout)
        except TimeoutError:
            raise TimeoutError(
                f"Timeout after {timeout}s waiting for session.idle"
            ) from None
        finally:
            client.in_flight -= 1

    async def _play(self, outcome):
        while not self._client.gate.is_set():
            await asyncio.sleep(0.005)
        if isinstance(outcome, RuntimeCrash):
            self._client.connected = False
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome is None:
            return None
        return SimpleNamespace(data=SimpleNamespace(content=outcome))

    async def abort(self):
        self._client._record("abort")
        if self._client.abort_error is not None:
            raise self._client.abort_error
        self._client.aborted.append(self.session_id)
