"""MCP 传输层（§3.5.8）：把"发一条 JSON-RPC、收一条回复"抽象成四个动作；会话层不关心对面是 HTTP 还是子进程。

- 这里没有协议语义：initialize / tools/list / tools/call 属于会话层（session.py），传输只搬消息；
  但回复由本层用 rpc.parse_reply 校过：request 返回 result，抛 TransportError（连接不可靠）或 JsonRpcError（服务器说不行）。
- 一切故障统一抛 TransportError（连不上、已关闭、对端退出、读写失败、回复帧格式不对），
  对端在协议里返回的 error 对象则抛 JsonRpcError（rpc.py）——会话层据此区分"重连"和"把错误交给模型"。
- stdio 不用 asyncio 子进程：main.py 在 Windows 用 Selector 循环，create_subprocess_exec 在其上抛 NotImplementedError（MB-1b 实测）；
  StdioTransport 用 Popen + 读线程 + run_in_executor，两种循环策略下行为一致。
- HTTP 用 Streamable HTTP 的无状态模式：每次 request 一个 POST，响应 JSON 或 SSE；对端给了 Mcp-Session-Id 就回带；
  bearer token 从环境变量取，取不到 → start 失败（fail closed）。
- 超时统一在 session._exchange 用 wait_for 兜底，传输层自身不设超时。"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import threading
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from app.core.config.settings import McpServerConfig

logger = logging.getLogger(__name__)


class TransportError(RuntimeError):
    """传输故障：与业务无关，调用方按"连接不可靠"处理（重连 / 标失效 / 计入熔断）。"""

    def __init__(self, message: str, *, cause: BaseException | None = None) -> None:
        super().__init__(message)
        self.cause = cause


# rpc.py 顶部反向导入 TransportError：这条导入必须放在类定义之后，两种导入顺序才都安全。
from app.core.mcp import rpc  # noqa: E402


class Transport(ABC):
    """一条到单个 MCP 服务器的连接。request 必须等到带匹配 id 的回复并校验后返回 result；notify 发完即返回。
    start 幂等；close 幂等且可重复调用。"""

    @abstractmethod
    async def start(self) -> None: ...

    @abstractmethod
    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any: ...

    @abstractmethod
    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...


def _tag(config: "McpServerConfig") -> str:
    return f"mcp[{config.name}]"


def _ensure_env(passthrough: tuple[str, ...]) -> dict[str, str]:
    """只透传白名单变量（McpServerConfig.env_passthrough）；Windows 下子进程缺 SYSTEMROOT 会异常。"""
    env = {k: os.environ[k] for k in passthrough if k in os.environ}
    if sys.platform == "win32" and "SYSTEMROOT" in os.environ:
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return env


class StdioTransport(Transport):
    """stdio 子进程：Popen + 读线程 + run_in_executor。读线程把带 id 的回复配给等待中的 future；通知只记日志。"""

    _GRACE_SECONDS = 2.0

    def __init__(self, config: "McpServerConfig") -> None:
        self._cfg = config
        self._proc: subprocess.Popen[bytes] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._pending: dict[int, asyncio.Future] = {}
        self._write_lock = threading.Lock()
        self._started = False
        self._closed = False       # 调用方关的
        self._eof = False           # 对端 stdout 先关了
        self._stderr_tail = ""

    async def start(self) -> None:
        if self._started:
            return
        self._loop = asyncio.get_running_loop()
        cmd = [self._cfg.command, *self._cfg.args]
        kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "env": _ensure_env(self._cfg.env_passthrough),
        }
        if self._cfg.cwd:
            kwargs["cwd"] = self._cfg.cwd
        try:
            self._proc = await self._loop.run_in_executor(None, lambda: subprocess.Popen(cmd, **kwargs))
        except OSError as exc:
            raise TransportError(f"{_tag(self._cfg)} stdio 启动失败: {cmd[0]}: {exc}", cause=exc) from exc
        self._started = True
        threading.Thread(target=self._read_stdout, name=f"mcp-stdio-read-{self._cfg.name}", daemon=True).start()
        threading.Thread(target=self._drain_stderr, name=f"mcp-stdio-err-{self._cfg.name}", daemon=True).start()
        logger.info("%s stdio started: %s", _tag(self._cfg), cmd[0])

    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        msg = rpc.request(method, params)
        fut: asyncio.Future = self._loop_ref().create_future()
        self._pending[msg["id"]] = fut          # 先登记再写：回复可能在写返回前就到
        try:
            await self._send(msg)
            return await fut
        finally:
            self._pending.pop(msg["id"], None)   # 超时/取消（wait_for）后不再占位

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        await self._send(rpc.notification(method, params))

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._fail_pending(TransportError(f"{_tag(self._cfg)} closed"))
        proc, self._proc = self._proc, None
        if proc is None:
            return

        def shutdown() -> None:
            try:
                proc.stdin.close()                       # 让对端读到 EOF 正常退出
            except (OSError, ValueError):
                pass
            try:
                proc.wait(timeout=self._GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=self._GRACE_SECONDS)
                except subprocess.TimeoutExpired:
                    proc.kill()
                proc.wait(timeout=self._GRACE_SECONDS)
            except Exception:                           # 关闭路径不抛
                pass

        loop = self._loop or asyncio.get_running_loop()
        await loop.run_in_executor(None, shutdown)
        logger.info("%s stdio closed: returncode=%s", _tag(self._cfg), proc.returncode)

    # ---- 内部 ----

    def _loop_ref(self) -> asyncio.AbstractEventLoop:
        if self._closed or self._eof:
            raise TransportError(f"{_tag(self._cfg)} closed")
        if not self._started or self._loop is None:
            raise TransportError(f"{_tag(self._cfg)} not started（start() 未调用）")
        return self._loop

    def _stderr_hint(self) -> str:
        return f"；stderr: {self._stderr_tail[-200:]}" if self._stderr_tail else ""

    async def _send(self, msg: dict[str, Any]) -> None:
        loop = self._loop_ref()
        proc = self._proc
        if proc is None:
            raise TransportError(f"{_tag(self._cfg)} not started")
        code = proc.poll()
        if code is not None:
            raise TransportError(f"{_tag(self._cfg)} 对端已退出（code {code}）{self._stderr_hint()}")
        data = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")

        def write() -> None:
            with self._write_lock:
                proc.stdin.write(data)
                proc.stdin.flush()

        try:
            await loop.run_in_executor(None, write)
        except (OSError, ValueError) as exc:            # ValueError：写已关闭的管道
            raise TransportError(f"{_tag(self._cfg)} 写入失败（对端已退出？）{self._stderr_hint()}", cause=exc) from exc

    def _read_stdout(self) -> None:
        proc, loop = self._proc, self._loop
        if proc is None or loop is None:
            return
        try:
            for raw in proc.stdout:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    logger.warning("%s stdout 非 JSON 行已忽略: %s", _tag(self._cfg), line[:200])
                    continue
                loop.call_soon_threadsafe(self._dispatch, msg)
        except (OSError, ValueError):
            pass
        finally:
            try:
                loop.call_soon_threadsafe(self._on_stdout_eof)
            except RuntimeError:                       # 事件循环已关
                pass

    def _dispatch(self, msg: Any) -> None:
        if not isinstance(msg, dict) or "id" not in msg:
            logger.debug("%s notification: %s", _tag(self._cfg), str(msg)[:200])
            return
        fut = self._pending.pop(msg["id"], None)
        if fut is None or fut.done():
            logger.warning("%s 无人等待的回复已忽略: %s", _tag(self._cfg), str(msg)[:200])
            return
        try:
            fut.set_result(rpc.parse_reply(msg, msg["id"]))
        except (TransportError, rpc.JsonRpcError) as exc:
            fut.set_exception(exc)

    def _on_stdout_eof(self) -> None:
        if self._closed:
            return
        self._eof = True
        self._fail_pending(TransportError(f"{_tag(self._cfg)} 对端已退出{self._stderr_hint()}"))

    def _fail_pending(self, exc: Exception) -> None:
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(exc)
        self._pending.clear()

    def _drain_stderr(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            for raw in proc.stderr:                     # 只排空防阻塞；保留尾部供诊断
                self._stderr_tail = (self._stderr_tail + raw.decode("utf-8", errors="replace"))[-500:]
        except (OSError, ValueError):
            pass


class HttpTransport(Transport):
    """Streamable HTTP 无状态模式：每次 request 一个 POST；响应 JSON 或 SSE；对端给了 Mcp-Session-Id 就回带；close 时 DELETE 注销。"""

    def __init__(self, config: "McpServerConfig", *, client: httpx.AsyncClient | None = None) -> None:
        self._cfg = config
        self._client = client or httpx.AsyncClient(timeout=None)      # 超时由 session 兜底
        self._owns_client = client is None
        self._headers: dict[str, str] = {"Accept": "application/json, text/event-stream"}
        self._session_id: str | None = None
        self._started = False
        self._closed = False

    async def start(self) -> None:
        if self._started:
            return
        if self._cfg.token_env:
            token = os.environ.get(self._cfg.token_env)
            if not token:
                raise TransportError(f"{_tag(self._cfg)} token 环境变量 {self._cfg.token_env} 未设置（fail closed）")
            self._headers["Authorization"] = f"Bearer {token}"
        self._started = True

    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        msg = rpc.request(method, params)
        reply = await self._post(msg)
        if reply is None:
            raise TransportError(f"{_tag(self._cfg)} {method}: 服务器接受了请求但未返回回复（202）")
        return rpc.parse_reply(reply, msg["id"])

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        await self._post(rpc.notification(method, params), expect_reply=False)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._session_id:
                try:
                    await self._client.delete(self._cfg.url, headers={**self._headers, "Mcp-Session-Id": self._session_id})
                except httpx.HTTPError:                              # 注销尽力而为
                    pass
        finally:
            if self._owns_client:
                await self._client.aclose()

    async def _post(self, msg: dict[str, Any], *, expect_reply: bool = True) -> dict[str, Any] | None:
        if self._closed:
            raise TransportError(f"{_tag(self._cfg)} closed")
        if not self._started:
            raise TransportError(f"{_tag(self._cfg)} not started（start() 未调用）")
        headers = dict(self._headers)
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        try:
            resp = await self._client.post(self._cfg.url, json=msg, headers=headers)
        except httpx.HTTPError as exc:
            raise TransportError(f"{_tag(self._cfg)} {self._cfg.url}: {exc.__class__.__name__}: {exc}", cause=exc) from exc
        sid = resp.headers.get("mcp-session-id")
        if sid:
            self._session_id = sid
        if resp.status_code == 404:
            raise TransportError(f"{_tag(self._cfg)} 会话已过期（404），需重新 initialize")
        if resp.status_code >= 400:
            raise TransportError(f"{_tag(self._cfg)} HTTP {resp.status_code}: {resp.text[:200]}")
        if not expect_reply:
            return None
        if resp.status_code == 202:
            return None
        ctype = resp.headers.get("content-type", "")
        if "text/event-stream" in ctype:
            return self._first_sse_json(resp.text, msg["id"])
        if "application/json" not in ctype:
            raise TransportError(f"{_tag(self._cfg)} 非法 content-type: {ctype[:100]}")
        try:
            return json.loads(resp.text)
        except ValueError as exc:
            raise TransportError(f"{_tag(self._cfg)} 响应不是 JSON: {resp.text[:200]}") from exc

    def _first_sse_json(self, text: str, expected_id: int) -> dict[str, Any]:
        """SSE 流里取第一条带匹配 id 的回复；通知/进度事件跳过。"""
        data_lines: list[str] = []

        def take() -> dict[str, Any] | None:
            if not data_lines:
                return None
            try:
                ev = json.loads("\n".join(data_lines))
            except ValueError:
                return None
            if isinstance(ev, dict) and ev.get("id") == expected_id:
                return ev
            return None

        for line in text.split("\n"):
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
                continue
            if line.strip() == "":
                found = take()
                if found is not None:
                    return found
                data_lines = []
        found = take()
        if found is None:
            raise TransportError(f"{_tag(self._cfg)} SSE 流中没有 id {expected_id} 的回复")
        return found


def build_transport(config: "McpServerConfig") -> Transport:
    """lifespan 的工厂：按 McpServerConfig.transport 选型；未知类型 → TransportError（manager 降级，不拒绝启动）。"""
    if config.transport == "http":
        return HttpTransport(config)
    if config.transport == "stdio":
        return StdioTransport(config)
    raise TransportError(f"{_tag(config)} 未知 transport: {config.transport}")
