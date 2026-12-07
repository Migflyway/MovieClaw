"""只在网盘上的条目怎么读到同目录的 NFO（cloud-storage.md §4.1）。

纳管与「上传后释放本地」的条目在宿主上没有字节：台账路径是虚拟位置
（``cloud.local_dir_for``），``Path(...).with_suffix(".nfo")`` 永远读不到。把刮削结果
（NFO、海报）写进网盘的插件（如 av-subscribe）于是白写了，条目只能拿文件名当标题。

这里做两件事：**按台账行找到网盘上的同名 ``.nfo``，取一次、解析出来**；以及给
``library/cloud_artwork`` 提供同一份列举与取字节的零件（海报缓存、请求链路只读缓存）。

- **找不到用什么**：``list_files``（只列视频的直属目录）。调用方在一轮里传入同一个
  ``ListingCache``，同一文件夹只列一次——NFO 回填每轮处理几十个条目，常常落在同一两个
  ``文件夹里。
- **取字节**：``direct_link`` 拿服务器直链，``httpx`` 取回整份（限 2 MB、10/30 秒超时）。
  取不到、太大、解析不了**都不抛**，返回 ``None`` 由调用方按「没有 NFO」处理。
- **不缓存字节**：调用方（``library/nfo_backfill``）把结论写进 ``media_metadata.nfo_fingerprint``
  （``cloud:<remote_id>:<size>:<sha1>``），之后靠这一列判断「查过了」，不再下载。刷新元数据
  时按用户的一次明确动作再取一次。

只服务本地身份（``MediaSource.LOCAL`` 的条目）：TMDB 识别链一行未动。
"""

from __future__ import annotations

import logging
import posixpath
from collections.abc import Iterable
from dataclasses import dataclass, field

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from movieclaw_api.services.drives import gateway, sources
from movieclaw_api.services.library.nfo import LocalNfo, parse_local_sidecar
from movieclaw_db.models.library_cloud_folder import LibraryCloudFolder
from movieclaw_db.models.library_file import LibraryFile
from movieclaw_db.models.library_file_replica import REPLICA_VERIFIED, LibraryFileReplica
from movieclaw_db.repositories.drive_account_repo import DriveAccountRepository
from movieclaw_db.repositories.library_cloud_repo import LibraryCloudRepository
from movieclaw_playback.credential_redirects import open_followed_stream
from movieclaw_sdk import drives as dv

logger = logging.getLogger("movieclaw_api.library_cloud_sidecar")

#: 旁车整份读进内存的默认上限；正常 NFO 几十 KB，超过这个的不是 NFO。
#: 海报（``library/cloud_artwork``）自己给上限，不共用这个值
MAX_NFO_BYTES = 2 * 1024 * 1024

#: 取字节的超时：连不上 10 秒、读不动 30 秒就放弃（网盘可能很慢，不能拖住后台任务）
_TIMEOUT = httpx.Timeout(10.0, read=30.0)
_DEADLINE_S = 30.0


@dataclass(frozen=True, slots=True)
class RemoteNfo:
    """列举里认出来的一个网盘文件（NFO、海报；还没取字节）。"""

    account_id: int
    remote_id: str
    name: str
    size: int
    #: 网盘列表给的 SHA1（大写）；不给就是 None
    sha1: str | None = None


@dataclass
class ListingCache:
    """单轮共享账号下的直属目录列表，按文件 ID 复用已经找到的父目录。"""

    directories: dict[tuple[int, str], dv.RemoteTree | None] = field(default_factory=dict)
    parents: dict[tuple[int, str], str] = field(default_factory=dict)
    backends: dict[int, str | None] = field(default_factory=dict)
    legacy: dict[int, dict[str, RemoteNfo] | None] = field(default_factory=dict)


def nfo_name_for(video_path: str) -> str:
    """视频对应的 NFO 文件名（同目录、同主干、``.nfo``）。"""
    return posixpath.splitext(posixpath.basename(video_path))[0] + ".nfo"


def pick_files(
    files: Iterable[dv.RemoteFile], *, display_path: str, account_id: int
) -> dict[str, RemoteNfo]:
    """目录列举结果：``小写网盘路径 → 文件``（``RemoteFile`` 不带账号，这里补上）。

    一次列举同时服务两种旁车：同名 NFO 与海报（``library/cloud_artwork``），所以这里
    不按扩展名过滤，由调用方按路径各取所需。
    """
    found: dict[str, RemoteNfo] = {}
    for remote in files:
        name = remote.rel_path or remote.name
        path = posixpath.join(display_path, name.strip("/"))
        found[path.lower()] = RemoteNfo(
            account_id=account_id,
            remote_id=remote.remote_id,
            name=posixpath.basename(path),
            size=remote.size,
            sha1=(remote.sha1 or "").upper() or None,
        )
    return found


# ---------------------------------------------------------------------- 按台账行找


@dataclass(frozen=True, slots=True)
class Lookup:
    """一次「这个条目在网盘上有没有 NFO」的完整结论（四种状态必须分清）。

    - ``listed=False``：目录都没列出来（副本没核验、插件不在、限流）—— **没有结论**，
      不能记「查过、没有」，否则一次网盘故障就把这条永久判死；
    - ``remote is None``：列出来了、里面没有同名 NFO —— **事实**，可以记「查过、没有」；
    - ``remote`` 有、``data is None``：有 NFO 但这次没取到（网络/限流/太大）—— **失败**，
      同样不能记「查过、没有」；
    - ``nfo is None``：取到了但解析不出内容 —— 可按「没有可用 NFO」记下。
    """

    listed: bool = True
    remote: RemoteNfo | None = None
    data: bytes | None = None
    nfo: LocalNfo | None = None

    @property
    def fingerprint(self) -> str | None:
        """写进 ``media_metadata.nfo_fingerprint`` 的那串；没有文件时为 None。"""
        return None if self.remote is None else cloud_fingerprint(self.remote)


def cloud_fingerprint(remote: RemoteNfo) -> str:
    """写进 ``media_metadata.nfo_fingerprint`` 的云端 NFO 指纹。

    与本地那份的 ``mtime_ns:大小`` 同一个用途（「查过哪一份」）。加 ``cloud:`` 前缀是为了
    一眼区分来源，也避免与本地格式混判；末段为空是「网盘列表没给哈希」，此时大小仍能
    认出绝大多数替换。
    """
    return f"cloud:{remote.remote_id}:{remote.size}:{remote.sha1 or ''}"


async def read(
    session: AsyncSession,
    row: LibraryFile,
    cache: ListingCache,
    *,
    priority: gateway.Priority = gateway.Priority.BACKGROUND,
) -> Lookup:
    """台账行的同名云端 NFO：取一次、解析出来（四种状态见 ``Lookup``）。

    ``priority``：后台回填用 ``BACKGROUND``（受每日预算的 70% 闸约束）；用户点「刷新
    元数据」时用 ``USER``（不被后台额度拦住，也不插播放在前面）。
    副本没核验、列不出来、下载失败、解析失败都不抛，只记日志。
    """
    located = await _locate(session, row, cache, priority=priority)
    if located is None:
        return Lookup(listed=False)
    if located is _NOT_IN_DIR:
        return Lookup()
    remote = located
    data = await fetch_bytes(remote, priority=priority)
    if data is None:
        return Lookup(remote=remote)
    nfo = parse_local_sidecar(data.decode("utf-8", errors="ignore"), name=remote.name)
    if nfo is None:
        logger.warning("网盘上的 NFO 解析不出内容（%s）", remote.name)
    return Lookup(remote=remote, data=data, nfo=nfo)


#: ``_locate`` 的「列出来了，但目录里没有同名 NFO」：与「没列出来」（None）区分
_NOT_IN_DIR = object()


async def _locate(
    session: AsyncSession,
    row: LibraryFile,
    cache: ListingCache,
    *,
    priority: gateway.Priority,
) -> RemoteNfo | object | None:
    """走到「这个视频的 NFO 是哪一个文件」：None = 列不出来，``_NOT_IN_DIR`` = 目录里没有。"""
    replica = await replica_of(session, row)
    if replica is None or not replica.remote_path:
        return None
    _folder, files = await folder_listing(session, row, replica, cache, priority=priority)
    if files is None:
        return None
    key = posixpath.join(posixpath.dirname(replica.remote_path), nfo_name_for(replica.remote_path))
    found = files.get(key.lower())
    return _NOT_IN_DIR if found is None else found


async def replica_of(session: AsyncSession, row: LibraryFile) -> LibraryFileReplica | None:
    """这一行的网盘副本（已核验的才算；没副本 = 本地有字节，不归这里管）。"""
    if row.id is None:
        return None
    replica = await LibraryCloudRepository(session).replica_of(row.id)
    if replica is None or replica.state != REPLICA_VERIFIED:
        return None
    return replica


async def folder_listing(
    session: AsyncSession,
    row: LibraryFile,
    replica: LibraryFileReplica,
    cache: ListingCache,
    *,
    priority: gateway.Priority,
) -> tuple[LibraryCloudFolder | None, dict[str, RemoteNfo] | None]:
    """按副本文件 ID 找父目录，只列直属文件，供本轮 NFO 和海报查找复用。"""
    folder = await folder_of(session, row, replica)
    if folder is None or not replica.remote_path:
        return folder, {}
    account_id = replica.account_id
    if account_id not in cache.backends:
        account = await DriveAccountRepository(session).get(account_id)
        cache.backends[account_id] = account.backend if account else None
    if cache.backends[account_id] != "115":
        if folder.id is None:
            return folder, None
        if folder.id not in cache.legacy:
            try:
                tree = await gateway.call(
                    account_id, "list_tree", priority=priority, dir_id=folder.remote_dir_id
                )
                cache.legacy[folder.id] = pick_files(
                    tree.files, display_path=folder.display_path, account_id=account_id
                )
            except Exception as exc:  # noqa: BLE001 -- 保持其他网盘的旁车行为
                logger.warning("网盘旁车列举失败（%s）：%s", folder.display_path, exc)
                cache.legacy[folder.id] = None
        return folder, cache.legacy[folder.id]
    file_key = (account_id, replica.remote_id)
    directory = posixpath.dirname(replica.remote_path)
    dir_id = cache.parents.get(file_key)
    try:
        if dir_id is None:
            remote = await gateway.call(
                account_id, "stat", priority=priority, remote_id=replica.remote_id
            )
            dir_id = remote.parent_id
            if not dir_id:
                return folder, {}
            cache.parents[file_key] = dir_id
        key = (account_id, dir_id)
        if key not in cache.directories:
            cache.directories[key] = await _list(account_id, dir_id, priority=priority)
            if listing := cache.directories[key]:
                cache.parents.update(
                    ((account_id, file.remote_id), dir_id) for file in listing.files
                )
    except dv.NotFound:
        return folder, {}
    except Exception as exc:  # noqa: BLE001 -- 临时失败仍按失败退避
        logger.warning("网盘旁车定位失败（%s）：%s", replica.remote_path, exc)
        return folder, None

    listing = cache.directories[key]
    if listing is None:
        return folder, None
    # 比对实时路径与台账。移动或改名后让对账先更新台账，避免串用旧目录的海报。
    ids = [node.remote_id for node in listing.path]
    if not ids or ids[-1] != dir_id or folder.remote_dir_id not in ids:
        return folder, {}
    relative = [node.name for node in listing.path[ids.index(folder.remote_dir_id) + 1 :]]
    if posixpath.join(folder.display_path, *relative).rstrip("/") != directory.rstrip("/"):
        return folder, {}
    if not any(
        file.remote_id == replica.remote_id and file.name == posixpath.basename(replica.remote_path)
        for file in listing.files
    ):
        return folder, {}
    return folder, pick_files(listing.files, display_path=directory, account_id=account_id)


async def folder_of(
    session: AsyncSession, row: LibraryFile, replica: LibraryFileReplica
) -> LibraryCloudFolder | None:
    """台账行落在哪个挂着的文件夹里：按网盘路径前缀认（副本的 folder_id 只是当初从哪儿来的）。"""
    folders = await LibraryCloudRepository(session).folders(row.library_id)
    return max(
        (
            item
            for item in folders
            if item.account_id == replica.account_id
            and _under(item.display_path, replica.remote_path or "")
        ),
        key=lambda item: len(item.display_path),
        default=None,
    )


def _under(root: str, path: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


async def _list(
    account_id: int, dir_id: str, *, priority: gateway.Priority
) -> dv.RemoteTree | None:
    try:
        return await gateway.call(account_id, "list_files", priority=priority, dir_id=dir_id)
    except dv.NotFound:
        return dv.RemoteTree()
    except Exception as exc:  # noqa: BLE001 -- 缓存本轮失败，避免同一目录反复请求
        logger.warning("网盘旁车列举失败（%s）：%s", dir_id, exc)
        return None


async def fetch_bytes(
    remote: RemoteNfo, *, priority: gateway.Priority, max_bytes: int = MAX_NFO_BYTES
) -> bytes | None:
    """一个网盘文件的全部字节；取不到、太大、超时返回 None。"""
    try:
        link = await sources.direct_link(
            remote.account_id,
            remote.remote_id,
            sources.SERVER_USER_AGENT,
            priority=priority,
        )
    except Exception as exc:  # noqa: BLE001 -- 取不到直链按读不到处理
        logger.warning("网盘旁车取直链失败（%s）：%s", remote.name, exc)
        return None
    target = sources.server_link(link)
    try:
        async with _client() as client:
            response = await open_followed_stream(
                client, target.url, target.headers, timeout=_DEADLINE_S
            )
            try:
                return await _read_body(response, remote.name, max_bytes)
            finally:
                await response.aclose()
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("网盘旁车下载失败（%s）：%s", remote.name, exc)
        return None


def _client() -> httpx.AsyncClient:
    """取字节的客户端：直链不走系统代理（与播放链路同一口径），跳转自己跟。"""
    return httpx.AsyncClient(follow_redirects=False, trust_env=False, timeout=_TIMEOUT)


async def _read_body(response: httpx.Response, name: str, max_bytes: int) -> bytes | None:
    if response.status_code != 200:
        logger.warning("网盘旁车下载被拒（%s，HTTP %d）", name, response.status_code)
        return None
    declared = response.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > max_bytes:
        logger.warning("网盘旁车太大（%s，%s 字节），跳过", name, declared)
        return None
    body = bytearray()
    async for chunk in response.aiter_bytes():
        body += chunk
        if len(body) > max_bytes:
            logger.warning("网盘旁车太大（%s），跳过", name)
            return None
    return bytes(body)
