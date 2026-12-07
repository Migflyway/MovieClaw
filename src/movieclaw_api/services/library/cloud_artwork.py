"""只在网盘上的条目怎么显示自己的海报（cloud-storage.md §4.5）。

NFO 是「库 → 镜像」的一份副本，海报却不是：它和视频一起躺在网盘目录里
（av-subscribe 写在同名 NFO 旁边的 ``poster.jpg``，300 KB 上下），宿主上没有字节。
而图片和元数据不同，**详情页等不起**：``library/items.local_item_artwork`` 被 Web
的 artwork 接口、Jellyfin 图片接口、列表/详情装配同步调用，一次 ``os.stat`` 落空就
返回；在那里联网会把「打开条目」拖成几秒甚至几十秒（网盘限速、风控）。

所以照字幕抽出（``services/media_extract``）的形状拆成两半：

- **后台回填** ``backfill_cloud_artwork``（与 ``backfill_cloud_nfo`` 同形：每轮
  ``_ART_BATCH`` 个、5 分钟一轮、受 ``Priority.BACKGROUND`` 与账号每日预算的 70% 闸
  约束）按台账行的副本去**同一云端目录**找封面，``direct_link`` 取一次字节，落进
  ``data/cache/cloud-artwork/{file_id}.<ext>``，旁边 ``{file_id}.json`` 记
  ``remote_id:size:sha1`` 指纹；
- **请求链路** ``cached_poster`` 只看缓存目录：命中就返回这张文件，没有就立刻返回
  空。**这里没有网络、没有数据库、没有 await**——详情页永远不会因为网盘变慢；
- **库内资产** ``publish_asset``：海报墙、合集封面与 Jellyfin 的 primary 层只认
  ``media_metadata.poster_file``，所以取到封面后顺手把它写进库内图片资产
  （``data/metadata/images/{item_id}/poster.jpg``）。这一步不在请求链路上，只跟
  回填与手动刷新走。

没有封面就什么都不写（海报可能后补，不记「查过、没有」），只在进程内存里退避：
每轮重试坏链会把预算烧光，而退避到期（最长 3 天）会自己再来看一眼。用户点「刷新
元数据」时走 ``refresh_item_poster``（``Priority.USER``，与 ``reread_local_nfo``
同一口径）当场取一次，不等后台。

缓存目录登记在 ``services/storage/registry.py``（``cache.cloud_artwork``），清理
与孤儿判定由宿主既有机制负责。
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import posixpath
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from sqlmodel import select

from movieclaw_api.core.config import get_settings
from movieclaw_api.services.drives import gateway
from movieclaw_api.services.drives.registry import backends
from movieclaw_api.services.library import cloud_sidecar
from movieclaw_api.services.library.artwork import ART_EXTS, artwork_names
from movieclaw_db.engine import get_database
from movieclaw_db.models import (
    FileState,
    LibraryFile,
    MediaItem,
    MediaMetadata,
    MediaSource,
    utcnow,
)
from movieclaw_db.models.library_cloud_folder import LibraryCloudFolder
from movieclaw_db.models.library_file_replica import LibraryFileReplica
from movieclaw_db.models.scheduled_task import TriggerType
from movieclaw_db.repositories.drive_account_repo import DriveAccountRepository
from movieclaw_media.models import MediaKind
from movieclaw_scheduler.registry import register_task

logger = logging.getLogger("movieclaw_api.library_cloud_artwork")

#: 一张封面读进内存的上限：真机 SIRO-5779 那张 302 KB，8 MB 足够容下任何正常海报
MAX_POSTER_BYTES = 8 * 1024 * 1024

#: 一次结果：写进了缓存 / 缓存已经是最新的 / 目录里没有封面 / 这次取不到
Status = Literal["stored", "fresh", "absent", "failed"]


# ---------------------------------------------------------------------- 缓存目录


@dataclass(frozen=True, slots=True)
class CachedPoster:
    """缓存里的一张封面：文件本身 + 记下的指纹（老缓存没有 json 时为 None）。"""

    path: Path
    fingerprint: str | None


def cache_dir() -> Path:
    """封面缓存目录（配置里可改；登记在 storage/registry.py 的 cache.cloud_artwork）。"""
    return Path(get_settings().cloud_artwork_dir)


def fingerprint(remote: cloud_sidecar.RemoteNfo) -> str:
    """``remote_id:size:sha1``：网盘列表给的三样一起认，换了一版就重取。

    115 的整树列举带 SHA1（``list_hashes``）；对方不给哈希时末段为空，大小仍能认出
    绝大多数替换。
    """
    return f"{remote.remote_id}:{remote.size}:{remote.sha1 or ''}"


def read(file_id: int) -> CachedPoster | None:
    """这个台账行缓存过的封面；没有返回 None。**纯磁盘读**，不联网、不查库。"""
    directory = cache_dir()
    record = _record(directory / f"{file_id}.json")
    if record is not None:
        ext = posixpath.splitext(str(record.get("name") or ""))[1].lower()
        path = directory / f"{file_id}{ext}"
        if ext in ART_EXTS and _present(path):
            value = record.get("fingerprint")
            return CachedPoster(path, value if isinstance(value, str) else None)
    # json 没写上或坏了的半成品（写到一半进程被杀）：按扩展名找一遍，图本身仍然能用
    for ext in ART_EXTS:
        path = directory / f"{file_id}{ext}"
        if _present(path):
            return CachedPoster(path, None)
    return None


def cached_poster(files: list[LibraryFile]) -> Path | None:
    """请求链路唯一的入口：这些台账行里谁的封面已经在缓存里。

    只认 ``local_bytes`` 为假的行（本地有字节的条目走条目目录，那边是真相源），
    只看缓存目录——**绝不能在这里联网**，详情页与 Jellyfin 图片接口都同步等它。
    """
    for row in files:
        if row.local_bytes or row.id is None:
            continue
        hit = read(row.id)
        if hit is not None:
            return hit.path
    return None


def cached_ids() -> set[int]:
    """缓存目录里已经有封面的 file_id（回填据此跳过已经做完的条目）。"""
    found: set[int] = set()
    try:
        entries = os.scandir(cache_dir())
    except OSError:
        return found
    with entries:
        for entry in entries:
            ext = posixpath.splitext(entry.name)[1].lower()
            head = entry.name.split(".", 1)[0]
            if ext not in ART_EXTS or not head.isdigit():
                continue
            try:
                if entry.is_file() and entry.stat().st_size > 0:
                    found.add(int(head))
            except OSError:
                continue
    return found


def store(file_id: int, name: str, data: bytes, remote: cloud_sidecar.RemoteNfo) -> Path:
    """把取到的封面落进缓存，返回文件路径。

    先写临时文件再 rename：请求链路可能正好在同时读，永远看不到写了一半的图。
    换了扩展名（``poster.png`` 换成 ``poster.jpg``）时删掉旧的那份，免得 ``read``
    先命中过期的一张。
    """
    directory = cache_dir()
    directory.mkdir(parents=True, exist_ok=True)
    ext = posixpath.splitext(name)[1].lower()
    if ext not in ART_EXTS:
        ext = ".jpg"
    path = directory / f"{file_id}{ext}"
    _replace(path, data)
    for other in ART_EXTS:
        if other != ext:
            _unlink(directory / f"{file_id}{other}")
    record = {
        "file_id": file_id,
        "fingerprint": fingerprint(remote),
        "name": name,
        "stored_at": int(time.time()),
    }
    _replace(directory / f"{file_id}.json", json.dumps(record, ensure_ascii=False).encode())
    return path


def _record(path: Path) -> dict | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def _present(path: Path) -> bool:
    try:
        return path.stat().st_size > 0
    except OSError:
        return False


def _replace(path: Path, data: bytes) -> None:
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _unlink(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink()


# ---------------------------------------------------------------------- 库内图片资产

#: 写进资产目录的封面宽度上限（与 thumbs 的主图同一量级：电视端卡片再大也够）
ASSET_MAX_WIDTH = 1280
#: 透明图合成底色，与前端卡片底色、thumbs 的取值一致
_CARD_BACKGROUND = (0x14, 0x18, 0x24)


def asset_rel(media_item_id: int) -> str:
    """库内图片资产目录里的相对路径（与 ``thumbs.ensure_local_assets`` 同一个习惯）。"""
    return f"{media_item_id}/poster.jpg"


async def publish_asset(session, media_item_id: int, file_id: int) -> bool:  # noqa: ANN001
    """把缓存里的封面写进库内图片资产，返回是否改了库。

    海报墙、合集封面、Jellyfin 的 primary 层都只读 ``media_metadata.poster_file``
    （见 ``items.poster_facts_many``、``jellyfin.routes.images``），光有缓存目录那只
    够详情页与 artwork 接口。用户选过海报（``poster_locked`` 或指向别的资产）时
    不覆盖——那是明确的用户选择，刷新不该洗掉。
    """
    from movieclaw_api.services.library.thumbs import blur_placeholder
    from movieclaw_api.services.media_scrape import assets_root

    cached = read(file_id)
    if cached is None:
        return False
    rel = asset_rel(media_item_id)
    dest = assets_root() / rel
    meta = (
        await session.execute(
            select(MediaMetadata).where(MediaMetadata.media_item_id == media_item_id)
        )
    ).scalar_one_or_none()
    if meta is None:
        meta = MediaMetadata(media_item_id=media_item_id)
    if meta.poster_locked or (meta.poster_file and meta.poster_file != rel):
        return False
    if meta.poster_file == rel and _not_older(dest, cached.path):
        return False
    size = await asyncio.to_thread(_to_jpeg, cached.path, dest)
    if size is None:
        return False
    meta.poster_file = rel
    meta.poster_width, meta.poster_height = size
    meta.poster_blur = await asyncio.to_thread(blur_placeholder, dest)
    meta.updated_at = utcnow()
    session.add(meta)
    return True


def _not_older(dest: Path, source: Path) -> bool:
    """资产是否已经是从这份缓存转出来的（不重转同一个文件）。"""
    try:
        return dest.stat().st_mtime_ns >= source.stat().st_mtime_ns and dest.stat().st_size > 0
    except OSError:
        return False


def _to_jpeg(source: Path, dest: Path) -> tuple[int, int] | None:
    """缓存里的图（jpg/png/webp）→ 资产目录的 JPEG；解不开就返回 None。

    用 Pillow 而不是 ffmpeg：这是一张本来就能在浏览器里显示的图，不需要解码
    视频，也没必要为一个格式转换引入外部进程。
    """
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        with Image.open(source) as src:
            img = ImageOps.exif_transpose(src)
            if img.mode in ("RGBA", "LA", "P"):
                # 透明底的海报：铺前端卡片底色，否则 JPEG 会变成黑底
                rgba = img.convert("RGBA")
                flat = Image.new("RGB", rgba.size, _CARD_BACKGROUND)
                flat.paste(rgba, mask=rgba.getchannel("A"))
                img = flat
            elif img.mode != "RGB":
                img = img.convert("RGB")
            img.thumbnail((ASSET_MAX_WIDTH, ASSET_MAX_WIDTH))
            dest.parent.mkdir(parents=True, exist_ok=True)
            img.save(dest, "JPEG", quality=90, optimize=True)
            return img.size
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        logger.warning("网盘封面转资产失败（%s）：%s", source, exc)
        return None


# ---------------------------------------------------------------------- 找哪一张


def pick_poster(
    files: dict[str, cloud_sidecar.RemoteNfo],
    *,
    video_path: str,
    media_kind: str,
    other_dirs: set[str],
) -> cloud_sidecar.RemoteNfo | None:
    """一次目录列举里，这个视频的封面是哪一张（规则见 ``artwork.py``，不另写一套）。

    - 文件自己的 sidecar（``<主干>-poster.jpg`` 等）精确匹配，永远优先；剧集海报
      不认分集 sidecar（与本地同一口径）；
    - 目录级的 ``poster.jpg`` / ``folder.jpg`` 只在目录**没有别的条目**时才认——
      混放目录里的 poster 是目录自己的图，认了会串图。``other_dirs`` 是「里面躺着
      别的条目视频」的目录集合（由台账算出，见 ``_Round``）。
    """
    suffixes, dir_names = artwork_names("poster")
    if media_kind == MediaKind.TV.value:
        suffixes = ()
    folder = posixpath.dirname(video_path).lower()
    stem = posixpath.splitext(posixpath.basename(video_path))[0].lower()
    for suffix in suffixes:
        for ext in ART_EXTS:
            found = files.get(posixpath.join(folder, f"{stem}{suffix}{ext}"))
            if found is not None:
                return found
    if folder in other_dirs:
        return None
    for name in dir_names:
        for ext in ART_EXTS:
            found = files.get(posixpath.join(folder, f"{name}{ext}"))
            if found is not None:
                return found
    return None


# ---------------------------------------------------------------------- 取一次


@dataclass
class _Round:
    """一轮里共享的东西：列举结果（115 同一直属目录只列一次）与目录归属表。

    目录归属每个文件夹只查一次库：``{目录: 视频属于哪几个条目}``。用户点刷新时
    也用它，所以只活在一次调用里。
    """

    listings: cloud_sidecar.ListingCache = field(default_factory=cloud_sidecar.ListingCache)
    _owners: dict[int, dict[str, set[int]]] = field(default_factory=dict)

    async def other_dirs(self, session, folder: LibraryCloudFolder, item_id: int) -> set[str]:  # noqa: ANN001
        """这个文件夹里「有别的条目视频」的目录（小写、含 display_path 前缀）。"""
        if folder.id is None:
            return set()
        owners = self._owners.get(folder.id)
        if owners is None:
            owners = await _dir_owners(session, folder)
            self._owners[folder.id] = owners
        return {directory for directory, ids in owners.items() if ids - {item_id}}


async def _dir_owners(session, folder: LibraryCloudFolder) -> dict[str, set[int]]:  # noqa: ANN001
    """``目录 → {有视频的条目 id}``：判断目录级 poster 归谁时只查一次库。

    按库 + 账号取副本，再在内存里按 ``display_path`` 前缀筛：网盘文件夹只在它下面
    记账，这条查询覆盖整库的量级（几千行）也不慢，且不必给 LIKE 转义路径里的 ``_``。
    """
    rows = (
        await session.execute(
            select(LibraryFileReplica.remote_path, LibraryFile.media_item_id)
            .join(
                LibraryFile,
                LibraryFile.id == LibraryFileReplica.library_file_id,  # type: ignore[arg-type]
            )
            .where(
                LibraryFile.library_id == folder.library_id,
                LibraryFileReplica.account_id == folder.account_id,
                LibraryFileReplica.remote_path.is_not(None),  # type: ignore[union-attr]
            )
        )
    ).all()
    prefix = folder.display_path.rstrip("/") + "/"
    owners: dict[str, set[int]] = {}
    for path, item_id in rows:
        if not path or item_id is None:
            continue
        if path != folder.display_path and not path.startswith(prefix):
            continue
        owners.setdefault(posixpath.dirname(path.lower()), set()).add(int(item_id))
    return owners


async def _cache_one(
    session,  # noqa: ANN001
    row: LibraryFile,
    *,
    media_kind: str,
    round_: _Round,
    priority: gateway.Priority,
) -> Status:
    """给一个台账行找封面并落盘；四种结局见 ``Status``。取不到/没有都不写任何东西。"""
    replica = await cloud_sidecar.replica_of(session, row)
    if replica is None or not replica.remote_path or row.id is None:
        return "absent"
    folder, files = await cloud_sidecar.folder_listing(
        session, row, replica, round_.listings, priority=priority
    )
    if files is None:
        return "failed"
    if folder is None:
        return "absent"
    others = await round_.other_dirs(session, folder, row.media_item_id or 0)
    art = pick_poster(
        files,
        video_path=replica.remote_path,
        media_kind=media_kind,
        other_dirs=others,
    )
    if art is None:
        return "absent"
    current = read(row.id)
    if current is not None and current.fingerprint == fingerprint(art):
        return "fresh"
    data = await cloud_sidecar.fetch_bytes(art, priority=priority, max_bytes=MAX_POSTER_BYTES)
    if data is None:
        return "failed"
    store(row.id, art.name, data, art)
    logger.info("网盘封面已缓存：《%s》← %s", row.file_path, art.name)
    return "stored"


# ---------------------------------------------------------------------- 退避


#: 单条连续失败后的退避（秒）：第 1、2、3 次及以后封顶。网盘抖一下不该让每条都每
#: 5 分钟重下一次
_FAIL_BACKOFF_S = (3600.0, 6 * 3600.0, 24 * 3600.0, 3 * 24 * 3600.0)
#: 目录里确实没有封面的退避（秒）：海报可能后补，所以**不记永久标记**，但也不每轮
#: 都去列一次网盘——最长 3 天后再看一眼
_ABSENT_BACKOFF_S = (6 * 3600.0, 24 * 3600.0, 3 * 24 * 3600.0)

#: file_id → (连续次数, 下次可再试的 monotonic 时刻)。进程内存，重启清零
_art_failures: dict[int, tuple[int, float]] = {}


def _blocked(file_id: int, now: float) -> bool:
    item = _art_failures.get(file_id)
    return item is not None and item[1] > now


def _remember(file_id: int, *, delays: tuple[float, ...]) -> None:
    count = _art_failures.get(file_id, (0, 0.0))[0] + 1
    delay = delays[min(count, len(delays)) - 1]
    _art_failures[file_id] = (count, time.monotonic() + delay)


def reset_art_failures() -> None:
    """丢掉退避记录（测试换库时用）。"""
    _art_failures.clear()


# ---------------------------------------------------------------------- 后台回填


#: 每轮处理几个条目。一张海报几百 KB，且要逐个取直链（默认每秒一次请求）；
#: 与 NFO 回填同一个量级，慢一点没人会察觉
_ART_BATCH = 20

#: 一次从库里多取几行当候选：已经有缓存 / 正在退避的条目仍会被捞出来，靠翻页跳过，
#: 免得它们把后面的条目一直挡在窗口之外
_CANDIDATE_PAGE = 200


async def _pending(session) -> list[tuple[LibraryFile, str]]:  # noqa: ANN001
    """挑出「本地来源 + 只在网盘上 + 封面还没做完 + 不在退避里」的一小批条目。

    「做完」= 缓存里有这张图**且**库内资产里有 ``poster_file``（海报墙读的是后者）。
    只看缓存会在「缓存写成功、资产还没写」时把条目永久跳过，于是一张图只出现在详情页。
    """
    cached = cached_ids()
    now = time.monotonic()
    picked: list[tuple[LibraryFile, str]] = []
    last_id = 0
    while len(picked) < _ART_BATCH:
        rows = (
            await session.execute(
                select(LibraryFile, MediaItem.kind, MediaMetadata.poster_file)
                .join(MediaItem, MediaItem.id == LibraryFile.media_item_id)  # type: ignore[arg-type]
                .outerjoin(
                    MediaMetadata,
                    MediaMetadata.media_item_id == MediaItem.id,  # type: ignore[arg-type]
                )
                .where(
                    MediaItem.source == MediaSource.LOCAL,
                    MediaItem.kind.in_([MediaKind.VIDEO.value, MediaKind.TV.value]),
                    LibraryFile.local_bytes.is_(False),  # type: ignore[attr-defined]
                    LibraryFile.state == FileState.IN_PLACE,
                    LibraryFile.ignored_at.is_(None),  # type: ignore[union-attr]
                    LibraryFile.id > last_id,  # type: ignore[operator]
                )
                .order_by(LibraryFile.id)
                .limit(_CANDIDATE_PAGE)
            )
        ).all()
        if not rows:
            break
        for row, kind, poster_file in rows:
            last_id = row.id
            if (row.id in cached and poster_file) or _blocked(row.id, now):
                continue
            picked.append((row, kind))
            if len(picked) >= _ART_BATCH:
                break
    return picked


@register_task(
    "backfill_cloud_artwork",
    title="网盘条目封面回填",
    title_key="settings.scheduledTasks.catalog.backfillCloudArtworkTitle",
    trigger_type=TriggerType.INTERVAL,
    interval_seconds=300,
    description=(
        "只在网盘上的视频，海报和视频一起放在网盘目录里（刮削插件写的 poster.jpg），"
        "宿主机上没有字节，详情页此前只能显示 TMDB 图或占位。这条任务在后台把封面取一次"
        "存进本地缓存，之后打开条目只读本地、不访问网盘。没有封面的条目不写任何标记"
        "（海报可能后补），只在内存里退避；受网盘账号的限速与每日预算约束。"
    ),
    description_key="settings.scheduledTasks.catalog.backfillCloudArtworkDescription",
)
async def backfill_cloud_artwork() -> None:
    """给「只在网盘上、还没有封面缓存」的本地条目取一次海报，取到的落进缓存目录。"""
    db = get_database()
    async with db.session() as session:
        picked = await _pending(session)
        if not picked:
            return
        accounts = {row.id: row for row in await DriveAccountRepository(session).list_all()}
        # 挑完就放掉这次读事务：下面每条都要等网盘，攥着一个只读快照去写库会撞
        # SQLITE_BUSY_SNAPSHOT（WAL 下别的写者一提交，这个快照就不能再升级成写）
        await session.commit()
        available = backends()
        round_ = _Round()
        attempted = stored = 0
        for row, kind in picked:
            if attempted >= _ART_BATCH:
                break
            if row.id is None:
                continue
            try:
                account_id = await _account_of(session, row)
                if account_id is None:
                    continue  # 没有已核验副本：本地有字节或副本已丢，不归这里管
                account = accounts.get(account_id)
                if account is not None:
                    _qps, budget, _slots = gateway.effective(
                        account, available.get(account.backend)
                    )
                    if gateway.usage_today(account.id) >= budget * gateway.BACKGROUND_SHARE:  # type: ignore[arg-type]
                        # 后台额度用完了：本轮到此为止，剩下的下一轮（预算按日归零）再来。
                        # 与 backfill_cloud_nfo、drive_probe_specs 同一个闸，不自造阈值
                        logger.info("网盘封面回填：今日后台额度已用完，本轮停在 %d 个", attempted)
                        break
                status = await _cache_one(
                    session,
                    row,
                    media_kind=kind,
                    round_=round_,
                    priority=gateway.Priority.BACKGROUND,
                )
                attempted += 1
                _settle(row.id, status)
                stored += status == "stored"
                # 海报墙只读 media_metadata.poster_file：把缓存镜像进库内资产，详情页与
                # 列表页看到的才是同一张
                if status in ("stored", "fresh"):
                    await publish_asset(session, row.media_item_id, row.id)  # type: ignore[arg-type]
                # 逐条结束事务（与 NFO 回填同一个理由）：别攥着读快照去等网盘，
                # 也别攥着 SQLite 写锁去读下一个条目
                await session.commit()
            except Exception:  # noqa: BLE001 -- 单条失败不整批停下
                await session.rollback()
                attempted += 1
                _remember(row.id, delays=_FAIL_BACKOFF_S)
                logger.exception("网盘封面回填失败：file_id=%s", row.id)
    if attempted:
        logger.info("网盘封面回填：本轮处理 %d 个条目，其中 %d 个写入了缓存", attempted, stored)


def _settle(file_id: int, status: Status) -> None:
    """一次尝试的结局：成功就清掉退避；没有封面按「可能后补」退避；取不到按失败退避。"""
    if status in ("stored", "fresh"):
        _art_failures.pop(file_id, None)
    elif status == "absent":
        _remember(file_id, delays=_ABSENT_BACKOFF_S)
    else:
        _remember(file_id, delays=_FAIL_BACKOFF_S)


async def _account_of(session, row: LibraryFile) -> int | None:  # noqa: ANN001
    """这一行的网盘账号（副本已核验才有）；没有返回 None。"""
    replica = await cloud_sidecar.replica_of(session, row)
    return None if replica is None else replica.account_id


# ---------------------------------------------------------------------- 手动刷新


async def refresh_item_poster(media_item_id: int) -> bool:
    """用户点了「刷新元数据」：云条目的封面当场取一次（``Priority.USER``）。

    与 ``reread_local_nfo`` 同一个口径——用户的一次明确动作，不排后台也不受后台额度
    闸约束；网盘上换了海报这一下就能看到。没有云行的条目（本地有字节）什么也不做。
    返回是否至少拿到了一张（缓存里的或这次取的）。
    """
    db = get_database()
    async with db.session() as session:
        item = await session.get(MediaItem, media_item_id)
        if item is None or item.source != MediaSource.LOCAL:
            return False
        rows = (
            (
                await session.execute(
                    select(LibraryFile)
                    .where(
                        LibraryFile.media_item_id == media_item_id,
                        LibraryFile.local_bytes.is_(False),  # type: ignore[attr-defined]
                        LibraryFile.state == FileState.IN_PLACE,
                        LibraryFile.ignored_at.is_(None),  # type: ignore[union-attr]
                    )
                    .order_by(LibraryFile.id)
                )
            )
            .scalars()
            .all()
        )
        if not rows:
            return False
        round_ = _Round()
        found = False
        for row in rows:
            status = await _cache_one(
                session,
                row,
                media_kind=item.kind,
                round_=round_,
                priority=gateway.Priority.USER,
            )
            if status in ("stored", "fresh"):
                found = True
                await publish_asset(session, media_item_id, row.id)  # type: ignore[arg-type]
            _settle(row.id, status)  # type: ignore[arg-type]
            await session.commit()
        return found
