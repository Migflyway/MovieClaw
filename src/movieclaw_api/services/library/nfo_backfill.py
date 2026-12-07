"""存量条目的 NFO 吸收回填（docs/design/metadata.md 第 5 节）。

NFO 改为「刮削时吸收进库内档案、读路径只读库」之后，**升级前就入库的条目**
档案里没有那次吸收——如果不管，用 TMM 精心刮过的用户升级完会发现详情页的
简介/评分/演职员从自己的 NFO 换成了 TMDB 那份。这不可接受，所以有这个回填。

判据是 ``media_metadata.nfo_fingerprint IS NULL``（从未吸收过）。吸收完写上
指纹（没有 NFO 的写空串），于是**跑完自然停**，也天然可中断可重入——中途
停了下次接着跑，不靠状态机记录跑到哪。

纯本地读盘、零 TMDB 请求：只读条目目录已有的 NFO，不重刮、不重下图。
每轮一小批、5 分钟一轮，不跟用户正在等的刮削抢线程池。

同一个文件里还有 ``backfill_cloud_nfo``：**只在网盘上**的本地条目（纳管、上传后释放了
本地）没有本地 NFO 可读，按同样的判据去网盘取一次同名 NFO（见 ``library/cloud_sidecar``），
吸收进库内档案。两条任务都靠 ``nfo_fingerprint`` 判「查过没有」，按 ``source`` 天然不重叠。
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

from sqlmodel import select

from movieclaw_db.engine import get_database
from movieclaw_db.models import (
    FileState,
    LibraryFile,
    MediaItem,
    MediaMetadata,
    MediaSource,
    utcnow,
)
from movieclaw_db.models.scheduled_task import TriggerType
from movieclaw_db.repositories.drive_account_repo import DriveAccountRepository
from movieclaw_media.models import MediaKind
from movieclaw_scheduler.registry import register_task

logger = logging.getLogger("movieclaw_api.nfo_backfill")

#: 每轮吸收几个条目。读盘是线程池里的阻塞操作，一批别太大——
#: 回填是升级后的一次性补课，慢几分钟没人会察觉
_BATCH = 40


@register_task(
    "backfill_nfo_absorption",
    title="本地 NFO 吸收回填",
    title_key="settings.scheduledTasks.catalog.backfillNfoAbsorptionTitle",
    trigger_type=TriggerType.INTERVAL,
    interval_seconds=300,
    description=(
        "把升级前入库条目的本地 NFO（简介/评分/片长/类型/演职员）读进库内档案。"
        "此前这些字段是每次打开详情页时现读 NFO 得到的，现在改为入库时读一次、"
        "之后只读库。纯本地读盘，不联网、不重下图；全部补完后本任务自动空转。"
    ),
    description_key="settings.scheduledTasks.catalog.backfillNfoAbsorptionDescription",
)
async def backfill_nfo_absorption() -> None:
    from movieclaw_api.services.media_scrape import absorb_local_nfo

    db = get_database()
    async with db.session() as session:
        item_ids = list(
            (
                await session.execute(
                    select(MediaItem.id)
                    .join(MediaMetadata, MediaMetadata.media_item_id == MediaItem.id)
                    .where(
                        MediaItem.source == MediaSource.TMDB,
                        MediaMetadata.nfo_fingerprint.is_(None),  # type: ignore[union-attr]
                    )
                    .order_by(MediaItem.id)
                    .limit(_BATCH)
                )
            )
            .scalars()
            .all()
        )
        if not item_ids:
            return
        absorbed = 0
        for item_id in item_ids:
            try:
                if await absorb_local_nfo(session, item_id):
                    absorbed += 1
                # 逐条提交：吸收末尾的 flush 会拿下 SQLite 写锁，攥着它去读下一个
                # 条目的 NFO（媒体盘读盘，可能好几秒）会让并发的扫描入账报
                # "database is locked"（issue #530）
                await session.commit()
            except Exception:  # noqa: BLE001 -- 单条目失败不断整批
                await session.rollback()
                logger.exception("NFO 吸收回填失败：media_item_id=%s", item_id)
    logger.info("NFO 吸收回填：本轮处理 %d 个条目，其中 %d 个读到了 NFO", len(item_ids), absorbed)


#: 网盘条目回填每轮处理几个。与上面同一个量级：NFO 只有几十 KB，但要走网盘直链
#: （默认每秒一次请求），同一个文件夹一轮只列一次，条目本身不额外花调用
_CLOUD_BATCH = 40

#: 单条连续失败后的退避（秒）：第 1、2、3 次及以后封顶。网盘抖一下不该让每条都每
#: 5 分钟重下一次；「查过了」这种**事实**另走指纹落库，不靠这张表
_CLOUD_BACKOFF_S = (3600.0, 6 * 3600.0, 24 * 3600.0, 3 * 24 * 3600.0)

#: file_id → (连续失败次数, 下次可再试的 monotonic 时刻)。进程内存，重启清零
_cloud_failures: dict[int, tuple[int, float]] = {}


def _blocked(file_id: int, now: float) -> bool:
    item = _cloud_failures.get(file_id)
    return item is not None and item[1] > now


def reset_cloud_failures() -> None:
    """丢掉退避记录（测试换库时用）。"""
    _cloud_failures.clear()


@register_task(
    "backfill_cloud_nfo",
    title="网盘条目 NFO 回填",
    title_key="settings.scheduledTasks.catalog.backfillCloudNfoTitle",
    trigger_type=TriggerType.INTERVAL,
    interval_seconds=300,
    description=(
        "把只在网盘上的视频旁边的 NFO 吸收进库内档案：此前这类条目只能拿文件名当标题，"
        "网盘上写好的刮削结果（标题、简介、年份）白写了。每条只取一次，取到就把指纹记进"
        "台账、不再下载；没有 NFO 的记成「查过、没有」，不会反复来。受网盘账号的限速"
        "与每日预算约束，跑完自然停。"
    ),
    description_key="settings.scheduledTasks.catalog.backfillCloudNfoDescription",
)
async def backfill_cloud_nfo() -> None:
    """给「只在网盘上、还没查过 NFO」的本地条目读一次 NFO，读到的用它升级标题与档案。

    判据与上面那份同构：``media_metadata.nfo_fingerprint IS NULL``（从未查过）。查完写
    ``NO_NFO``（网盘目录里确实没有同名 NFO）或 ``cloud:<remote_id>:<size>:<sha1>``，
    于是**跑完自然停**、中断可重入，不靠状态机记跑到哪。

    只处理本地身份（``MediaSource.LOCAL``）的视频条目：TMDB 条目的 NFO 吸收走
    ``backfill_nfo_absorption``，两条判据按 ``source`` 天然不重叠。
    """
    db = get_database()
    async with db.session() as session:
        rows = (
            (
                await session.execute(
                    select(LibraryFile)
                    .join(MediaItem, MediaItem.id == LibraryFile.media_item_id)  # type: ignore[arg-type]
                    .join(
                        MediaMetadata,
                        MediaMetadata.media_item_id == MediaItem.id,  # type: ignore[arg-type]
                    )
                    .where(
                        MediaItem.source == MediaSource.LOCAL,
                        MediaItem.kind == MediaKind.VIDEO.value,
                        LibraryFile.local_bytes.is_(False),  # type: ignore[attr-defined]
                        LibraryFile.state == FileState.IN_PLACE,
                        LibraryFile.ignored_at.is_(None),  # type: ignore[union-attr]
                        MediaMetadata.nfo_fingerprint.is_(None),  # type: ignore[union-attr]
                    )
                    .order_by(MediaItem.id, LibraryFile.id)
                    # 多取一些：被退避挡住的条目仍占着「指纹为空」的位置，不能让它把
                    # 后面的条目一直挡在窗口之外
                    .limit(_CLOUD_BATCH * 3)
                )
            )
            .scalars()
            .all()
        )
        accounts = {row.id: row for row in await DriveAccountRepository(session).list_all()}
    if not rows:
        return

    from movieclaw_api.services.drives import gateway
    from movieclaw_api.services.drives.registry import backends
    from movieclaw_api.services.library.cloud_sidecar import ListingCache, read

    available = backends()
    cache = ListingCache()
    attempted = upgraded = 0
    for row in rows:
        if attempted >= _CLOUD_BATCH:
            break
        if row.id is None or _blocked(row.id, time.monotonic()):
            continue
        try:
            account_id = await _account_of(session, row)
            if account_id is None:
                continue  # 没有已核验副本：本地有字节或副本已丢，不归这里管
            account = accounts.get(account_id)
            if account is not None:
                _qps, budget, _slots = gateway.effective(account, available.get(account.backend))
                if gateway.usage_today(account.id) >= budget * gateway.BACKGROUND_SHARE:  # type: ignore[arg-type]
                    # 后台额度用完了：本轮到此为止，剩下的下一轮（预算按日归零）再来。
                    # 与 drive_probe_specs 同一个闸，不自造并发/阈值
                    logger.info("网盘 NFO 回填：今日后台额度已用完，本轮停在 %d 个", attempted)
                    break
            outcome = await read(session, row, cache)
            attempted += 1
            if await _absorb(session, row, outcome):
                upgraded += 1
            await session.commit()
        except Exception:  # noqa: BLE001 -- 单条失败不整批停下
            await session.rollback()
            if row.id is not None:
                _remember_failure(row.id)
            logger.exception("网盘 NFO 回填失败：file_id=%s", row.id)
    if attempted:
        logger.info("网盘 NFO 回填：本轮处理 %d 个条目，其中 %d 个读到了 NFO", attempted, upgraded)


async def _account_of(session, row) -> int | None:  # noqa: ANN001
    """这一行的网盘账号（副本已核验才有）；没有返回 None。"""
    from movieclaw_api.services.library.cloud_sidecar import replica_of

    replica = await replica_of(session, row)
    return None if replica is None else replica.account_id


def _remember_failure(file_id: int) -> None:
    failures = _cloud_failures.get(file_id, (0, 0.0))[0] + 1
    delay = _CLOUD_BACKOFF_S[min(failures, len(_CLOUD_BACKOFF_S)) - 1]
    _cloud_failures[file_id] = (failures, time.monotonic() + delay)


async def _absorb(session, row, outcome) -> bool:  # noqa: ANN001
    """把一次取回的结果落到台账与档案上。返回是否真的用 NFO 升级了标题。

    四种结局分开处理（见 ``cloud_sidecar.Lookup``）：列不出来、取不到都只记退避，
    **绝不写指纹**——否则一次网盘故障就把这些条目永久判成「没有 NFO」。
    """
    from movieclaw_api.services.library.local_identity import build_local_identity
    from movieclaw_api.services.library.nfo_absorb import NO_NFO
    from movieclaw_api.services.media_discover import get_tmdb_client
    from movieclaw_api.services.media_library import MediaLibraryService
    from movieclaw_api.services.media_scrape import apply_local_identity
    from movieclaw_db.models.library_file import IdentitySource
    from movieclaw_media.models import MediaKind

    if not outcome.listed or (outcome.remote is not None and outcome.data is None):
        _remember_failure(row.id)  # type: ignore[arg-type]
        return False
    if outcome.remote is None or outcome.nfo is None:
        # 目录里确实没有同名 NFO，或文件在但解析不出内容：记「查过、没有」，不再来
        await _record_probe(session, row.media_item_id, NO_NFO, None)
        return False

    assert row.media_item_id is not None
    item = await session.get(MediaItem, row.media_item_id)
    if item is None:
        return False
    file = Path(row.file_path)
    identity = await asyncio.to_thread(
        build_local_identity,
        library_id=row.library_id,
        kind=MediaKind.VIDEO,
        root=file.parent,
        file=file,
        spec=None,
        is_disc=False,
        scraped=False,
        nfo=outcome.nfo,
    )
    # 认回**原来那条**条目：云行的虚拟路径被重建过（库根改过、文件夹改名）时，
    # 按路径重算的锚可能对不上，照它的结果建档只会多出一张卡。身份锚以条目上那份为准
    identity.external_id = item.external_id
    # 标题升级走既有那条（``ensure_local_item`` → ``_refresh_local``：NFO 的标题/年份
    # 压过文件名推断），不另写一套判断
    service = MediaLibraryService(session, get_tmdb_client())
    item = await service.ensure_local_item(MediaKind.VIDEO, identity, library_id=row.library_id)
    # 标题恰好与文件名相同时 ``_refresh_local`` 不会写档案：NFO 的简介/演职员仍然要吸收，
    # 与「刷新元数据」的重读同一个落点（apply_local_identity 只覆盖 NFO 有值的字段）
    await apply_local_identity(session, item, identity)
    if identity.from_nfo:
        row.identity_source = IdentitySource.NFO
        row.updated_at = utcnow()
        session.add(row)
    await _record_probe(session, item.id, outcome.fingerprint or NO_NFO, outcome.nfo.nfo_name)
    _cloud_failures.pop(row.id, None)  # type: ignore[arg-type]
    if identity.from_nfo:
        logger.info("网盘条目的标题已按 NFO 升级：《%s》← %s", item.title, outcome.nfo.nfo_name)
    return identity.from_nfo


async def _record_probe(
    session,  # noqa: ANN001
    media_item_id: int | None,
    fingerprint: str,
    nfo_name: str | None,
) -> None:
    """把「查过了、是哪一份」记进 ``media_metadata``（本地条目没有别的台账可放）。"""
    if media_item_id is None:
        return
    meta = (
        await session.execute(
            select(MediaMetadata).where(MediaMetadata.media_item_id == media_item_id)
        )
    ).scalar_one_or_none()
    if meta is None:
        return
    meta.nfo_fingerprint = fingerprint
    meta.nfo_name = nfo_name
    meta.updated_at = utcnow()
    session.add(meta)
