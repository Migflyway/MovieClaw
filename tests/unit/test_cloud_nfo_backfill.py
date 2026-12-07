"""网盘条目的 NFO 回填（``library/nfo_backfill.backfill_cloud_nfo``）。

只有网盘上有字节的本地条目（纳管、上传后释放）此前只能拿文件名当标题：NFO 在网盘的
同一目录里，宿主的 ``Path(...).with_suffix(".nfo")`` 指的却是虚拟路径，永远读不到。

这里验证「形状照抄 ``backfill_nfo_absorption``」的那条回填：按 ``nfo_fingerprint IS NULL``
捞一批 → 去网盘取一次同名 NFO → 用已有的本地身份链路升级标题/档案 → 把指纹写进
``media_metadata``（``cloud:<remote_id>:<size>:<sha1>`` 或「查过、没有」的空串），
于是跑完自然停。网盘后端与 HTTP 响应都是假的。
"""

from __future__ import annotations

import httpx
import pytest
import pytest_asyncio
from sqlmodel import select

import movieclaw_api.services.library.nfo_backfill as backfill
from movieclaw_api.core.config import get_settings
from movieclaw_api.services.library import cloud_sidecar
from movieclaw_db.engine import dispose_db, get_database, init_db
from movieclaw_db.migrations import run_migrations
from movieclaw_db.models import (
    DriveAccount,
    FileSource,
    LibraryFile,
    MediaItem,
    MediaMetadata,
)
from movieclaw_db.models.library_cloud_folder import LibraryCloudFolder
from movieclaw_db.models.library_file_replica import LibraryFileReplica
from movieclaw_db.repositories.library_repo import LibraryRepository
from movieclaw_sdk import drives as dv

_NFO = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    "<movie><title>夜巡</title><year>2021</year><plot>网盘上的简介</plot></movie>"
).encode()

_DISPLAY = "影视/电影"
_FOLDER_DIR = "d-movies"


@pytest_asyncio.fixture
async def db(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'cloud-nfo.db'}")
    get_settings.cache_clear()
    init_db(get_settings().database_url, echo=False)
    await run_migrations()
    backfill.reset_cloud_failures()
    yield get_database()
    await dispose_db()
    get_settings.cache_clear()
    backfill.reset_cloud_failures()


@pytest.fixture
def drive(monkeypatch):
    """假网盘：``files`` 是本次「文件夹里有什么」，``bodies`` 是 remote_id → NFO 内容。"""

    class Fake:
        def __init__(self) -> None:
            self.files: list[dv.RemoteFile] = []
            self.bodies: dict[str, bytes] = {}
            self.listed = 0
            self.linked = 0
            self.fail_listing = False
            self.fail_link = False
            self.too_big: set[str] = set()

        def tree(self, *names: tuple[str, str, int]) -> None:
            self.files = [
                dv.RemoteFile(
                    remote_id=remote_id,
                    name=name.rsplit("/", 1)[-1],
                    size=size,
                    sha1=remote_id.upper().ljust(40, "0")[:40],
                    rel_path=name,
                )
                for remote_id, name, size in names
            ]

    fake = Fake()

    async def fake_call(account_id, method, *, priority, **args):
        assert method == "list_tree"
        fake.listed += 1
        if fake.fail_listing:
            raise dv.Transient("网盘忙")
        return dv.RemoteTree(files=tuple(fake.files))

    async def fake_link(account_id, remote_id, user_agent, *, priority):
        fake.linked += 1
        if fake.fail_link:
            raise dv.Transient("取链失败")
        return dv.DirectLink(url=f"http://drive.invalid/{remote_id}", expires_in=600)

    def handler(request: httpx.Request) -> httpx.Response:
        remote_id = request.url.path.lstrip("/")
        if remote_id in fake.too_big:
            return httpx.Response(200, headers={"content-length": "10485760"}, content=_NFO)
        body = fake.bodies.get(remote_id)
        return httpx.Response(404) if body is None else httpx.Response(200, content=body)

    def fake_client() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(cloud_sidecar.gateway, "call", fake_call)
    monkeypatch.setattr(cloud_sidecar.sources, "direct_link", fake_link)
    monkeypatch.setattr(cloud_sidecar, "_client", fake_client)
    return fake


# ---------------------------------------------------------------------- 组装数据


async def _library(db) -> tuple[int, int, int]:
    """一个「其他」库 + 一个网盘文件夹 + 网盘账号：返回 (库 id, 文件夹 id, 账号 id)。"""
    async with db.session() as session:
        account = DriveAccount(backend="fake", remote_user_id="u1", name="测试盘", credentials="{}")
        session.add(account)
        await session.commit()
        library = await LibraryRepository(session).create(
            name="其他", kind="video", source="local", root_paths=["/media/home"]
        )
        folder = LibraryCloudFolder(
            library_id=library.id,
            account_id=account.id,
            remote_dir_id=_FOLDER_DIR,
            display_path=_DISPLAY,
            local_dir=f"/media/home/.movieclaw-cloud/{account.id}/{_DISPLAY}",
        )
        session.add(folder)
        await session.commit()
        return library.id, folder.id, account.id


async def _cloud_row(
    db,
    library_id: int,
    folder_id: int,
    account_id: int,
    *,
    name: str = "片名/片.mkv",
    title: str = "片",
    remote_id: str = "f-video",
    fingerprint: str | None = None,
) -> int:
    """一个只在网盘上的视频条目（本地条目 + 台账行 ``local_bytes=False`` + 已核验副本）。"""
    async with db.session() as session:
        item = MediaItem(
            kind="video",
            source="local",
            external_id=f"1:path:{remote_id}",
            title=title,
            original_title=title,
            aliases=[],
        )
        session.add(item)
        await session.commit()
        session.add(MediaMetadata(media_item_id=item.id, nfo_fingerprint=fingerprint))
        row = LibraryFile(
            library_id=library_id,
            media_item_id=item.id,
            file_path=f"/media/home/.movieclaw-cloud/{account_id}/{_DISPLAY}/{name}",
            size_bytes=4_000,
            source=FileSource.SCANNED,
            local_bytes=False,
        )
        session.add(row)
        await session.commit()
        session.add(
            LibraryFileReplica(
                library_file_id=row.id,
                account_id=account_id,
                remote_id=remote_id,
                remote_path=f"{_DISPLAY}/{name}",
                origin="imported",
                state="verified",
                folder_id=folder_id,
                size_bytes=4_000,
            )
        )
        await session.commit()
        return row.id


async def _item(db, file_id: int) -> MediaItem:
    async with db.session() as session:
        row = await session.get(LibraryFile, file_id)
        item = await session.get(MediaItem, row.media_item_id)
        assert item is not None
        session.expunge(item)
        return item


async def _meta(db, file_id: int) -> MediaMetadata:
    async with db.session() as session:
        row = await session.get(LibraryFile, file_id)
        meta = (
            await session.execute(
                select(MediaMetadata).where(MediaMetadata.media_item_id == row.media_item_id)
            )
        ).scalar_one()
        session.expunge(meta)
        return meta


async def _counts(db) -> tuple[int, int, int]:
    async with db.session() as session:
        return (
            len((await session.execute(select(LibraryFile))).scalars().all()),
            len((await session.execute(select(MediaItem))).scalars().all()),
            len((await session.execute(select(MediaMetadata))).scalars().all()),
        )


# ---------------------------------------------------------------------- 捞取条件


async def test_only_unchecked_cloud_rows_of_local_video_items_are_picked(db, drive):
    """捞取条件：LOCAL + 视频 + 只在网盘上 + 从未查过 NFO。

    TMDB 条目（走另一条吸收回填）、本地有字节的行、已经查过的行、图片库的条目都不该被捞。
    """
    library_id, folder_id, account_id = await _library(db)
    wanted = await _cloud_row(db, library_id, folder_id, account_id, remote_id="f-wanted")
    done = await _cloud_row(
        db,
        library_id,
        folder_id,
        account_id,
        name="别的/x.mkv",
        title="x",
        remote_id="f-done",
        fingerprint="cloud:old:1:",
    )
    drive.tree(
        ("f-wanted", "片名/片.mkv", 4_000),
        ("f-wanted-nfo", "片名/片.nfo", 200),
        ("f-done", "别的/x.mkv", 4_000),
        ("f-done-nfo", "别的/x.nfo", 200),
    )
    drive.bodies = {"f-wanted-nfo": _NFO, "f-done-nfo": _NFO}

    await backfill.backfill_cloud_nfo()

    assert (await _item(db, wanted)).title == "夜巡"
    # 已经查过的行不会被碰：标题、指纹都保持原样
    assert (await _item(db, done)).title == "x"
    assert (await _meta(db, done)).nfo_fingerprint == "cloud:old:1:"


async def test_local_rows_with_bytes_are_not_touched(db, drive):
    """本地有字节的行不归这条回填管（它旁边那份 NFO 用本地读，扫描里已经做了）。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id, remote_id="f-local")
    async with db.session() as session:
        row = await session.get(LibraryFile, file_id)
        row.local_bytes = True
        session.add(row)
        await session.commit()
    drive.tree(("f-local", "片名/片.mkv", 4_000), ("f-local-nfo", "片名/片.nfo", 200))
    drive.bodies = {"f-local-nfo": _NFO}

    await backfill.backfill_cloud_nfo()

    assert (await _item(db, file_id)).title == "片"
    assert (await _meta(db, file_id)).nfo_fingerprint is None
    assert drive.listed == 0


# ---------------------------------------------------------------------- 升级与指纹


async def test_nfo_upgrades_title_and_records_cloud_fingerprint(db, drive):
    """取到 NFO：标题/年份/简介升级，身份来源记 NFO，指纹记下是哪一份网盘文件。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-nfo", "片名/片.nfo", 200))
    drive.bodies = {"f-nfo": _NFO}

    await backfill.backfill_cloud_nfo()

    item = await _item(db, file_id)
    assert (item.title, item.year) == ("夜巡", 2021)
    meta = await _meta(db, file_id)
    assert meta.overview == "网盘上的简介"
    assert meta.nfo_fingerprint == "cloud:f-nfo:200:F-NFO" + "0" * 35
    assert meta.nfo_name == "片.nfo"
    async with db.session() as session:
        row = await session.get(LibraryFile, file_id)
        assert row.identity_source == "nfo"


async def test_second_round_does_nothing(db, drive):
    """写过指纹之后这一行不再被捞：跑完自然停，不靠状态机。"""
    library_id, folder_id, account_id = await _library(db)
    await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-nfo", "片名/片.nfo", 200))
    drive.bodies = {"f-nfo": _NFO}
    await backfill.backfill_cloud_nfo()
    assert drive.listed == 1 and drive.linked == 1

    await backfill.backfill_cloud_nfo()
    assert drive.listed == 1 and drive.linked == 1  # 一次都没再问网盘


async def test_missing_nfo_is_remembered_and_leaves_no_rows(db, drive):
    """目录里没有同名 NFO：记「查过、没有」（空串），不建任何多余的行，下一轮不再列。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000))  # 没有 .nfo
    before = await _counts(db)

    await backfill.backfill_cloud_nfo()

    assert (await _meta(db, file_id)).nfo_fingerprint == ""
    assert (await _item(db, file_id)).title == "片"  # 失败软退化：仍是文件名标题
    assert await _counts(db) == before  # 没有垃圾行
    assert drive.linked == 0

    await backfill.backfill_cloud_nfo()
    assert drive.listed == 1  # 不再为它列目录


async def test_unparsable_nfo_is_treated_as_no_nfo(db, drive):
    """有文件但不是 XML：按「没有可用 NFO」记下，不再反复下载，也不改标题。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-nfo", "片名/片.nfo", 20))
    drive.bodies = {"f-nfo": b"not xml at all"}

    await backfill.backfill_cloud_nfo()

    assert (await _meta(db, file_id)).nfo_fingerprint == ""
    assert (await _item(db, file_id)).title == "片"


async def test_tmdb_items_are_left_to_the_other_backfill(db, drive):
    """TMDB 条目的 NFO 吸收走 backfill_nfo_absorption，这条任务不碰。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    async with db.session() as session:
        row = await session.get(LibraryFile, file_id)
        item = await session.get(MediaItem, row.media_item_id)
        item.source, item.kind = "tmdb", "movie"  # TMDB 电影：另一条回填管
        item.tmdb_id = 693134
        item.external_id = "tmdb:movie:693134"
        session.add(item)
        await session.commit()
    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-nfo", "片名/片.nfo", 200))
    drive.bodies = {"f-nfo": _NFO}

    await backfill.backfill_cloud_nfo()

    assert (await _meta(db, file_id)).nfo_fingerprint is None
    assert drive.listed == 0


# ---------------------------------------------------------------------- 失败退化


async def test_download_failure_keeps_fingerprint_null_and_backs_off(db, drive):
    """有 NFO 但没取到：**不写指纹**（不能把一次网络故障判成「没有 NFO」），并退避。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-nfo", "片名/片.nfo", 200))
    drive.bodies = {"f-nfo": _NFO}
    drive.fail_link = True

    await backfill.backfill_cloud_nfo()  # 不抛

    assert (await _meta(db, file_id)).nfo_fingerprint is None
    assert (await _item(db, file_id)).title == "片"
    listed = drive.listed

    await backfill.backfill_cloud_nfo()  # 退避期内不再试
    assert drive.listed == listed


async def test_listing_failure_does_not_conclude_anything(db, drive):
    """目录列不出来（插件不在、限流）：同样不写指纹，下一轮还能再试。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    drive.fail_listing = True

    await backfill.backfill_cloud_nfo()

    assert (await _meta(db, file_id)).nfo_fingerprint is None


async def test_oversized_nfo_is_skipped(db, drive):
    """超过上限的 NFO 不是 NFO：按取不到处理（不写指纹），不影响别的条目。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-nfo", "片名/片.nfo", 10_000_000))
    drive.bodies = {"f-nfo": _NFO}
    drive.too_big = {"f-nfo"}

    await backfill.backfill_cloud_nfo()

    assert (await _meta(db, file_id)).nfo_fingerprint is None
    assert (await _item(db, file_id)).title == "片"


async def test_one_listing_per_folder_serves_the_whole_round(db, drive):
    """同目录的多个条目共用一次列举：40 个文件不该列 40 次目录。"""
    library_id, folder_id, account_id = await _library(db)
    pairs = [
        ("f-a", "一/a.mkv", "a.nfo", "<movie><title>甲</title></movie>".encode()),
        ("f-b", "一/b.mkv", "b.nfo", "<movie><title>乙</title></movie>".encode()),
        ("f-c", "一/c.mkv", "c.nfo", "<movie><title>丙</title></movie>".encode()),
    ]
    for video_id, path, _nfo_name, _body in pairs:
        await _cloud_row(db, library_id, folder_id, account_id, name=path, remote_id=video_id)
    drive.tree(
        *[(video_id, path, 4_000) for video_id, path, _n, _b in pairs],
        *[
            (f"{video_id}-nfo", path.rsplit("/", 1)[0] + "/" + nfo_name, 100)
            for video_id, path, nfo_name, _b in pairs
        ],
    )
    drive.bodies = {f"{video_id}-nfo": body for video_id, _p, _n, body in pairs}

    await backfill.backfill_cloud_nfo()

    assert drive.listed == 1
    async with db.session() as session:
        titles = sorted(
            (await session.execute(select(MediaItem))).scalars().all(), key=lambda i: i.title
        )
    assert [i.title for i in titles] == ["丙", "乙", "甲"]


# ---------------------------------------------------------------------- 手动刷新


async def test_manual_refresh_rereads_the_cloud_nfo(db, drive):
    """「刷新元数据」对云条目也要生效：用户在网盘上改了 NFO，点一次就重读一遍。"""
    from movieclaw_api.services import media_scrape

    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-nfo", "片名/片.nfo", 200))
    drive.bodies = {"f-nfo": _NFO}
    await backfill.backfill_cloud_nfo()
    item = await _item(db, file_id)
    assert item.title == "夜巡"

    drive.files = [
        dv.RemoteFile(
            remote_id="f-nfo",
            name="片.nfo",
            size=260,
            sha1="NEW".ljust(40, "0"),
            rel_path="片名/片.nfo",
        )
    ]
    drive.bodies = {
        "f-nfo": "<movie><title>夜巡（导演剪辑版）</title><year>2022</year></movie>".encode()
    }
    assert await media_scrape.reread_local_nfo(item.id)

    refreshed = await _item(db, file_id)
    assert (refreshed.title, refreshed.year) == ("夜巡（导演剪辑版）", 2022)
