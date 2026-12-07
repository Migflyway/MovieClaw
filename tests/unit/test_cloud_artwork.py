"""网盘条目的封面缓存（``library/cloud_artwork``）。

只有网盘上有字节的条目，海报和视频一起躺在网盘目录里（av-subscribe 写在同名 NFO
旁边的 ``poster.jpg``）。详情页不能等网盘：``library/items.local_item_artwork``
是同步调用，请求链路上只允读缓存目录。

这里验证三块：

- 后台回填 ``backfill_cloud_artwork``：按台账行的副本找到同目录的封面、取一次、
  落进 ``data/cache/cloud-artwork/{file_id}.<ext>``，旁边记 ``remote_id:size:sha1``
  指纹；没有封面什么都不写（只在内存里退避），取不到也不写；
- 请求链路 ``local_item_artwork``：命中缓存直接返回文件，未命中立刻返回空，
  全程不碰网盘；
- 库内资产：取到的封面镜像进 ``media_metadata.poster_file``，海报墙才看得到。

网盘后端与 HTTP 响应都是假的。
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import pytest_asyncio
from sqlmodel import select

import movieclaw_api.services.library.cloud_artwork as cloud_artwork
from movieclaw_api.core.config import get_settings
from movieclaw_api.services.library import cloud_sidecar
from movieclaw_api.services.library.items import local_item_artwork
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


def _jpeg(color: tuple[int, int, int], size: tuple[int, int] = (300, 450)) -> bytes:
    """真的能解开的 JPEG（写进库内资产那一步要过 Pillow）。"""
    from io import BytesIO

    from PIL import Image

    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, "JPEG", quality=80)
    return buffer.getvalue()


_POSTER = _jpeg((20, 40, 60))
_POSTER_V2 = _jpeg((60, 40, 20), (320, 480))

_DISPLAY = "影视/电影"
_FOLDER_DIR = "d-movies"
_ROOT = "/media/home"


@pytest_asyncio.fixture
async def db(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'cloud-art.db'}")
    monkeypatch.setenv("MOVIECLAW_CLOUD_ARTWORK_DIR", str(tmp_path / "cloud-artwork"))
    monkeypatch.setenv("MOVIECLAW_METADATA_DIR", str(tmp_path / "metadata"))
    get_settings.cache_clear()
    init_db(get_settings().database_url, echo=False)
    await run_migrations()
    cloud_artwork.reset_art_failures()
    yield get_database()
    await dispose_db()
    get_settings.cache_clear()
    cloud_artwork.reset_art_failures()


@pytest.fixture
def drive(monkeypatch):
    """假网盘：``files`` 是本次「文件夹里有什么」，``bodies`` 是 remote_id → 海报字节。"""

    class Fake:
        def __init__(self) -> None:
            self.files: list[dv.RemoteFile] = []
            self.bodies: dict[str, bytes] = {}
            self.listed = 0
            self.linked = 0
            self.fail_listing = False
            self.fail_link = False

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
        body = fake.bodies.get(remote_id)
        return httpx.Response(404) if body is None else httpx.Response(200, content=body)

    def fake_client() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(cloud_sidecar.gateway, "call", fake_call)
    monkeypatch.setattr(cloud_sidecar.sources, "direct_link", fake_link)
    monkeypatch.setattr(cloud_sidecar, "_client", fake_client)
    return fake


# ---------------------------------------------------------------------- 组装数据


async def _library(db, *, backend: str = "fake") -> tuple[int, int, int]:
    async with db.session() as session:
        account = DriveAccount(
            backend=backend, remote_user_id="u1", name="测试盘", credentials="{}"
        )
        session.add(account)
        await session.commit()
        library = await LibraryRepository(session).create(
            name="其他", kind="video", source="local", root_paths=[_ROOT]
        )
        folder = LibraryCloudFolder(
            library_id=library.id,
            account_id=account.id,
            remote_dir_id=_FOLDER_DIR,
            display_path=_DISPLAY,
            local_dir=f"{_ROOT}/.movieclaw-cloud/{account.id}/{_DISPLAY}",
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
    kind: str = "video",
) -> int:
    """一个只在网盘上的条目（本地条目 + 台账行 ``local_bytes=False`` + 已核验副本）。"""
    async with db.session() as session:
        item = MediaItem(
            kind=kind,
            source="local",
            external_id=f"1:path:{remote_id}",
            title=title,
            original_title=title,
            aliases=[],
        )
        session.add(item)
        await session.commit()
        session.add(MediaMetadata(media_item_id=item.id))
        row = LibraryFile(
            library_id=library_id,
            media_item_id=item.id,
            file_path=f"{_ROOT}/.movieclaw-cloud/{account_id}/{_DISPLAY}/{name}",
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


async def _row(db, file_id: int) -> LibraryFile:
    async with db.session() as session:
        row = await session.get(LibraryFile, file_id)
        assert row is not None
        session.expunge(row)
        return row


def _artwork(row: LibraryFile, *, kind: str = "poster", media_kind: str = "video"):
    return local_item_artwork([Path(_ROOT)], [row], kind, media_kind=media_kind)


# ---------------------------------------------------------------------- 请求链路


async def test_request_path_returns_nothing_when_cache_is_empty(db, drive, monkeypatch):
    """没有缓存立刻返回空：详情页不许在请求链路上联网（这里连网关都不该到达）。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)

    async def forbidden(*args, **kwargs):  # pragma: no cover - 到了就是失败
        raise AssertionError("请求链路不该访问网盘")

    monkeypatch.setattr(cloud_sidecar.gateway, "call", forbidden)
    monkeypatch.setattr(cloud_sidecar.sources, "direct_link", forbidden)

    assert _artwork(await _row(db, file_id)) is None
    assert drive.listed == 0 and drive.linked == 0


async def test_cached_poster_is_served_without_any_drive_call(db, drive, monkeypatch):
    """后台写好缓存后，请求链路直接拿到文件，不再列目录、不再取直链。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-poster", "片名/poster.jpg", len(_POSTER)))
    drive.bodies = {"f-poster": _POSTER}
    await cloud_artwork.backfill_cloud_artwork()

    async def forbidden(*args, **kwargs):  # pragma: no cover - 到了就是失败
        raise AssertionError("命中缓存后不该访问网盘")

    monkeypatch.setattr(cloud_sidecar.gateway, "call", forbidden)
    monkeypatch.setattr(cloud_sidecar.sources, "direct_link", forbidden)

    art = _artwork(await _row(db, file_id))
    assert art is not None
    assert art.read_bytes() == _POSTER


async def test_local_rows_are_never_served_from_the_cloud_cache(db, drive):
    """本地有字节的行走条目目录（真相源），缓存里就算有同 id 的图也不认。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-poster", "片名/poster.jpg", len(_POSTER)))
    drive.bodies = {"f-poster": _POSTER}
    await cloud_artwork.backfill_cloud_artwork()

    async with db.session() as session:
        row = await session.get(LibraryFile, file_id)
        row.local_bytes = True
        session.add(row)
        await session.commit()
    assert _artwork(await _row(db, file_id)) is None


# ---------------------------------------------------------------------- 后台回填


async def test_backfill_stores_the_poster_next_to_the_video(db, drive):
    """av-subscribe 的目录：``<番号>/`` 里视频、NFO、poster.jpg，取一次落进缓存。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-poster", "片名/poster.jpg", len(_POSTER)))
    drive.bodies = {"f-poster": _POSTER}

    await cloud_artwork.backfill_cloud_artwork()

    path = cloud_artwork.cache_dir() / f"{file_id}.jpg"
    assert path.read_bytes() == _POSTER
    cached = cloud_artwork.read(file_id)
    assert cached is not None
    assert cached.fingerprint == f"f-poster:{len(_POSTER)}:" + "F-POSTER".ljust(40, "0")[:40]

    await cloud_artwork.backfill_cloud_artwork()  # 已缓存：一个字都不再问网盘
    assert drive.listed == 1 and drive.linked == 1


async def test_backfill_publishes_the_library_asset_for_the_poster_wall(db, drive):
    """海报墙只读 media_metadata.poster_file：取到封面要顺手镜像进库内图片资产。"""
    from movieclaw_api.core.config import get_settings
    from movieclaw_api.services.library.items import poster_facts_many

    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-poster", "片名/poster.jpg", len(_POSTER)))
    drive.bodies = {"f-poster": _POSTER}

    await cloud_artwork.backfill_cloud_artwork()

    row = await _row(db, file_id)
    assert row.media_item_id is not None
    asset = Path(get_settings().metadata_dir) / "images" / f"{row.media_item_id}" / "poster.jpg"
    assert asset.is_file()
    async with db.session() as session:
        facts = await poster_facts_many(session, [row.media_item_id])
    assert facts[row.media_item_id].url == (
        f"/images/assets/{row.media_item_id}/poster.jpg?v={int(asset.stat().st_mtime)}"
    )
    async with db.session() as session:
        meta = (
            await session.execute(
                select(MediaMetadata).where(MediaMetadata.media_item_id == row.media_item_id)
            )
        ).scalar_one()
        assert meta.poster_file == f"{row.media_item_id}/poster.jpg"
        assert meta.poster_width == 300 and meta.poster_height == 450


async def test_detail_bundle_sees_the_cached_poster_as_local_artwork(db, drive):
    """详情页装配（build_item_detail）把缓存的封面当成「有本地海报」，URL 才带版本戳。"""
    from movieclaw_api.services.library.items import build_item_detail
    from movieclaw_db.models import Library

    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-poster", "片名/poster.jpg", len(_POSTER)))
    drive.bodies = {"f-poster": _POSTER}
    await cloud_artwork.backfill_cloud_artwork()

    async with db.session() as session:
        row = await session.get(LibraryFile, file_id)
        item = await session.get(MediaItem, row.media_item_id)
        library = await session.get(Library, library_id)
        bundle = await build_item_detail(session, library, item, [row])

    assert bundle.has_local_poster is True
    assert bundle.local_poster_version > 0


async def test_selected_poster_is_never_overwritten_by_the_backfill(db, drive):
    """用户选过海报（poster_locked / 指向别的资产）：封面回填不洗掉他的选择。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    row = await _row(db, file_id)
    async with db.session() as session:
        meta = (
            await session.execute(
                select(MediaMetadata).where(MediaMetadata.media_item_id == row.media_item_id)
            )
        ).scalar_one()
        meta.poster_file = "9999/poster.jpg"
        meta.poster_locked = True
        session.add(meta)
        await session.commit()
    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-poster", "片名/poster.jpg", len(_POSTER)))
    drive.bodies = {"f-poster": _POSTER}

    await cloud_artwork.backfill_cloud_artwork()

    assert cloud_artwork.read(file_id) is not None  # 缓存照取
    async with db.session() as session:
        meta = (
            await session.execute(
                select(MediaMetadata).where(MediaMetadata.media_item_id == row.media_item_id)
            )
        ).scalar_one()
        assert meta.poster_file == "9999/poster.jpg"


async def test_cached_but_unpublished_item_is_revisited_without_downloading_again(db, drive):
    """缓存写成功、资产没写（上次进程中途退出）：下一轮补资产，不重下字节。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-poster", "片名/poster.jpg", len(_POSTER)))
    drive.bodies = {"f-poster": _POSTER}
    remote = cloud_sidecar.RemoteNfo(
        account_id=account_id,
        remote_id="f-poster",
        name="poster.jpg",
        size=len(_POSTER),
        sha1="F-POSTER".ljust(40, "0"),
    )
    cloud_artwork.store(file_id, "poster.jpg", _POSTER, remote)

    await cloud_artwork.backfill_cloud_artwork()

    assert drive.linked == 0  # 指纹没变：不重下
    row = await _row(db, file_id)
    async with db.session() as session:
        meta = (
            await session.execute(
                select(MediaMetadata).where(MediaMetadata.media_item_id == row.media_item_id)
            )
        ).scalar_one()
        assert meta.poster_file == f"{row.media_item_id}/poster.jpg"


async def test_own_sidecar_name_is_accepted_and_keeps_its_extension(db, drive):
    """``<主干>-poster.png`` 这类文件自己的 sidecar 也认，缓存保留真实扩展名。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-poster", "片名/片-poster.png", 2_000))
    drive.bodies = {"f-poster": b"\x89PNG" + _POSTER[:1_000]}

    await cloud_artwork.backfill_cloud_artwork()

    assert (cloud_artwork.cache_dir() / f"{file_id}.png").is_file()
    assert cloud_artwork.read(file_id) is not None


async def test_folder_jpg_is_accepted_in_a_dir_owned_by_the_item(db, drive):
    """目录级 ``folder.jpg``（有的刮削器这么写）在单条目目录里也认。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-poster", "片名/folder.jpg", 1_000))
    drive.bodies = {"f-poster": _POSTER[:1_000]}

    await cloud_artwork.backfill_cloud_artwork()

    assert (cloud_artwork.cache_dir() / f"{file_id}.jpg").is_file()


async def test_dir_poster_is_rejected_when_another_item_lives_there(db, drive):
    """混放目录里的 poster.jpg 是目录自己的图：不串给里面任何一个条目。"""
    library_id, folder_id, account_id = await _library(db)
    first = await _cloud_row(
        db, library_id, folder_id, account_id, name="合辑/a.mkv", remote_id="f-a"
    )
    second = await _cloud_row(
        db, library_id, folder_id, account_id, name="合辑/b.mkv", title="b", remote_id="f-b"
    )
    drive.tree(
        ("f-a", "合辑/a.mkv", 4_000),
        ("f-b", "合辑/b.mkv", 4_000),
        ("f-poster", "合辑/poster.jpg", 1_000),
    )
    drive.bodies = {"f-poster": _POSTER[:1_000]}

    await cloud_artwork.backfill_cloud_artwork()

    assert cloud_artwork.cached_ids() == set()
    assert drive.linked == 0
    assert _artwork(await _row(db, first)) is None
    assert _artwork(await _row(db, second)) is None


async def test_tv_items_ignore_per_episode_sidecars(db, drive):
    """剧集海报不认分集 sidecar（与本地同一口径），只认目录级图。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(
        db, library_id, folder_id, account_id, name="剧/S01E01.mkv", title="剧", kind="tv"
    )
    drive.tree(
        ("f-video", "剧/S01E01.mkv", 4_000),
        ("f-episode", "剧/S01E01-poster.jpg", 1_000),
    )
    drive.bodies = {"f-episode": _POSTER[:1_000]}

    await cloud_artwork.backfill_cloud_artwork()
    assert cloud_artwork.cached_ids() == set()

    drive.tree(
        ("f-video", "剧/S01E01.mkv", 4_000),
        ("f-show", "剧/poster.jpg", 1_000),
    )
    drive.bodies = {"f-show": _POSTER[:1_000]}
    cloud_artwork.reset_art_failures()
    await cloud_artwork.backfill_cloud_artwork()
    assert (cloud_artwork.cache_dir() / f"{file_id}.jpg").is_file()


# ---------------------------------------------------------------------- 新鲜度


async def test_two_items_in_one_round_each_get_their_own_poster(db, drive):
    """一轮处理多条（逐条提交、共享一次列举）：各拿各目录里的图，互不串。"""
    library_id, folder_id, account_id = await _library(db)
    first = await _cloud_row(
        db, library_id, folder_id, account_id, name="甲/a.mkv", remote_id="f-a"
    )
    second = await _cloud_row(
        db, library_id, folder_id, account_id, name="乙/b.mkv", title="b", remote_id="f-b"
    )
    drive.tree(
        ("f-a", "甲/a.mkv", 4_000),
        ("f-a-poster", "甲/poster.jpg", len(_POSTER)),
        ("f-b", "乙/b.mkv", 4_000),
        ("f-b-poster", "乙/poster.jpg", len(_POSTER_V2)),
    )
    drive.bodies = {"f-a-poster": _POSTER, "f-b-poster": _POSTER_V2}

    await cloud_artwork.backfill_cloud_artwork()

    assert drive.listed == 1  # 同一个挂载目录只列一次
    assert (cloud_artwork.cache_dir() / f"{first}.jpg").read_bytes() == _POSTER
    assert (cloud_artwork.cache_dir() / f"{second}.jpg").read_bytes() == _POSTER_V2
    assert drive.linked == 2


async def test_changed_fingerprint_overwrites_the_cache(db, drive):
    """网盘上换了海报（大小/哈希变了）：用户刷新时重取并原地覆盖。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-poster", "片名/poster.jpg", len(_POSTER)))
    drive.bodies = {"f-poster": _POSTER}
    await cloud_artwork.backfill_cloud_artwork()
    assert (cloud_artwork.cache_dir() / f"{file_id}.jpg").read_bytes() == _POSTER

    drive.files = [
        dv.RemoteFile(
            remote_id="f-video",
            name="片.mkv",
            size=4_000,
            sha1="F-VIDEO".ljust(40, "0"),
            rel_path="片名/片.mkv",
        ),
        dv.RemoteFile(
            remote_id="f-poster",
            name="poster.jpg",
            size=len(_POSTER_V2),
            sha1="V2".ljust(40, "0"),
            rel_path="片名/poster.jpg",
        ),
    ]
    drive.bodies = {"f-poster": _POSTER_V2}
    item_id = (await _row(db, file_id)).media_item_id
    assert item_id is not None
    assert await cloud_artwork.refresh_item_poster(item_id)

    assert (cloud_artwork.cache_dir() / f"{file_id}.jpg").read_bytes() == _POSTER_V2
    assert drive.linked == 2


async def test_unchanged_fingerprint_skips_the_download(db, drive):
    """指纹没变就不重下：用户刷新不为一模一样的图多花一次网盘流量。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-poster", "片名/poster.jpg", len(_POSTER)))
    drive.bodies = {"f-poster": _POSTER}
    await cloud_artwork.backfill_cloud_artwork()

    item_id = (await _row(db, file_id)).media_item_id
    assert item_id is not None
    assert await cloud_artwork.refresh_item_poster(item_id)
    assert drive.linked == 1  # 只下过第一次


# ---------------------------------------------------------------------- 失败与退避


async def test_missing_poster_writes_nothing_and_backs_off(db, drive):
    """目录里没有封面：什么都不写（海报可能后补），只在内存里退避，不每轮重列。"""
    library_id, folder_id, account_id = await _library(db)
    await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000))

    await cloud_artwork.backfill_cloud_artwork()

    assert cloud_artwork.cached_ids() == set()
    cache = cloud_artwork.cache_dir()
    assert not cache.is_dir() or not list(cache.glob("*.jpg"))
    assert drive.linked == 0
    listed = drive.listed

    await cloud_artwork.backfill_cloud_artwork()  # 退避期内不再去列
    assert drive.listed == listed


async def test_listing_failure_backs_off_without_concluding_anything(db, drive):
    """目录列不出来（插件不在、限流）：不写任何标记，退避后再试。"""
    library_id, folder_id, account_id = await _library(db)
    await _cloud_row(db, library_id, folder_id, account_id)
    drive.fail_listing = True

    await cloud_artwork.backfill_cloud_artwork()

    assert cloud_artwork.cached_ids() == set()
    listed = drive.listed
    await cloud_artwork.backfill_cloud_artwork()
    assert drive.listed == listed


async def test_download_failure_keeps_nothing_and_backs_off(db, drive):
    """有封面但这次取不到：不落盘（不留半张图），退避后再试。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-poster", "片名/poster.jpg", len(_POSTER)))
    drive.bodies = {"f-poster": _POSTER}
    drive.fail_link = True

    await cloud_artwork.backfill_cloud_artwork()

    assert not (cloud_artwork.cache_dir() / f"{file_id}.jpg").exists()
    assert cloud_artwork.read(file_id) is None
    listed = drive.listed
    await cloud_artwork.backfill_cloud_artwork()
    assert drive.listed == listed


async def test_background_budget_gate_stops_the_round(db, drive, monkeypatch):
    """后台额度用完（70% 闸）就本轮停手，不自造阈值。"""
    library_id, folder_id, account_id = await _library(db)
    await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-poster", "片名/poster.jpg", 1_000))
    drive.bodies = {"f-poster": _POSTER[:1_000]}

    monkeypatch.setattr(cloud_artwork.gateway, "usage_today", lambda account_id: 10**9)
    await cloud_artwork.backfill_cloud_artwork()

    assert drive.listed == 0
    assert cloud_artwork.cached_ids() == set()


# ---------------------------------------------------------------------- 手动刷新


async def test_manual_refresh_fetches_even_within_backoff(db, drive):
    """用户点了刷新就是明确动作：退避不该挡住这一次。"""
    library_id, folder_id, account_id = await _library(db)
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    drive.tree(("f-video", "片名/片.mkv", 4_000))
    await cloud_artwork.backfill_cloud_artwork()  # 第一次：目录里没有封面，进退避

    drive.tree(("f-video", "片名/片.mkv", 4_000), ("f-poster", "片名/poster.jpg", 1_000))
    drive.bodies = {"f-poster": _POSTER[:1_000]}
    item_id = (await _row(db, file_id)).media_item_id
    assert item_id is not None

    assert await cloud_artwork.refresh_item_poster(item_id)
    assert (cloud_artwork.cache_dir() / f"{file_id}.jpg").is_file()


async def test_115_backfill_lists_one_directory_for_twenty_items(db, drive, monkeypatch):
    library_id, folder_id, account_id = await _library(db, backend="115")
    files = []
    file_ids = []
    for i in range(20):
        file_ids.append(
            await _cloud_row(
                db, library_id, folder_id, account_id, name=f"片名/{i}.mkv", remote_id=f"video-{i}"
            )
        )
        files.append(dv.RemoteFile(remote_id=f"video-{i}", name=f"{i}.mkv", size=4_000))
        files.append(
            dv.RemoteFile(remote_id=f"poster-{i}", name=f"{i}-poster.jpg", size=len(_POSTER))
        )
        drive.bodies[f"poster-{i}"] = _POSTER
    calls = []

    async def call(_account_id, method, *, priority, **args):
        calls.append((method, args))
        if method == "stat":
            return dv.RemoteFile(
                remote_id=args["remote_id"], name="0.mkv", size=4_000, parent_id="42"
            )
        assert method == "list_files"
        return dv.RemoteTree(
            files=tuple(files),
            path=(
                dv.RemoteDir(remote_id=_FOLDER_DIR, name="电影"),
                dv.RemoteDir(remote_id="42", name="片名"),
            ),
        )

    monkeypatch.setattr(cloud_sidecar.gateway, "call", call)
    await cloud_artwork.backfill_cloud_artwork()

    assert calls == [("stat", {"remote_id": "video-0"}), ("list_files", {"dir_id": "42"})]
    assert cloud_artwork.cached_ids() == set(file_ids)
    assert drive.linked == 20


@pytest.mark.parametrize("scenario", ["missing", "moved", "deleted", "found"])
async def test_115_backfill_uses_actual_directory(db, drive, monkeypatch, scenario):
    library_id, folder_id, account_id = await _library(db, backend="115")
    file_id = await _cloud_row(db, library_id, folder_id, account_id)
    calls = []

    async def call(_account_id, method, *, priority, **args):
        calls.append(method)
        video = dv.RemoteFile(remote_id="f-video", name="片.mkv", size=4_000, parent_id="42")
        if method == "stat":
            if scenario == "deleted":
                raise dv.NotFound("文件已删除")
            return video
        assert method == "list_files"
        files = (video,)
        if scenario in {"moved", "found"}:
            files += (
                dv.RemoteFile(remote_id="folder-poster", name="poster.jpg", size=len(_POSTER)),
            )
            drive.bodies["folder-poster"] = _POSTER
        return dv.RemoteTree(
            files=files,
            path=(
                dv.RemoteDir(remote_id=_FOLDER_DIR, name="电影"),
                dv.RemoteDir(remote_id="42", name="新目录" if scenario == "moved" else "片名"),
            ),
        )

    monkeypatch.setattr(cloud_sidecar.gateway, "call", call)
    before = cloud_artwork.time.monotonic()
    await cloud_artwork.backfill_cloud_artwork()
    after = cloud_artwork.time.monotonic()
    await cloud_artwork.backfill_cloud_artwork()

    assert calls == (["stat"] if scenario == "deleted" else ["stat", "list_files"])
    if scenario == "found":
        assert drive.linked == 1
        assert cloud_artwork.read(file_id).path.read_bytes() == _POSTER
        return
    assert drive.linked == 0
    assert cloud_artwork.read(file_id) is None
    assert before + 6 * 3600 <= cloud_artwork._art_failures[file_id][1] <= after + 6 * 3600
