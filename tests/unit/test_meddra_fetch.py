"""The MedDRA release downloader, against a mocked MSSO API (no network, no MedDRA content)."""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from tests import meddra_support as toy

from biosemalign.exceptions import ConfigurationError, LexiconError
from biosemalign.settings import Settings

HPC = Settings(_env_file=None, deployment_environment="hpc")  # type: ignore[call-arg]
BASE = "https://api.example.test"
TOKEN_URL = "https://id.example.test/connect/token"
KEY = "not-a-real-key-0123456789"
TOKEN = "tok-abcdefghijklmnop"
FILES = toy.release_files()


def _settings(**updates: Any) -> Any:
    from biosemalign.domains.meddra.tools.fetch import MeddraFetchSettings

    values: dict[str, Any] = {
        "id": "subscriber-1",
        "api_key": KEY,
        "token_url": TOKEN_URL,
        "api_base_url": BASE,
        "retry_wait_seconds": 0,
        "min_interval_seconds": 0,
    }
    values.update(updates)
    return MeddraFetchSettings(_env_file=None, **values)


def _fetch(output: Path, **options: Any) -> Any:
    from biosemalign.domains.meddra.tools.fetch import fetch_meddra

    options.setdefault("release", toy.RELEASE)
    options.setdefault("settings", HPC)
    options.setdefault("fetch_settings", _settings())
    options.setdefault("sleep", lambda seconds: None)
    return fetch_meddra(output, **options)


def _releases() -> httpx.Response:
    return httpx.Response(
        200,
        json=[
            {"meddraVersion": 98.0, "meddraLang": "English", "seqNo": 980, "meddraDesc": "x"},
            {
                "meddraVersion": float(toy.RELEASE),
                "meddraLang": "English",
                "seqNo": 990,
                "meddraDesc": "x",
            },
        ],
    )


def _serve(
    router: respx.Router, *, as_json: set[str] = frozenset(), missing: set[str] = frozenset()
) -> respx.Route:
    router.post(TOKEN_URL).mock(
        return_value=httpx.Response(200, json={"access_token": TOKEN, "expires_in": 36000})
    )
    router.get(f"{BASE}/api/rel").mock(return_value=_releases())

    def download(request: httpx.Request, file: str, **_: Any) -> httpx.Response:
        assert request.headers["authorization"] == f"Bearer {TOKEN}"
        name = f"{file}.asc"
        if file in missing or name not in FILES:
            return httpx.Response(409, text="Data not available")
        body = FILES[name].encode("utf-8")
        if file in as_json:
            return httpx.Response(
                200, json={"fbyte": base64.b64encode(body).decode(), "fencoding": "utf-8"}
            )
        return httpx.Response(200, content=body, headers={"content-type": "text/plain"})

    return router.get(
        url__regex=rf"{BASE}/api/downld/English/{toy.RELEASE}/(?P<file>[a-z_]+)/asc"
    ).mock(side_effect=download)


@respx.mock
def test_fetch_downloads_files_writes_a_manifest_and_imports(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    downloads = _serve(respx.mock, as_json={"pt"}, missing={"hlgt_hlt"})
    output = tmp_path / "release"
    report = _fetch(output)

    token_request = respx.mock.calls[0].request
    form = dict(httpx.QueryParams(token_request.content.decode()))
    assert form == {
        "grant_type": "password",
        "username": "subscriber-1",
        "password": KEY,
        "scope": "meddraapi",
        "client_id": "mspclient",
    }
    assert "authorization" not in token_request.headers
    assert downloads.call_count == len(report.files) + len(report.missing)
    assert (output / "pt.asc").read_bytes() == FILES["pt.asc"].encode()
    assert (output / "smq" / "smq_list.asc").exists()
    assert not (output / "smq_list.asc").exists()
    manifest = json.loads((output / "fetch_manifest.json").read_text())
    assert manifest["release"] == toy.RELEASE and manifest["language"] == "English"
    assert set(manifest["files"]) == set(report.files)
    assert manifest["missing"] == ["hlgt_hlt"]
    assert "intl_ord" not in report.files
    for path in output.rglob("*"):
        if path.is_file():
            assert TOKEN.encode() not in path.read_bytes() and KEY.encode() not in path.read_bytes()
    assert TOKEN not in caplog.text and KEY not in caplog.text

    from biosemalign.domains.meddra.tools.ascii_import import import_meddra
    from biosemalign.domains.meddra.tools.smq_gold import smq_to_gold

    imported = import_meddra(output, tmp_path / "tables", settings=HPC)
    assert imported.fetch_manifest_sha256 is not None
    assert imported.class_counts["PT"] == len(toy.PTS)
    assert smq_to_gold(output, toy.SMQ_PARENT, settings=HPC).members


@respx.mock
def test_fetch_can_send_the_client_secret_as_basic_auth(tmp_path: Path) -> None:
    _serve(respx.mock)
    _fetch(
        tmp_path / "release",
        fetch_settings=_settings(client_secret="clientsecret"),
        include_smq=False,
    )
    request = respx.mock.calls[0].request
    expected = base64.b64encode(b"mspclient:clientsecret").decode()
    assert request.headers["authorization"] == f"Basic {expected}"
    assert "client_id" not in dict(httpx.QueryParams(request.content.decode()))


@pytest.mark.parametrize("error", ["invalid_client", "invalid_grant"])
@respx.mock
def test_token_errors_are_named_without_echoing_credentials(tmp_path: Path, error: str) -> None:
    respx.mock.post(TOKEN_URL).mock(
        return_value=httpx.Response(400, json={"error": error, "error_description": KEY})
    )
    with pytest.raises(LexiconError) as excinfo:
        _fetch(tmp_path / "release")
    assert error in str(excinfo.value)
    assert KEY not in str(excinfo.value)


@respx.mock
def test_an_unlisted_release_stops_before_any_download(tmp_path: Path) -> None:
    downloads = _serve(respx.mock)
    with pytest.raises(LexiconError, match=r"does not list English 12\.0"):
        _fetch(tmp_path / "release", release="12.0")
    assert downloads.call_count == 0


@respx.mock
def test_a_required_file_the_server_refuses_stops_the_fetch(tmp_path: Path) -> None:
    _serve(respx.mock, missing={"mdhier"})
    with pytest.raises(LexiconError, match=r"mdhier.*409.*Data not available"):
        _fetch(tmp_path / "release")


@respx.mock
def test_rate_limits_and_gateway_errors_are_retried_within_bounds(tmp_path: Path) -> None:
    route = respx.mock.get(f"{BASE}/api/downld/English/{toy.RELEASE}/llt/asc")
    _serve(respx.mock)
    route.side_effect = [
        httpx.Response(429, headers={"retry-after": "0"}),
        httpx.Response(502),
        httpx.Response(200, content=FILES["llt.asc"].encode()),
    ]
    waits: list[float] = []
    _fetch(tmp_path / "ok", include_smq=False, sleep=waits.append)
    assert route.call_count == 3
    assert len(waits) >= 2

    route.side_effect = [httpx.Response(502)] * 10
    with pytest.raises(LexiconError, match=r"llt.*502"):
        _fetch(tmp_path / "fails", include_smq=False, fetch_settings=_settings(max_retries=2))


@respx.mock
def test_an_expired_token_is_refreshed_once(tmp_path: Path) -> None:
    route = respx.mock.get(f"{BASE}/api/downld/English/{toy.RELEASE}/pt/asc")
    _serve(respx.mock)
    route.side_effect = [httpx.Response(401), httpx.Response(200, content=FILES["pt.asc"].encode())]
    _fetch(tmp_path / "release", include_smq=False)
    token_calls = [c for c in respx.mock.calls if str(c.request.url) == TOKEN_URL]
    assert len(token_calls) == 2


@respx.mock
def test_a_preset_access_token_skips_the_token_request(tmp_path: Path) -> None:
    _serve(respx.mock)
    _fetch(
        tmp_path / "release",
        include_smq=False,
        fetch_settings=_settings(access_token=TOKEN, id=None, api_key=None),
    )
    assert not [c for c in respx.mock.calls if str(c.request.url) == TOKEN_URL]


@respx.mock
def test_redirects_to_another_host_are_refused(tmp_path: Path) -> None:
    respx.mock.post(TOKEN_URL).mock(return_value=httpx.Response(200, json={"access_token": TOKEN}))
    respx.mock.get(f"{BASE}/api/rel").mock(
        return_value=httpx.Response(302, headers={"location": "https://elsewhere.test/rel"})
    )
    with pytest.raises(LexiconError, match="redirect"):
        _fetch(tmp_path / "release")


def test_fetch_refuses_open_environments_plain_http_and_full_output(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="MedDRA"):
        _fetch(tmp_path / "a", settings=Settings(_env_file=None))  # type: ignore[call-arg]
    with pytest.raises(LexiconError, match="HTTPS"):
        _fetch(tmp_path / "b", fetch_settings=_settings(api_base_url="http://api.example.test"))
    with pytest.raises(LexiconError, match="HTTPS"):
        _fetch(tmp_path / "c", fetch_settings=_settings(token_url="http://id.example.test/token"))
    full = tmp_path / "full"
    full.mkdir()
    (full / "something").write_text("x")
    with pytest.raises(LexiconError, match="not empty"):
        _fetch(full)
    with pytest.raises(LexiconError, match="BIOSEMALIGN_MEDDRA_API_KEY"):
        _fetch(tmp_path / "d", fetch_settings=_settings(api_key=None))


def test_fetch_is_registered_as_a_lexicon_tool() -> None:
    from biosemalign.domains.meddra.tools.fetch import fetch_meddra
    from biosemalign.knowledge.lexicon import get_lexicon_tool

    assert get_lexicon_tool("fetch_meddra") is fetch_meddra


@respx.mock
def test_files_and_flags_given_as_text_are_parsed(tmp_path: Path) -> None:
    downloads = _serve(respx.mock)
    report = _fetch(tmp_path / "release", files="llt, pt,mdhier,soc", include_smq="no")
    assert report.files == ["llt", "pt", "mdhier", "soc"]
    assert downloads.call_count == 4
    with pytest.raises(LexiconError, match="include_smq"):
        _fetch(tmp_path / "other", include_smq="perhaps")
