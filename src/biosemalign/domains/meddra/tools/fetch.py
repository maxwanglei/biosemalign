"""Download a MedDRA release through the MSSO API, with the subscriber's own key.

The files land exactly as the release zip holds them (``$``-delimited ASCII),
so :func:`~biosemalign.domains.meddra.tools.ascii_import.import_meddra` reads
a downloaded folder and a hand-downloaded zip the same way.

Authentication follows the MSSO programmer's guide: an OAuth2 password
grant at the token URL with the MedDRA ID as username, the API key as
password, scope ``meddraapi`` and client id ``mspclient``. The client id
goes in the form body unless a client secret is configured, in which case
it is sent as HTTP Basic. A preset access token skips the grant.

Credentials come only from settings (``BIOSEMALIGN_MEDDRA_ID``,
``BIOSEMALIGN_MEDDRA_API_KEY``, or ``BIOSEMALIGN_MEDDRA_ACCESS_TOKEN``) and are
never written, logged or echoed in an error. SMQ files go into an ``smq/``
folder, apart from the bundle sources. The Download API's ``file`` and
``format`` values are settings (``download_file_names``,
``download_format``, ``path_template``) because MSSO has not documented
them; each defaults to the release file's own name and ``asc``.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from biosemalign.domains.meddra.tools.ascii_import import OPTIONAL_FILES, REQUIRED_FILES
from biosemalign.exceptions import LexiconError
from biosemalign.knowledge.lexicon.licensing import require_restricted_environment
from biosemalign.logging import get_logger
from biosemalign.settings import Settings, get_settings

__all__ = ["SMQ_FILES", "MeddraFetchReport", "MeddraFetchSettings", "fetch_meddra"]

SMQ_FILES: tuple[str, ...] = ("smq_list", "smq_content")
_MANIFEST = "fetch_manifest.json"
_RETRIED = {429, 502}

log = get_logger(__name__)


class MeddraFetchSettings(BaseSettings):
    """MSSO API settings, read from ``BIOSEMALIGN_MEDDRA_*`` environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="BIOSEMALIGN_MEDDRA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    id: str | None = Field(default=None, description="MedDRA subscription ID (token username).")
    api_key: SecretStr | None = Field(default=None, description="MedDRA API key (token password).")
    access_token: SecretStr | None = Field(
        default=None, description="A ready access token; skips the token request."
    )
    token_url: str = "https://mid.meddra.org/connect/token"
    client_id: str = "mspclient"
    client_secret: SecretStr | None = Field(
        default=None,
        description="When set, the client id and secret go as HTTP Basic instead of the form.",
    )
    scope: str = "meddraapi"
    api_base_url: str = "https://mapisbx.meddra.org"
    path_template: str = "/api/downld/{language}/{version}/{file}/{format}"
    download_file_names: dict[str, str] | None = Field(
        default=None, description="Release file name -> the API's 'file' value, where they differ."
    )
    download_format: str = "asc"
    timeout_seconds: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_wait_seconds: float = Field(default=5.0, ge=0)
    min_interval_seconds: float = Field(
        default=1.0, ge=0, description="Pause between downloads; MSSO publishes no limit for them."
    )


@dataclass
class MeddraFetchReport:
    """What a fetch wrote, and what the server did not serve."""

    output_dir: str
    release: str
    language: str
    files: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    bytes_written: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _Session:
    """Token handling and bounded retries around one httpx client."""

    def __init__(
        self,
        config: MeddraFetchSettings,
        client: httpx.Client,
        sleep: Callable[[float], None],
    ) -> None:
        self.config = config
        self.client = client
        self.sleep = sleep
        self._token: str | None = (
            config.access_token.get_secret_value() if config.access_token is not None else None
        )
        self._preset = self._token is not None

    def token(self) -> str:
        if self._token is None:
            self._token = self._request_token()
        return self._token

    def _request_token(self) -> str:
        config = self.config
        if not config.id or config.api_key is None:
            raise LexiconError(
                "a MedDRA download needs BIOSEMALIGN_MEDDRA_ID and BIOSEMALIGN_MEDDRA_API_KEY "
                "(or BIOSEMALIGN_MEDDRA_ACCESS_TOKEN)"
            )
        form = {
            "grant_type": "password",
            "username": config.id,
            "password": config.api_key.get_secret_value(),
            "scope": config.scope,
        }
        if config.client_secret is None:
            form["client_id"] = config.client_id
            response = self.client.post(config.token_url, data=form)
        else:
            basic = (config.client_id, config.client_secret.get_secret_value())
            response = self.client.post(config.token_url, data=form, auth=basic)
        if response.status_code != 200:
            raise LexiconError(
                f"the MedDRA token request was refused ({response.status_code}): "
                f"{_oauth_error(response)}"
            )
        try:
            token = response.json()["access_token"]
        except (ValueError, KeyError, TypeError) as exc:
            raise LexiconError("the MedDRA token response holds no access_token") from exc
        log.info("meddra.token_obtained")
        return str(token)

    def get(self, url: str, *, what: str) -> httpx.Response:
        refreshed = False
        attempt = 0
        while True:
            response = self.client.get(url, headers={"Authorization": f"Bearer {self.token()}"})
            if response.is_redirect:
                raise LexiconError(f"{what}: the server answered with a redirect, which is refused")
            if response.status_code == 401 and not refreshed and not self._preset:
                refreshed = True
                self._token = None
                continue
            if response.status_code in _RETRIED and attempt < self.config.max_retries:
                attempt += 1
                self.sleep(_retry_after(response) or self.config.retry_wait_seconds * attempt)
                continue
            return response


def _oauth_error(response: httpx.Response) -> str:
    """The OAuth error code only; descriptions can echo what was sent."""
    try:
        error = response.json().get("error")
    except (ValueError, AttributeError):
        error = None
    return str(error) if error else "no error code given"


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def _require_https(url: str, name: str) -> None:
    if urlsplit(url).scheme != "https":
        raise LexiconError(f"{name} must be an HTTPS URL")


def _flag(value: bool | str, name: str) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.strip().casefold()
    if lowered in {"true", "yes", "1"}:
        return True
    if lowered in {"false", "no", "0"}:
        return False
    raise LexiconError(f"{name} must be true or false, got {value!r}")


def _same_version(listed: Any, wanted: str) -> bool:
    try:
        return float(listed) == float(wanted)
    except (TypeError, ValueError):
        return str(listed).strip() == wanted.strip()


def _body(response: httpx.Response, what: str) -> bytes:
    """File bytes from a raw body or a JSON ``fileDTO`` (base64 ``fbyte``)."""
    if "json" in response.headers.get("content-type", ""):
        try:
            payload = response.json()
            if isinstance(payload, dict) and "fbyte" in payload:
                return base64.b64decode(payload["fbyte"], validate=True)
        except (ValueError, binascii.Error) as exc:
            raise LexiconError(f"{what}: the server's JSON file record is unreadable") from exc
    return response.content


def _short(response: httpx.Response) -> str:
    text = response.text.strip().replace("\n", " ")
    return text[:200] or "no message"


def fetch_meddra(
    output: str | Path,
    *,
    release: str,
    language: str = "English",
    files: Sequence[str] | str | None = None,
    include_smq: bool | str = True,
    settings: Settings | None = None,
    fetch_settings: MeddraFetchSettings | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> MeddraFetchReport:
    """Download one MedDRA release into ``output`` (which must be empty or absent).

    ``files`` and ``include_smq`` also accept text, as the CLI's ``--opt``
    passes them: ``files=llt,pt,mdhier,soc``, ``include_smq=no``.
    """
    if isinstance(files, str):
        files = [part.strip() for part in files.split(",") if part.strip()]
    include_smq = _flag(include_smq, "include_smq")
    require_restricted_environment(settings or get_settings(), what="a MedDRA download")
    config = fetch_settings or MeddraFetchSettings()
    _require_https(config.api_base_url, "the MedDRA API base URL")
    _require_https(config.token_url, "the MedDRA token URL")
    out = Path(output)
    if out.exists() and any(out.iterdir()):
        raise LexiconError(f"{out} is not empty; download into a new folder")
    if config.access_token is None and (not config.id or config.api_key is None):
        raise LexiconError(
            "a MedDRA download needs BIOSEMALIGN_MEDDRA_ID and BIOSEMALIGN_MEDDRA_API_KEY "
            "(or BIOSEMALIGN_MEDDRA_ACCESS_TOKEN)"
        )
    wanted = list(files) if files is not None else [*REQUIRED_FILES, *OPTIONAL_FILES]
    if include_smq:
        wanted.extend(name for name in SMQ_FILES if name not in wanted)
    required = set(REQUIRED_FILES) & set(wanted)
    base = config.api_base_url.rstrip("/")
    names = config.download_file_names or {}

    report = MeddraFetchReport(output_dir=str(out), release=release, language=language)
    digests: dict[str, dict[str, Any]] = {}
    with httpx.Client(timeout=config.timeout_seconds, follow_redirects=False) as client:
        session = _Session(config, client, sleep)
        listing = session.get(f"{base}/api/rel", what="the release list")
        if listing.status_code != 200:
            raise LexiconError(
                f"the release list was refused ({listing.status_code}): {_short(listing)}"
            )
        releases = listing.json()
        if not any(
            str(item.get("meddraLang", "")).casefold() == language.casefold()
            and _same_version(item.get("meddraVersion"), release)
            for item in releases
            if isinstance(item, dict)
        ):
            available = sorted(
                str(item.get("meddraVersion"))
                for item in releases
                if isinstance(item, dict)
                and str(item.get("meddraLang", "")).casefold() == language.casefold()
            )
            raise LexiconError(
                f"the MedDRA API does not list {language} {release}; it lists {available[-5:]}"
            )
        out.mkdir(parents=True, exist_ok=True)
        for index, name in enumerate(wanted):
            if index:
                sleep(config.min_interval_seconds)
            api_file = names.get(name, name)
            url = base + config.path_template.format(
                language=language, version=release, file=api_file, format=config.download_format
            )
            response = session.get(url, what=name)
            if response.status_code != 200:
                if name in required:
                    raise LexiconError(
                        f"{name}: the server answered {response.status_code}: {_short(response)}"
                    )
                report.missing.append(name)
                continue
            content = _body(response, name)
            folder = out / "smq" if name in SMQ_FILES else out
            folder.mkdir(exist_ok=True)
            (folder / f"{name}.asc").write_bytes(content)
            report.files.append(name)
            report.bytes_written += len(content)
            digests[name] = {
                "path": str((folder / f"{name}.asc").relative_to(out)),
                "api_file": api_file,
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
    manifest = {
        "release": release,
        "language": language,
        "api_base_url": base,
        "download_format": config.download_format,
        "fetched_at": datetime.now(UTC).isoformat(),
        "files": digests,
        "missing": report.missing,
    }
    (out / _MANIFEST).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    log.info("meddra.fetched", files=len(report.files), missing=len(report.missing))
    return report
