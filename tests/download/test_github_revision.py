"""GitHub listing and raw URLs follow an optional revision. No network."""

from __future__ import annotations

from typing import Any

import pytest
import requests

from imgnet.download.downloaders import GitHubDownloader

SHA = "0123456789abcdef" * 2


class _Response:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._payload


def test_without_revision_uses_the_default_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    def fake_get(url: str, *args: object, **kwargs: object) -> _Response:
        seen.append(url)
        if url.endswith("/org/repo"):
            return _Response({"default_branch": "develop", "size": 1})
        return _Response({"tree": [{"path": "a.txt", "type": "blob"}]})

    monkeypatch.setattr("imgnet.download.downloaders.requests.get", fake_get)

    downloader = GitHubDownloader("org/repo")
    assert downloader.members == ["a.txt"]
    assert downloader._get_raw_url("a.txt") == (
        "https://raw.githubusercontent.com/org/repo/develop/a.txt"
    )
    assert any(url.endswith("/git/trees/develop?recursive=1") for url in seen)


def test_revision_is_used_for_the_tree_and_raw_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, object]] = []

    def fake_get(url: str, *args: object, **kwargs: object) -> _Response:
        seen.append((url, kwargs.get("params")))
        if "/contents/" in url:
            return _Response({"size": 12})
        return _Response(
            {"tree": [{"path": "dir/a.txt", "type": "blob"}]}
        )

    monkeypatch.setattr("imgnet.download.downloaders.requests.get", fake_get)

    downloader = GitHubDownloader("org/repo", revision=SHA)
    assert downloader.members == ["dir/a.txt"]
    assert downloader._get_raw_url("dir/a.txt") == (
        f"https://raw.githubusercontent.com/org/repo/{SHA}/dir/a.txt"
    )
    assert downloader._get_file_size("dir/a.txt") == 12

    tree_urls = [url for url, _params in seen if "/git/trees/" in url]
    assert tree_urls == [
        f"https://api.github.com/repos/org/repo/git/trees/{SHA}?recursive=1"
    ]
    content_calls = [
        (url, params) for url, params in seen if "/contents/" in url
    ]
    assert content_calls == [
        (
            "https://api.github.com/repos/org/repo/contents/dir/a.txt",
            {"ref": SHA},
        )
    ]
    assert not any(url.endswith("/org/repo") for url, _params in seen)


def test_branch_revision_is_quoted_in_the_tree_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_get(url: str, *args: object, **kwargs: object) -> _Response:
        fake_get.url = url  # type: ignore[attr-defined]
        return _Response({"tree": []})

    monkeypatch.setattr("imgnet.download.downloaders.requests.get", fake_get)

    downloader = GitHubDownloader("org/repo", revision="feature/pin")
    assert downloader.members == []
    assert fake_get.url.endswith("/git/trees/feature%2Fpin?recursive=1")  # type: ignore[attr-defined]


class _ErrorResponse:
    def __init__(self, status: int) -> None:
        self.status = status

    def raise_for_status(self) -> None:
        raise requests.HTTPError(
            f"{self.status} Client Error: rate limit exceeded"
        )

    def json(self) -> dict[str, Any]:
        return {"message": "API rate limit exceeded"}


def test_a_refused_tree_listing_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "imgnet.download.downloaders.requests.get",
        lambda url, *args, **kwargs: _ErrorResponse(403),
    )
    downloader = GitHubDownloader("org/labels", revision=SHA)

    with pytest.raises(requests.HTTPError, match="403"):
        _ = downloader.members


def test_a_truncated_tree_listing_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree = [
        {"path": f"labels/{index}.nii.gz", "type": "blob"}
        for index in range(3)
    ]
    monkeypatch.setattr(
        "imgnet.download.downloaders.requests.get",
        lambda url, *args, **kwargs: _Response(
            {"tree": tree, "truncated": True}
        ),
    )
    downloader = GitHubDownloader("org/labels", revision=SHA)

    with pytest.raises(RuntimeError, match=f"truncated the tree listing of org/labels@{SHA}"):
        _ = downloader.members


def test_a_failed_listing_is_not_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses: list[Any] = [
        _ErrorResponse(403),
        _Response({"tree": [{"path": "a.txt", "type": "blob"}]}),
    ]
    monkeypatch.setattr(
        "imgnet.download.downloaders.requests.get",
        lambda url, *args, **kwargs: responses.pop(0),
    )
    downloader = GitHubDownloader("org/labels", revision=SHA)

    with pytest.raises(requests.HTTPError):
        _ = downloader.members
    assert downloader.members == ["a.txt"]
