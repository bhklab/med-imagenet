"""Show real option defaults in the mkdocs-click CLI reference.

Since click 8.3, an option declared without ``default=`` stores the
``UNSET`` sentinel in ``Option.default``. mkdocs-click 0.9 prints that
attribute as is, so every such row of the CLI reference read
``Sentinel.UNSET``. This hook maps the sentinel to what click actually
uses: ``False`` for a boolean flag, ``None`` otherwise.

Remove it once mkdocs-click handles the sentinel itself.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

from mkdocs_click import _docs

if TYPE_CHECKING:
    import click

try:
    from click._utils import UNSET
except ImportError:  # click < 8.3 has no sentinel
    UNSET = object()

_original_row = _docs._format_table_option_row


def _row_with_real_default(option: click.Option) -> str:
    if option.default is UNSET:
        option = copy.copy(option)
        option.default = (
            False if option.is_flag and option.is_bool_flag else None
        )
    return _original_row(option)


def on_config(config: Any) -> Any:  # noqa: ANN401 - MkDocs hook signature
    _docs._format_table_option_row = _row_with_real_default
    return config
