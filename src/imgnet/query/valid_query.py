from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from difflib import get_close_matches
from typing import TYPE_CHECKING, Annotated, Union

import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator

from imgnet.collections.source import FileType
from imgnet.collections.store import _unknown_collection_message
from imgnet.loggers import logger
from imgnet.query.rule import BoolRule, ConditionRule, NonNumericSkips

if TYPE_CHECKING:
    from imgnet.collections.store import IndexedDatasets

Rule = Annotated[Union[ConditionRule, BoolRule], Field(discriminator="kind")]


class QueryError(ValueError):
    """A query that cannot be run against this index."""


class CollectionQueryError(QueryError):
    """One or more collections failed while the others may have succeeded.

    ``partial`` holds the rows from the collections that did not fail.
    """

    def __init__(
        self, errors: dict[str, BaseException], partial: pd.DataFrame
    ) -> None:
        self.errors = errors
        self.partial = partial
        super().__init__(self._format())

    def _format(self) -> str:
        lines = [f"Query failed for {len(self.errors)} collection(s):"]
        for name, exc in self.errors.items():
            lines.append(f"{name}: {type(exc).__name__}: {exc}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self._format()


def _split_modality_tokens(value: object) -> list[str] | None:
    """Split comma-separated modality values. ``all`` means every modality."""
    if value is None:
        return None

    items: list[object]
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        return None

    tokens: list[str] = []
    for item in items:
        if item is None:
            continue
        for part in str(item).split(","):
            token = part.strip()
            if token:
                tokens.append(token)

    if any(token.casefold() == "all" for token in tokens):
        return None

    deduped: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        deduped.append(token)
    return deduped


def _rule_text(rule: Rule) -> str:
    """One-line form used in the unlisted-modality error."""
    if isinstance(rule, ConditionRule):
        if isinstance(rule.value, str):
            shown = f'"{rule.value}"'
        else:
            shown = str(rule.value)
        return f"{rule.modality}({rule.tag}{rule.comparison}{shown})"
    return f"{rule.modality}({rule.op})"


class ValidQuery(BaseModel):
    """Pydantic model representing a Med-ImageNet query."""

    collections: list[str] | None = Field(
        description="The collections to query",
        default=None,
        examples=["all", "4D-Lung", ["4D-Lung", "RADCURE"]],
    )
    modalities: list[str] | None = Field(
        description="The modalities to query",
        default=None,
        examples=["MR", "RTSTRUCT", ["MR", "RTSTRUCT"]],
    )

    @field_validator("modalities", mode="before")
    @classmethod
    def split_modalities(cls, value: object) -> list[str] | None:
        """Accept ``CT,RTSTRUCT``, repeated values, and ``all``."""
        return _split_modality_tokens(value)

    rules: list[Rule] | None = Field(
        description=(
            "Filter rules. Each rule names one modality. AND/OR combine "
            "conditions inside a rule. Multiple rules are ANDed. == and != "
            "are unanchored case-sensitive regular expressions; (?i) makes "
            "a pattern case-insensitive. < <= > >= compare numbers."
        ),
        default=None,
        examples=[
            'MR(BodyPartExamined=="(?i)prostate")',
            'RTSTRUCT(ROINames=="Tumor")',
        ],
    )
    file_type: FileType | None = Field(
        description="The file type to query",
        default=None,
        examples=[FileType.DICOM.value, FileType.NIFTI.value],
    )

    @model_validator(mode="after")
    def rule_modalities_are_requested(self) -> ValidQuery:
        """Reject a rule whose modality was not requested with -m.

        No -m means every modality is seeded, so there is nothing to reject.
        Comma-splitting is a mode='before' field validator and therefore
        runs before this check.
        """
        if self.modalities is None or self.rules is None:
            return self

        requested = list(self.modalities)
        for rule in self.rules:
            if rule.modality in requested:
                continue
            text = _rule_text(rule)
            msg = (
                f"Rule {text} applies to modality {rule.modality}, "
                f"which is not in the requested modalities {requested}. "
                f"Add -m {rule.modality} to include it."
            )
            raise ValueError(msg)
        return self

    def process(self, store: IndexedDatasets) -> pd.DataFrame:
        supported_collections = store.collections
        requested_file_type = self.file_type
        requested_collections = self.collections
        requested_modalities = self.modalities
        rules = self.rules

        if requested_collections is None:
            if requested_file_type is None:
                collections = supported_collections
            else:
                collections = [
                    c
                    for c in supported_collections
                    if store.file_type(c) == requested_file_type
                ]
        else:
            collections = list(requested_collections)
            if collections == ["all"] or collections == ["ALL"]:
                collections = list(supported_collections)

        logger.debug("Resolved collections: %s", collections)

        unknown_names = [
            name for name in collections if name not in supported_collections
        ]
        if unknown_names:
            details = [
                _unknown_collection_message(supported_collections, name)
                for name in unknown_names
            ]
            raise QueryError("\n".join(details))

        for collection_name in collections:
            collection_obj = store.get_collection(collection_name)
            if requested_file_type is not None:
                expected = (
                    requested_file_type.value
                    if isinstance(requested_file_type, FileType)
                    else requested_file_type
                )
                actual_ft = collection_obj.file_type
                if actual_ft != requested_file_type:
                    msg = (
                        f"Collection {collection_name!r} is of type {actual_ft.value}, "
                        f"but query requested {expected}."
                    )
                    raise QueryError(msg)

        self._reject_unknown_modalities(store)

        logger.info("Running query...")

        rules_list = list(rules) if rules is not None else []

        return _collect_results(
            collections,
            store,
            requested_modalities,
            rules_list,
        )

    def _reject_unknown_modalities(self, store: IndexedDatasets) -> None:
        """Raise when a requested modality is absent from the whole index.

        A modality that exists somewhere in the index but not in the
        selected collections is left alone: that collection simply has
        no matching rows.
        """
        if self.modalities is None:
            return

        known = store.modalities
        by_fold = {name.casefold(): name for name in known}
        for requested in self.modalities:
            if requested in known:
                continue

            suggestion = by_fold.get(requested.casefold())
            if suggestion is None:
                close = get_close_matches(requested, known, n=1, cutoff=0.6)
                suggestion = close[0] if close else None

            known_text = ", ".join(known)
            if suggestion is None:
                msg = (
                    f"Unknown modality {requested!r}. "
                    f"Known modalities: {known_text}"
                )
            else:
                msg = (
                    f"Unknown modality {requested!r}. "
                    f"Did you mean {suggestion!r}? "
                    f"Known modalities: {known_text}"
                )
            raise QueryError(msg)

    def __repr__(self) -> str:
        return (
            f"ValidQuery(collections={self.collections}, modalities={self.modalities}, "
            f"rules={self.rules}, file_type={self.file_type})"
        )


def _collect_results(
    collections: list[str],
    store: IndexedDatasets,
    modalities: list[str] | None,
    rules: list[Rule],
) -> pd.DataFrame:
    """Run every collection. Raise with the partial frame if any failed."""
    errors: dict[str, BaseException] = {}
    results: list[pd.DataFrame] = []
    with ThreadPoolExecutor() as executor:
        future_by_col = {
            col: executor.submit(
                _run_query,
                col,
                store,
                modalities,
                rules,
            )
            for col in collections
        }
        for col in collections:
            try:
                results.append(future_by_col[col].result())
            except Exception as exc:
                errors[col] = exc

    if results:
        partial = pd.concat(results, ignore_index=True)
    else:
        partial = pd.DataFrame()

    if errors:
        raise CollectionQueryError(errors, partial)
    return partial


def _filter_modalities(
    modalities: list[str] | None, index: pd.DataFrame
) -> pd.DataFrame:
    if modalities is None:
        return index
    return index[index["Modality"].isin(modalities)].copy()


def _run_query(
    collection: str,
    store: IndexedDatasets,
    modalities: list[str] | None,
    rules: list[Rule],
) -> pd.DataFrame:
    col = store.get_collection(collection)

    _filtered = col.read_index_rows(modalities)
    sample_ids = set(_filtered["SampleID"].unique())
    if len(sample_ids) == 0:
        logger.warning(
            "No modalities matches found for collection %s.", collection
        )
        return pd.DataFrame()

    for rule in rules:
        rule_modality = rule.modality
        _filtered = col.read_index_rows([rule_modality])
        skips = NonNumericSkips()

        def matches(
            row: pd.Series,
            rule: Rule = rule,
            skips: NonNumericSkips = skips,
        ) -> bool:
            return rule.evaluate(row, skips)

        mask = _filtered.apply(matches, axis=1)
        if skips.count:
            logger.warning(
                "Skipped %s non-numeric value(s) for rule %s in collection %s.",
                skips.count,
                rule,
                collection,
            )

        if len(_filtered[mask]) == 0:
            logger.warning(
                "No rules matches found for collection %s and rule %s.",
                collection,
                rule,
            )
            sample_ids = set()
            break
        chosen_sample_ids = set(_filtered[mask]["SampleID"].unique())
        sample_ids = sample_ids.intersection(chosen_sample_ids)

    # All modalities for surviving SampleIDs; Parquet filter avoids a full pandas index.
    result = col.read_index_rows(
        modalities=None,
        sample_ids=sample_ids,
    ).copy()
    result["Collection"] = collection
    return result
