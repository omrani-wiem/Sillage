"""Checks claims against the graph with plain code. No language model is involved.

Everything recognisable in the sentence (codes, names, dates, numbers, negations) must be backed by
the evidence attached to it. When in doubt, the claim is rejected.

Known limits, measured in the mutation benchmark:
  - verbs are not understood, except those about test results: "X supplied Y" and "X destroyed Y"
    look the same;
  - an incomplete list is noticed only if the claim cites the whole result it comes from.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from .answer import Claim, Derivation
from .model import Fact, Value
from .store import GraphStore, Hop
from .store.base import get_fact
from .tools import QueryError, QueryResult, Toolbox, query_id


class Reason(StrEnum):
    UNSOURCED = "unsourced"
    UNKNOWN_FACT = "unknown_fact"
    NOT_RETRIEVED = "not_retrieved"
    UNSUPPORTED_ENTITY = "unsupported_entity"
    UNSUPPORTED_NUMBER = "unsupported_number"
    UNSUPPORTED_DATE = "unsupported_date"
    INVALID_DERIVATION = "invalid_derivation"
    WRONG_DERIVATION = "wrong_derivation"
    UNPROVEN_NEGATION = "unproven_negation"
    WRONG_VERDICT = "wrong_verdict"
    INCOMPLETE_LIST = "incomplete_list"


@dataclass(frozen=True)
class Violation:
    reason: Reason
    detail: str


@dataclass
class Ledger:
    """What the tools really returned during one conversation."""

    facts: set[str] = field(default_factory=set)
    queries: dict[str, tuple[str, dict[str, Any]]] = field(default_factory=dict)

    def record(self, payload: dict[str, Any]) -> None:
        if "result_id" not in payload:
            return
        query = payload["query"]
        self.queries[payload["result_id"]] = (query["tool"], query["args"])
        for row in payload["rows"]:
            self.facts.update(row["facts"])


CODE = re.compile(r"\b[A-Z]{1,4}-\d+\b")
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
NUMBER = re.compile(r"\d{1,3}(?:[ ,\u00a0\u202f]\d{3})+(?:\.\d+)?(?!\d)|\d+(?:[.,]\d+)?")
NEGATION = re.compile(
    r"\b(no|not|none|never|neither|nor|without|cannot|aucune?|pas|jamais|sans|ni|uncovered)\b|n't\b",
    re.I,
)
FAILED = re.compile(
    r"\b(fail\w*|exceed\w*|contaminat\w*|unsafe|"
    r"non compliant|non conformes?|echou\w*|contamine\w*)\b"
)
PASSED = re.compile(r"\b(pass|passes|passed|safe|(?<!non )compliant|(?<!non )conformes?)\b")
CAPITALISED = re.compile(r"\b[A-Z][a-z]{2,}\b")
NUMBER_WORDS = {
    word: value
    for value, words in {
        0: "zero", 2: "two deux", 3: "three trois", 4: "four quatre", 5: "five cinq", 6: "six",
        7: "seven sept", 8: "eight huit", 9: "nine neuf", 10: "ten dix", 11: "eleven onze",
        12: "twelve douze", 13: "thirteen treize", 14: "fourteen quatorze", 15: "fifteen quinze",
        16: "sixteen seize", 20: "twenty vingt",
    }.items()
    for word in words.split()
}  # fmt: skip


class Verifier:
    def __init__(self, store: GraphStore) -> None:
        self._store = store
        self._toolbox = Toolbox(store)
        ontology = self._toolbox.ontology
        self._vocabulary = {name.lower() for name in ontology.classes}
        phrases: set[str] = set()
        for node in store.all_nodes():
            types = ontology.classes[node.kind].properties
            phrases |= {
                plain_text(str(v)) for k, v in node.properties.items() if types[k] == "string"
            }
        phrases -= {"none"}  # an allergen value, but also an everyday word
        longest_first = sorted(phrases, key=lambda p: (-len(p), p))
        self._phrases = re.compile(
            r"(?<!\w)(" + "|".join(map(re.escape, longest_first)) + r")(?!\w)"
        )

    def check(self, claim: Claim, ledger: Ledger) -> list[Violation]:
        """Return the reasons to reject the claim. An empty list means it is proven."""
        if not claim.evidence and not claim.derivations:
            return [Violation(Reason.UNSOURCED, "the claim has no evidence")]
        violations: list[Violation] = []
        backing = _Backing()
        for fact_id in dict.fromkeys(claim.evidence):
            fact = get_fact(self._store, fact_id)
            if fact is None:
                violations.append(Violation(Reason.UNKNOWN_FACT, f"{fact_id} is not in the graph"))
            elif fact_id not in ledger.facts:
                violations.append(
                    Violation(Reason.NOT_RETRIEVED, f"{fact_id} was never returned by a tool")
                )
            else:
                self._back_with_fact(backing, fact)
        for derivation in claim.derivations:
            problem = self._check_derivation(derivation, ledger, backing)
            if problem:
                violations.append(problem)
        violations += self._check_verdict(claim)
        violations += self._check_lists(claim, ledger)
        return violations + self._check_text(claim.text, backing)

    def _check_lists(self, claim: Claim, ledger: Ledger) -> list[Violation]:
        """A sentence that starts listing the entities of a result must name them all."""
        text = plain_text(claim.text)

        def is_named(key: str) -> bool:
            node = self._store.node(key)
            names = {key, node.label} if node else {key}
            return any(re.search(rf"(?<!\w){re.escape(plain_text(n))}(?!\w)", text) for n in names)

        violations = []
        for result_id in claim.lists:
            if result_id not in ledger.queries:
                violations.append(Violation(Reason.INCOMPLETE_LIST, f"unknown result {result_id}"))
                continue
            rows = self._toolbox.run(*ledger.queries[result_id]).rows
            columns: dict[str, set[str]] = {}
            for row in rows:
                for column, value in row.cells.items():
                    if isinstance(value, str) and CODE.fullmatch(value):
                        columns.setdefault(column, set()).add(value)
            for column, keys in columns.items():
                missing = sorted(key for key in keys if not is_named(key))
                if missing and len(keys) - len(missing) >= 2:
                    detail = f"the list of {column} misses {', '.join(missing)}"
                    violations.append(Violation(Reason.INCOMPLETE_LIST, detail))
        return violations

    def _check_verdict(self, claim: Claim) -> list[Violation]:
        """Saying that a lot failed or passed needs a test of that very lot with that verdict."""
        text = plain_text(claim.text)
        failed, passed = FAILED.search(text), PASSED.search(text)
        if not failed and not passed:
            return []
        if failed and passed:
            return [Violation(Reason.WRONG_VERDICT, "state one verdict per sentence")]
        expected = "non_compliant" if failed else "compliant"
        cited = {fact_id.removesuffix("#verdict") for fact_id in claim.evidence}
        tests = [
            test
            for test in self._store.nodes(sorted(cited)).values()
            if f"{test.key}#verdict" in claim.evidence
        ]
        named = [t for t in tests if plain_text(str(t.properties["analyte"])) in text]
        proven = {
            edge.target
            for test in named or tests
            if test.properties["verdict"] == expected
            for (edge,) in self._store.paths(test.key, [Hop("TESTED_ON")])
        }
        lots = {
            c for c in CODE.findall(claim.text) if self._toolbox.ontology.kind_of(c) == "RawLot"
        }
        if proven and lots <= proven:
            return []
        subject = ", ".join(sorted(lots - proven)) or "this sentence"
        return [Violation(Reason.WRONG_VERDICT, f"no cited {expected} test for {subject}")]

    def _back_with_fact(self, backing: _Backing, fact: Fact) -> None:
        self._back_with_value(backing, fact.subject)
        if fact.object is not None:
            self._back_with_value(backing, fact.object)
        if fact.value is not None:
            backing.add(fact.value)

    def _back_with_value(self, backing: _Backing, value: Value) -> None:
        """Naming an entity by its key also allows using its label."""
        backing.add(value)
        node = self._store.node(value) if isinstance(value, str) and CODE.fullmatch(value) else None
        if node is not None:
            backing.add(node.label)

    def _check_derivation(
        self, derivation: Derivation, ledger: Ledger, backing: _Backing
    ) -> Violation | None:
        def invalid(detail: str) -> Violation:
            return Violation(Reason.INVALID_DERIVATION, detail)

        query = ledger.queries.get(derivation.result_id)
        if query is None:
            return invalid(f"no query returned the result_id {derivation.result_id}")
        tool, args = query
        if query_id(tool, args) != derivation.result_id:
            return invalid(f"{derivation.result_id} does not match its query")
        try:
            result = self._toolbox.run(tool, args)
        except QueryError as error:
            return invalid(str(error))
        if not result.complete:
            return invalid(f"{tool} returns partial results, which prove no total")
        try:
            actual = compute(derivation, result)
        except ValueError as error:
            return invalid(str(error))
        if actual != derivation.value:
            return Violation(
                Reason.WRONG_DERIVATION,
                f"{derivation.op}({derivation.column}) is {actual:g}, not {derivation.value:g}",
            )
        backing.add(actual)
        if result.absence_of and result.rows:
            backing.proves_absence = True
            backing.absent |= {str(row.cells[result.absence_of]) for row in result.rows}
        elif actual == 0:
            backing.proves_absence = True
            backing.absent |= {str(v) for v in _scalars(args) if CODE.fullmatch(str(v))}
        for value in [*_scalars(args), *derivation.where.values()]:
            self._back_with_value(backing, value)
        return None

    def _check_text(self, text: str, backing: _Backing) -> list[Violation]:
        violations: list[Violation] = []

        def reject(reason: Reason, what: str) -> None:
            violations.append(Violation(reason, f"{what!r} is not backed by the evidence"))

        # Each step blanks out what it has recognised, so that later steps do not see it again.
        def check_codes(match: re.Match[str]) -> str:
            if match[0] not in backing.codes:
                reject(Reason.UNSUPPORTED_ENTITY, match[0])
            return " " * len(match[0])

        def check_dates(match: re.Match[str]) -> str:
            if match[0] not in backing.dates:
                reject(Reason.UNSUPPORTED_DATE, match[0])
            return " " * len(match[0])

        rest = DATE.sub(check_dates, CODE.sub(check_codes, _strip_accents(text)))

        plain = plain_text(rest)
        for phrase in sorted(backing.phrases, key=len, reverse=True):
            found = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")
            rest, plain = _blank(found, rest, plain)
        for match in self._phrases.finditer(plain):
            if not backing.mentions(match[0]):
                reject(Reason.UNSUPPORTED_ENTITY, match[0])
        rest, plain = _blank(self._phrases, rest, plain)

        for match in NUMBER.finditer(rest):
            if _to_number(match[0]) not in backing.numbers:
                reject(Reason.UNSUPPORTED_NUMBER, match[0])
        for word in re.findall(r"[a-z]+", plain):
            if word in NUMBER_WORDS and NUMBER_WORDS[word] not in backing.numbers:
                reject(Reason.UNSUPPORTED_NUMBER, word)

        negated = NEGATION.search(rest) is not None
        if negated and not backing.proves_absence:
            violations.append(
                Violation(Reason.UNPROVEN_NEGATION, "a negative statement needs a count equal to 0")
            )
        if backing.proves_absence and not negated and 0 not in numbers_in(rest):
            violations.append(
                Violation(
                    Reason.UNPROVEN_NEGATION,
                    "the evidence proves an absence but the sentence is affirmative",
                )
            )
        if negated and backing.absent:
            # Proving that B-0009 has no recall says nothing about B-0001.
            kind_of = self._toolbox.ontology.kind_of
            kinds = {kind_of(code) for code in backing.absent}
            violations += [
                Violation(Reason.UNPROVEN_NEGATION, f"the absence is not proven for {code}")
                for code in sorted(set(CODE.findall(text)) - backing.absent)
                if kind_of(code) in kinds
            ]

        for match in CAPITALISED.finditer(rest):
            starts_sentence = re.search(r"(^|[.!?:]\s)\W*$", rest[: match.start()]) is not None
            word = match[0].lower()
            if not starts_sentence and word.rstrip("s") not in self._vocabulary:
                if not backing.mentions(word):
                    reject(Reason.UNSUPPORTED_ENTITY, match[0])
        return violations


class _Backing:
    """Everything the evidence of one claim allows its sentence to say."""

    def __init__(self) -> None:
        self.codes: set[str] = set()
        self.dates: set[str] = set()
        self.numbers: set[float] = set()
        self.phrases: set[str] = set()
        self.proves_absence = False
        self.absent: set[str] = set()  # the entities whose lack of something is proven

    def add(self, value: Value) -> None:
        if isinstance(value, (int, float)):
            self.numbers.add(float(value))
        elif CODE.fullmatch(value):
            self.codes.add(value)
        elif DATE.fullmatch(value):
            self.dates.add(value)
        else:
            self.phrases.add(plain_text(value))

    def mentions(self, phrase: str) -> bool:
        """True if the phrase is, or is part of, something in the evidence.

        "compliant" is not backed by "non compliant".
        """
        pattern = rf"(?<!\w)(?<!non ){re.escape(phrase)}(?!\w)"
        return any(re.search(pattern, allowed) for allowed in self.phrases)


def compute(derivation: Derivation, result: QueryResult) -> float:
    column = derivation.column
    if not result.rows:
        if derivation.op == "count":
            return 0.0
        raise ValueError(f"cannot compute {derivation.op} of an empty result")
    for name in (column, *derivation.where):
        if name not in result.rows[0].cells:
            raise ValueError(f"no column {name}. Known: {', '.join(result.rows[0].cells)}")
    rows = [
        row
        for row in result.rows
        if all(row.cells.get(k) == v for k, v in derivation.where.items())
    ]
    if not rows:
        # A mistyped filter would otherwise prove an absence.
        raise ValueError(
            "no row matches `where`; prove an absence with a query that returns no row"
        )
    if derivation.op == "count":
        return float(len({row.cells[column] for row in rows}))
    values: dict[str, float] = {}
    for row in rows:
        if column not in row.sources:
            raise ValueError(f"column {column} is not numeric")
        values[row.sources[column]] = float(row.cells[column])
    return float({"sum": sum, "min": min, "max": max}[derivation.op](values.values()))


def _scalars(value: Any) -> list[Value]:
    if isinstance(value, dict):
        return [scalar for item in value.values() for scalar in _scalars(item)]
    return [value]


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def plain_text(text: str) -> str:
    """Lower case, no accents, hyphens and underscores as spaces. Keeps the length of `rest`."""
    return re.sub(r"[-_]", " ", _strip_accents(text)).lower()


def _blank(pattern: re.Pattern[str], rest: str, plain: str) -> tuple[str, str]:
    """Blank the matches found in `plain` at the same positions in both strings."""
    for match in list(pattern.finditer(plain)):
        gap = " " * (match.end() - match.start())
        rest = rest[: match.start()] + gap + rest[match.end() :]
        plain = plain[: match.start()] + gap + plain[match.end() :]
    return rest, plain


def _to_number(text: str) -> float:
    if re.fullmatch(r"\d{1,3}(?:[ ,\u00a0\u202f]\d{3})+(?:\.\d+)?", text):
        return float(re.sub(r"[ ,\u00a0\u202f]", "", text))
    return float(text.replace(",", "."))


def numbers_in(text: str) -> set[float]:
    words = {
        float(NUMBER_WORDS[w]) for w in re.findall(r"[a-z]+", text.lower()) if w in NUMBER_WORDS
    }
    return words | {_to_number(m[0]) for m in NUMBER.finditer(text)}
