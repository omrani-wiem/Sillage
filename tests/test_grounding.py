import pytest

from sillage.answer import Claim, Derivation
from sillage.grounding import Ledger, Reason, Verifier
from sillage.tools import Toolbox


@pytest.fixture(scope="module")
def verifier(store):
    return Verifier(store)


@pytest.fixture(scope="module")
def results(store):
    box = Toolbox(store)
    return {
        "lot": box.get_entity("L-0007"),
        "trace": box.trace_forward("L-0007"),
        "tests": box.lab_tests(lot="L-0007", verdict="non_compliant"),
        "no_recall": box.list_relations("B-0009", "TARGETS"),
        "supplier": box.list_relations("L-0007", "SUPPLIED"),
        "search": box.search_entities("salmon"),
    }


@pytest.fixture(scope="module")
def ledger(results):
    book = Ledger()
    for result in results.values():
        book.record(result.payload())
    return book


def reasons(verifier, ledger, text, evidence=(), *derivations):
    claim = Claim(text=text, evidence=list(evidence), derivations=list(derivations))
    return {v.reason for v in verifier.check(claim, ledger)}


def test_accepts_a_proven_measurement_in_several_wordings(verifier, ledger, results):
    facts = results["tests"].rows[0].facts
    for text in (
        "Lot L-0007 is non-compliant for Listeria monocytogenes: 1450 CFU/g for a limit of 100.",
        "Lot L-0007 contained 1,450 CFU/g of Listeria monocytogenes.",
        "Le lot L-0007 contenait 1 450 CFU/g de Listeria monocytogenes (limite : 100).",
    ):
        assert reasons(verifier, ledger, text, facts) == set()


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("Lot L-0007 contained 1451 CFU/g.", Reason.UNSUPPORTED_NUMBER),
        ("Lot L-0007 is compliant.", Reason.UNSUPPORTED_ENTITY),
        ("Lot L-0008 contained 1450 CFU/g.", Reason.UNSUPPORTED_ENTITY),
        ("Lot L-0007 contained 1450 CFU/g of Salmonella.", Reason.UNSUPPORTED_ENTITY),
        ("Lot L-0007 was sold by the firm Delacroix.", Reason.UNSUPPORTED_ENTITY),
        ("Lot L-0007 was sampled on 2026-01-01.", Reason.UNSUPPORTED_DATE),
        ("Lot L-0007 failed eleven tests.", Reason.UNSUPPORTED_NUMBER),
        ("Lot L-0007 was not tested.", Reason.UNPROVEN_NEGATION),
    ],
)
def test_rejects_anything_the_evidence_does_not_say(verifier, ledger, results, text, reason):
    assert reason in reasons(verifier, ledger, text, results["tests"].rows[0].facts)


def test_evidence_must_exist_and_have_been_retrieved(verifier, ledger):
    text = "Lot L-0007 was received."
    assert reasons(verifier, ledger, text) == {Reason.UNSOURCED}
    assert Reason.UNKNOWN_FACT in reasons(verifier, ledger, text, ["L-0007#colour"])
    # A real fact, but the agent guessed its id instead of reading it.
    assert Reason.NOT_RETRIEVED in reasons(verifier, ledger, text, ["L-0008#received_on"])


def test_counts_are_recomputed_from_the_graph(verifier, ledger, results):
    stores = {row.cells["store"] for row in results["trace"].rows}
    right = Derivation(op="count", result_id=results["trace"].id, column="store", value=len(stores))
    text = "Goods made from lot L-0007 reached {} stores."
    assert reasons(verifier, ledger, text.format(len(stores)), [], right) == set()
    wrong = right.model_copy(update={"value": len(stores) + 1})
    assert Reason.WRONG_DERIVATION in reasons(
        verifier, ledger, text.format(len(stores) + 1), [], wrong
    )
    assert Reason.UNSUPPORTED_NUMBER in reasons(verifier, ledger, text.format(99), [], right)


def test_absence_needs_an_empty_complete_query(verifier, ledger, results):
    def zero(name, column, **where):
        return Derivation(
            op="count", result_id=results[name].id, column=column, value=0, where=where
        )

    text = "No recall targets batch B-0009."
    assert reasons(verifier, ledger, text, [], zero("no_recall", "source")) == set()
    affirmative = "Batch B-0009 is covered by a recall."
    assert Reason.UNPROVEN_NEGATION in reasons(
        verifier, ledger, affirmative, [], zero("no_recall", "source")
    )
    assert Reason.INVALID_DERIVATION in reasons(
        verifier, ledger, text, [], zero("trace", "store", batch="B-0009x")
    )
    assert Reason.INVALID_DERIVATION in reasons(verifier, ledger, text, [], zero("search", "key"))
    unseen = Derivation(op="count", result_id="Q-0000000000", column="source", value=0)
    assert Reason.INVALID_DERIVATION in reasons(verifier, ledger, text, [], unseen)


def test_a_label_is_backed_by_its_relation(verifier, ledger, results, store):
    row = results["supplier"].rows[0]
    name = store.node(row.cells["source"]).label
    assert reasons(verifier, ledger, f"{name} supplied lot L-0007.", row.facts) == set()
    other = next(n.label for n in store.find_nodes("Supplier", {}) if n.label != name)
    assert Reason.UNSUPPORTED_ENTITY in reasons(
        verifier, ledger, f"{other} supplied lot L-0007.", row.facts
    )


def test_an_absence_proves_nothing_about_another_entity(verifier, store):
    """B-0009 has no recall. B-0001 has one, whatever the evidence says about B-0009."""
    box, book = Toolbox(store), Ledger()
    single = box.list_relations("B-0009", "TARGETS")
    listing = box.batches_without_recall("L-0007")
    used = box.list_relations("L-0007", "USED_IN")
    for result in (single, listing, used):
        book.record(result.payload())
    assert {row.cells["batch"] for row in listing.rows} == {"B-0009", "B-0013"}
    zero = Derivation(op="count", result_id=single.id, column="source", value=0)
    two = Derivation(op="count", result_id=listing.id, column="batch", value=2)
    evidence = [row.facts[0] for row in used.rows]
    for proof, text in ((zero, "Batch B-0009 is"), (two, "Batches B-0009 and B-0013 are")):
        assert reasons(verifier, book, f"{text} not covered by a recall.", evidence, proof) == set()
        for false in ("Batch B-0001 is not covered by a recall.", f"{text} covered by a recall."):
            assert Reason.UNPROVEN_NEGATION in reasons(verifier, book, false, evidence, proof)


def test_a_failed_test_must_be_a_test_of_that_lot(verifier, store):
    """The model once said that L-0043 failed for Salmonella, citing its compliant test."""
    box, book = Toolbox(store), Ledger()
    tests = box.lab_tests()
    book.record(tests.payload())

    def facts(lot, analyte):
        return next(
            r.facts for r in tests.rows if (r.cells["lot"], r.cells["analyte"]) == (lot, analyte)
        )

    good, bad = facts("L-0043", "Salmonella"), facts("L-0041", "Salmonella")
    for false in ("L-0043 failed a lab test for Salmonella.", "L-0043 exceeded the limit."):
        assert Reason.WRONG_VERDICT in reasons(verifier, book, false, good)
        assert Reason.WRONG_VERDICT in reasons(verifier, book, false, [*good, *bad])
    both = "L-0041 and L-0043 failed a lab test for Salmonella."
    assert Reason.WRONG_VERDICT in reasons(verifier, book, both, [*good, *bad])
    assert reasons(verifier, book, "L-0041 failed a lab test for Salmonella.", bad) == set()
    assert reasons(verifier, book, "L-0043 passed a lab test for Salmonella.", good) == set()
    # Failing one test does not mean failing another.
    other = [*facts("L-0007", "Listeria monocytogenes"), *facts("L-0007", "Salmonella")]
    text = "L-0007 failed a lab test for Salmonella."
    assert Reason.WRONG_VERDICT in reasons(verifier, book, text, other)
