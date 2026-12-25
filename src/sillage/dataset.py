"""Deterministic synthetic dataset. All companies, stores and incidents are invented.

One incident is planted: raw lot L-0007 is contaminated, and recall R-001 targets only part of the
batches it went into. Finding the uncovered batches needs several hops and a proof of absence.
"""

from __future__ import annotations

import random
from datetime import date, timedelta

from .model import Edge, Graph, Node

CONTAMINATED_LOT = "L-0007"

SUPPLIERS = [
    ("Halieutica Nord", "Boulogne", "France"),
    ("Ferme des Arpents", "Rennes", "France"),
    ("Oliveraie Zitouna", "Sfax", "Tunisia"),
    ("Moulins Kerbrat", "Quimper", "France"),
    ("Agrumes Cap Bon", "Nabeul", "Tunisia"),
    ("Lacteos Miraval", "Oviedo", "Spain"),
    ("Nordfisk Handel", "Bergen", "Norway"),
    ("Spezie Valtorta", "Bari", "Italy"),
]
INGREDIENTS = [
    ("smoked salmon", "fish"),
    ("tuna loin", "fish"),
    ("wheat flour", "gluten"),
    ("fresh cream", "milk"),
    ("goat cheese", "milk"),
    ("olive oil", "none"),
    ("lemon juice", "none"),
    ("black pepper", "none"),
    ("sesame paste", "sesame"),
    ("egg powder", "egg"),
]
PLANTS = [("Atelier Garonne", "Bordeaux"), ("Atelier Medina", "Tunis"), ("Atelier Loire", "Nantes")]
PRODUCTS = [
    ("Salmon Quiche", 12, ("smoked salmon", "wheat flour", "fresh cream")),
    ("Tuna Wrap", 5, ("tuna loin", "wheat flour", "lemon juice")),
    ("Salmon Blinis", 9, ("smoked salmon", "wheat flour", "egg powder")),
    ("Goat Cheese Tart", 14, ("goat cheese", "wheat flour", "olive oil")),
    ("Lemon Hummus", 21, ("sesame paste", "lemon juice", "olive oil")),
    ("Pepper Cream Dip", 18, ("fresh cream", "black pepper", "olive oil")),
]
STORE_NAMES = ["Epicerie Voltaire", "Marche Bleu", "Comptoir Sidi", "Halle Verte", "Panier Royal"]
STORE_CITIES = ["Paris", "Lyon", "Tunis", "Lille", "Sousse"]
ANALYTES = [("Listeria monocytogenes", 100), ("Salmonella", 10), ("Histamine", 200)]
UNITS = {"Listeria monocytogenes": "CFU/g", "Salmonella": "CFU/g", "Histamine": "mg/kg"}


def build_graph(seed: int = 7) -> Graph:
    rng = random.Random(seed)
    graph = Graph()
    start = date(2026, 3, 2)

    def add(key: str, kind: str, **properties) -> str:
        graph.nodes.append(Node(key, kind, properties))
        return key

    def link(source: str, predicate: str, target: str, **properties) -> None:
        graph.edges.append(Edge(source, predicate, target, properties))

    suppliers = [
        add(f"SUP-{i:02}", "Supplier", name=n, city=c, country=k)
        for i, (n, c, k) in enumerate(SUPPLIERS, 1)
    ]
    ingredients = {
        n: add(f"ING-{i:02}", "Ingredient", name=n, allergen=a)
        for i, (n, a) in enumerate(INGREDIENTS, 1)
    }
    plants = [add(f"PLT-{i}", "Plant", name=n, city=c) for i, (n, c) in enumerate(PLANTS, 1)]
    products = [
        (add(f"PRD-{i:02}", "Product", name=n, shelf_life_days=d), recipe)
        for i, (n, d, recipe) in enumerate(PRODUCTS, 1)
    ]
    stores = [
        add(f"ST-{i:03}", "Store", name=f"{name} {city}", city=city)
        for i, (name, city) in enumerate(
            ((name, city) for name in STORE_NAMES for city in STORE_CITIES), 1
        )
    ]

    # Raw lots: every ingredient gets six; L-0007 is always smoked salmon.
    names = list(ingredients)
    lots: dict[str, list[str]] = {name: [] for name in names}
    for i in range(60):
        name = "smoked salmon" if i == 6 else names[i % len(names)]
        if i == 0:
            name = "lemon juice"  # keeps six lots per ingredient after the line above
        key = add(
            f"L-{i + 1:04}",
            "RawLot",
            received_on=(start + timedelta(days=i // 3)).isoformat(),
            quantity_kg=rng.randrange(200, 900, 5),
        )
        lots[name].append(key)
        link(key, "OF_INGREDIENT", ingredients[name])
        link(rng.choice(suppliers), "SUPPLIED", key)

    # Lab tests: the planted failure, plus two unrelated failures as distractors.
    planted = {
        (CONTAMINATED_LOT, "Listeria monocytogenes"): 1450,
        ("L-0022", "Histamine"): 265,
        ("L-0041", "Salmonella"): 38,
    }
    test_id = 0
    for i in range(1, 61):
        lot = f"L-{i:04}"
        for analyte, limit in ANALYTES:
            if (lot, analyte) not in planted and rng.random() < 0.45:
                continue
            test_id += 1
            value = planted.get((lot, analyte), rng.randrange(0, limit // 2))
            key = add(
                f"T-{test_id:04}",
                "LabTest",
                analyte=analyte,
                value=value,
                limit=limit,
                unit=UNITS[analyte],
                sampled_on=(start + timedelta(days=(i - 1) // 3 + 1)).isoformat(),
                verdict="non_compliant" if value > limit else "compliant",
            )
            link(key, "TESTED_ON", lot)

    # Batches: the first salmon batches all draw on the contaminated lot.
    exposed: list[str] = []
    shipment_id = 0
    for i in range(1, 73):
        product, recipe = products[(i - 1) % len(products)]
        produced = start + timedelta(days=22 + i // 4)
        batch = add(
            f"B-{i:04}",
            "Batch",
            produced_on=produced.isoformat(),
            units=rng.randrange(800, 3000, 20),
        )
        link(batch, "OF_PRODUCT", product)
        link(batch, "MADE_AT", rng.choice(plants))
        for ingredient in recipe:
            if ingredient == "smoked salmon" and len(exposed) < 5:
                lot = CONTAMINATED_LOT
                exposed.append(batch)
            else:
                clean = [k for k in lots[ingredient] if k != CONTAMINATED_LOT]
                lot = rng.choice(clean)
            link(lot, "USED_IN", batch, quantity_kg=rng.randrange(20, 120))
        for store in rng.sample(stores, rng.randint(2, 4)):
            shipment_id += 1
            shipment = add(
                f"S-{shipment_id:04}",
                "Shipment",
                shipped_on=(produced + timedelta(days=rng.randint(1, 3))).isoformat(),
            )
            link(shipment, "CARRIED", batch, units=rng.randrange(60, 260, 5))
            link(shipment, "DELIVERED_TO", store)

    recall = add(
        "R-001", "Recall", opened_on="2026-04-02", reason="Listeria monocytogenes in smoked salmon"
    )
    for batch in exposed[:3]:
        link(recall, "TARGETS", batch)
    other = add("R-002", "Recall", opened_on="2026-04-09", reason="Undeclared sesame allergen")
    link(other, "TARGETS", "B-0011")
    return graph
