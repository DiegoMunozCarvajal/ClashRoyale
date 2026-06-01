"""Deck building rules and validation."""

from ..models.card import Card, CardRole, CardType, Rarity
from ..models.deck import Deck, DeckReport, DeckValidationError
from ..data.card_db import db


# ── Hard constraints ──────────────────────────────────────────


def check_card_count(deck: Deck) -> list[DeckValidationError]:
    errors = []
    if len(deck.cards) == 0:
        return errors  # Empty deck, other checks skipped
    if len(deck.cards) != 8:
        errors.append(
            DeckValidationError(
                code="card_count",
                message=f"Deck must have exactly 8 cards, got {len(deck.cards)}.",
            )
        )
    return errors


def check_win_condition(deck: Deck) -> list[DeckValidationError]:
    errors = []
    wc = deck.win_conditions
    if len(wc) == 0:
        errors.append(
            DeckValidationError(
                code="no_win_condition",
                message="Deck needs at least 1 win condition card.",
                severity="error",
            )
        )
    elif len(wc) > 2:
        errors.append(
            DeckValidationError(
                code="too_many_win_conditions",
                message=f"Deck has {len(wc)} win conditions. Recommended: 1-2.",
                severity="warning",
            )
        )
    return errors


def check_anti_air(deck: Deck) -> list[DeckValidationError]:
    aa = deck.anti_air_cards
    if len(aa) < 2:
        return [
            DeckValidationError(
                code="weak_anti_air",
                message=f"Only {len(aa)} anti-air card(s). Need at least 2.",
                severity="warning",
            )
        ]
    return []


def check_tank_killer(deck: Deck) -> list[DeckValidationError]:
    tk = deck.tank_killers
    if len(tk) == 0:
        return [
            DeckValidationError(
                code="no_tank_killer",
                message="No tank killer. Deck vulnerable to heavy tanks.",
                severity="error",
            )
        ]
    return []


def check_splash(deck: Deck) -> list[DeckValidationError]:
    splash = deck.splash_cards
    if len(splash) == 0:
        return [
            DeckValidationError(
                code="no_splash",
                message="No splash damage. Swarms will overrun you.",
                severity="error",
            )
        ]
    return []


def check_spells(deck: Deck) -> list[DeckValidationError]:
    errors = []
    spells = deck.spells
    spell_roles: set[CardRole] = set()
    for s in spells:
        for r in s.roles:
            spell_roles.add(r)

    has_small = any(r in spell_roles for r in (CardRole.SPELL_SMALL,)) or any(
        s.elixir <= 3 for s in spells
    )
    has_big = any(
        r in spell_roles for r in (CardRole.SPELL_MEDIUM, CardRole.SPELL_HEAVY)
    ) or any(s.elixir >= 4 for s in spells)

    if not has_small:
        errors.append(
            DeckValidationError(
                code="no_small_spell",
                message="No small spell (2-3 elixir). Need one for swarm/cycle defense.",
                severity="warning",
            )
        )
    if not has_big:
        errors.append(
            DeckValidationError(
                code="no_big_spell",
                message="No medium/heavy spell (4+ elixir). Harder to finish games or counter pushes.",
                severity="warning",
            )
        )
    return errors


def check_heavy_cards(deck: Deck) -> list[DeckValidationError]:
    heavy = [c for c in deck.cards if c.elixir >= 6]
    if len(heavy) > 1:
        return [
            DeckValidationError(
                code="too_heavy",
                message=f"{len(heavy)} cards cost 6+ elixir. Max 1 recommended.",
                severity="warning",
            )
        ]
    return []


def check_cycle_cards(deck: Deck) -> list[DeckValidationError]:
    cycle = deck.cycle_cards
    if len(cycle) < 2:
        # Also check for cheap cards (1-2 elixir) not tagged as cycle
        cheap = [c for c in deck.cards if c.elixir <= 2]
        if len(cheap) < 2:
            return [
                DeckValidationError(
                    code="no_cycle",
                    message="No cheap cycle cards (1-2 elixir). Deck may be slow to rotate.",
                    severity="warning",
                )
            ]
    return []


def check_avg_elixir(deck: Deck) -> list[DeckValidationError]:
    avg = deck.avg_elixir
    if avg < 2.5:
        return [
            DeckValidationError(
                code="too_cheap",
                message=f"Average elixir {avg:.1f} is very low. May lack punch.",
                severity="warning",
            )
        ]
    if avg > 4.5:
        return [
            DeckValidationError(
                code="too_expensive",
                message=f"Average elixir {avg:.1f} is too high. Vulnerable to cycle decks.",
                severity="error",
            )
        ]
    if avg > 4.0:
        return [
            DeckValidationError(
                code="expensive",
                message=f"Average elixir {avg:.1f}. Consider lowering to 3.3-4.0 for better cycle.",
                severity="warning",
            )
        ]
    return []


def check_synergy(deck: Deck) -> list[DeckValidationError]:
    """Check how many cards have synergy with the win condition."""
    wc_ids = {c.id for c in deck.win_conditions}
    deck_ids = {c.id for c in deck.cards}
    synergy_count = 0
    for c in deck.cards:
        if any(s in deck_ids for s in c.synergies):
            synergy_count += 1
    # Each synergy relationship counts for 2 cards
    if synergy_count < 4:
        return [
            DeckValidationError(
                code="low_synergy",
                message="Few card synergies found. Cards may not work well together.",
                severity="warning",
            )
        ]
    return []


def check_evolutions(deck: Deck) -> list[DeckValidationError]:
    """Validate evolution slots: max 2 evos, no base+evo in same deck."""
    errors = []
    evos = [c for c in deck.cards if c.is_evolution]
    base_ids: set[str] = set()

    for c in deck.cards:
        bid = c.base_card_id
        if bid in base_ids:
            errors.append(
                DeckValidationError(
                    code="duplicate_card",
                    message=f"Cannot have both {c.name} and its base/evo version in the same deck.",
                    severity="error",
                )
            )
        base_ids.add(bid)

    if len(evos) > 2:
        errors.append(
            DeckValidationError(
                code="too_many_evos",
                message=f"Deck has {len(evos)} evolutions. Maximum 2 allowed.",
                severity="error",
            )
        )
    elif 0 < len(evos) < 2:
        errors.append(
            DeckValidationError(
                code="one_evo",
                message=f"Deck has only {len(evos)} evolution(s). 2 recommended for competitive play.",
                severity="warning",
            )
        )

    return errors


# ── Run all checks ───────────────────────────────────────────

ALL_CHECKS = [
    check_card_count,
    check_win_condition,
    check_anti_air,
    check_tank_killer,
    check_splash,
    check_spells,
    check_heavy_cards,
    check_cycle_cards,
    check_avg_elixir,
    check_evolutions,
    check_synergy,
]


def validate_deck(deck: Deck) -> DeckReport:
    """Run all rule checks on a deck and return a report."""
    errors: list[DeckValidationError] = []
    warnings: list[DeckValidationError] = []

    for check in ALL_CHECKS:
        for result in check(deck):
            if result.severity == "error":
                errors.append(result)
            else:
                warnings.append(result)

    is_valid = len(errors) == 0
    return DeckReport(
        is_valid=is_valid,
        errors=errors,
        warnings=warnings,
        avg_elixir=deck.avg_elixir,
    )


def determine_archetype(deck: Deck) -> str:
    """Guess the deck archetype based on win conditions and avg elixir."""
    wc_names = [c.name for c in deck.win_conditions]
    avg = deck.avg_elixir

    siege_wc = {"X-Bow", "Mortar", "Evo Mortar"}
    beatdown_wc = {"Golem", "Lava Hound", "Elixir Golem", "Electro Giant"}
    cycle_wc = {
        "Hog Rider",
        "Miner",
        "Goblin Barrel",
        "Wall Breakers",
        "Skeleton Barrel",
        "Evo Wall Breakers",
    }

    wc_set = set(wc_names)

    if wc_set & siege_wc:
        return "Siege"
    if wc_set & beatdown_wc:
        return "Beatdown"
    if wc_set & cycle_wc and avg < 3.3:
        return "Cycle"
    if avg <= 3.5:
        return "Control / Tempo"
    return "Beatdown"
