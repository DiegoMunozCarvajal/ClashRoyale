"""Deck model."""

from pydantic import BaseModel, computed_field

from .card import Card, CardRole


class DeckValidationError(BaseModel):
    """A single validation failure for a deck."""

    code: str
    message: str
    severity: str = "error"  # error | warning


class DeckReport(BaseModel):
    """Full analysis report for a deck."""

    is_valid: bool
    errors: list[DeckValidationError] = []
    warnings: list[DeckValidationError] = []
    score: float = 0.0
    avg_elixir: float = 0.0
    archetype: str = "unknown"
    summary: str = ""


class Deck(BaseModel):
    """A Clash Royale deck of 8 cards."""

    cards: list[Card]

    @computed_field
    @property
    def avg_elixir(self) -> float:
        if not self.cards:
            return 0.0
        return sum(c.elixir for c in self.cards) / len(self.cards)

    @computed_field
    @property
    def elixir_distribution(self) -> dict[int, int]:
        dist: dict[int, int] = {}
        for c in self.cards:
            dist[c.elixir] = dist.get(c.elixir, 0) + 1
        return dict(sorted(dist.items()))

    def count_role(self, role: CardRole) -> int:
        return sum(1 for c in self.cards if role in c.roles)

    def count_type(self, card_type: str) -> int:
        return sum(1 for c in self.cards if c.type == card_type)

    @property
    def win_conditions(self) -> list[Card]:
        return [c for c in self.cards if c.is_win_condition]

    @property
    def spells(self) -> list[Card]:
        return [c for c in self.cards if c.is_spell]

    @property
    def buildings(self) -> list[Card]:
        return [c for c in self.cards if c.is_building]

    @property
    def anti_air_cards(self) -> list[Card]:
        return [c for c in self.cards if c.hits_air]

    @property
    def tank_killers(self) -> list[Card]:
        return [c for c in self.cards if c.is_tank_killer]

    @property
    def splash_cards(self) -> list[Card]:
        return [c for c in self.cards if c.is_splash]

    @property
    def cycle_cards(self) -> list[Card]:
        return [c for c in self.cards if CardRole.CYCLE in c.roles]
