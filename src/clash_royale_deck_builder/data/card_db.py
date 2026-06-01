"""Card database — load and query cards."""

import json
from pathlib import Path
from typing import Optional

from ..models.card import Card, CardRole, CardType, Rarity


class CardDB:
    """In-memory card database loaded from JSON."""

    def __init__(self, data_path: Optional[Path] = None):
        if data_path is None:
            data_path = (
                Path(__file__).parent.parent.parent.parent / "data" / "cards.json"
            )
        raw = json.loads(data_path.read_text())
        self._cards: list[Card] = [Card(**item) for item in raw]
        self._by_id: dict[str, Card] = {c.id: c for c in self._cards}

    @property
    def cards(self) -> list[Card]:
        return self._cards

    def get(self, card_id: str) -> Optional[Card]:
        return self._by_id.get(card_id)

    def find(self, name: str) -> Optional[Card]:
        """Find card by name (case-insensitive). Exact match first, then partial."""
        if not name or not name.strip():
            return None
        name_lower = name.strip().lower()
        name_clean = name_lower.replace(".", "").replace("-", " ").replace("_", " ")
        # Also try without any separators for compact queries like "xbow"
        name_compact = (
            name_lower.replace(".", "")
            .replace("-", "")
            .replace("_", "")
            .replace(" ", "")
        )

        # Try exact match (cleaned with spaces)
        for c in self._cards:
            c_clean = (
                c.name.lower().replace(".", "").replace("-", " ").replace("_", " ")
            )
            if c_clean == name_clean:
                return c

        # Try compact exact match (no spaces/punctuation)
        for c in self._cards:
            c_compact = (
                c.name.lower()
                .replace(".", "")
                .replace("-", "")
                .replace("_", "")
                .replace(" ", "")
            )
            if c_compact == name_compact:
                return c

        # Fall back to partial match (on cleaned names)
        for c in self._cards:
            c_clean = (
                c.name.lower().replace(".", "").replace("-", " ").replace("_", " ")
            )
            if name_clean in c_clean:
                return c

        # Final fallback: partial compact match
        for c in self._cards:
            c_compact = (
                c.name.lower()
                .replace(".", "")
                .replace("-", "")
                .replace("_", "")
                .replace(" ", "")
            )
            if name_compact in c_compact:
                return c
        return None

    def search(self, query: str) -> list[Card]:
        """Search cards by name (case-insensitive)."""
        if not query or not query.strip():
            return []
        q = query.strip().lower()
        return [c for c in self._cards if q in c.name.lower()]

    def filter(
        self,
        *,
        rarity: Optional[Rarity] = None,
        card_type: Optional[CardType] = None,
        role: Optional[CardRole] = None,
        max_elixir: Optional[int] = None,
        min_elixir: Optional[int] = None,
        hits_air: Optional[bool] = None,
        evolution: Optional[bool] = None,
    ) -> list[Card]:
        """Filter cards by criteria."""
        results = self._cards
        if rarity:
            results = [c for c in results if c.rarity == rarity]
        if card_type:
            results = [c for c in results if c.type == card_type]
        if role:
            results = [c for c in results if role in c.roles]
        if max_elixir is not None:
            results = [c for c in results if c.elixir <= max_elixir]
        if min_elixir is not None:
            results = [c for c in results if c.elixir >= min_elixir]
        if hits_air is not None:
            results = [c for c in results if c.hits_air == hits_air]
        if evolution is not None:
            results = [c for c in results if c.evolution == evolution]
        return results

    def with_role(self, role: CardRole) -> list[Card]:
        return [c for c in self._cards if role in c.roles]

    def win_conditions(self) -> list[Card]:
        return self.with_role(CardRole.WIN_CONDITION)

    def tank_killers(self) -> list[Card]:
        return self.with_role(CardRole.TANK_KILLER)

    def anti_air(self) -> list[Card]:
        return [c for c in self._cards if c.hits_air]

    def splash(self) -> list[Card]:
        return self.with_role(CardRole.SPLASH)

    def spells(self) -> list[Card]:
        return [c for c in self._cards if c.is_spell]

    def buildings(self) -> list[Card]:
        return [c for c in self._cards if c.is_building]

    def cycle_cards(self) -> list[Card]:
        return self.with_role(CardRole.CYCLE)


# Singleton instance
try:
    db = CardDB()
except (FileNotFoundError, json.JSONDecodeError) as e:
    import sys

    print(f"ERROR: Could not load card database: {e}", file=sys.stderr)
    print("Run: cr-deck info  # to check installation", file=sys.stderr)
    sys.exit(1)
