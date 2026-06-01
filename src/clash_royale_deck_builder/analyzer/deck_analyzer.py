"""Analyze a player's current deck."""

from typing import Optional

from ..models.card import Card, CardRole
from ..models.deck import Deck, DeckReport
from ..builder.rules import validate_deck, determine_archetype, ALL_CHECKS
from ..builder.scorer import score_deck
from ..data.card_db import db
from ..api.client import ClashRoyaleClient, PlayerAPI


class DeckAnalyzer:
    """Analyze a deck and suggest improvements."""

    def __init__(self, api_client: Optional[ClashRoyaleClient] = None):
        self.api = api_client

    def analyze_player(self, player_tag: str) -> tuple[PlayerAPI, DeckReport]:
        """Fetch a player's current deck from the API and analyze it."""
        if not self.api:
            raise ValueError("API client required. Set CLASH_ROYALE_API_KEY env var.")
        player = self.api.get_player(player_tag)
        deck = self._deck_from_api(player.current_deck)
        report = self.analyze_deck(deck)
        return player, report

    def analyze_deck(self, deck: Deck) -> DeckReport:
        """Analyze a deck and return a complete report."""
        report = validate_deck(deck)
        report.score = score_deck(deck)
        report.archetype = determine_archetype(deck)
        report.summary = self._summarize(report)
        return report

    def _deck_from_api(self, api_cards: list[dict]) -> Deck:
        """Convert API card list to Deck model."""
        cards: list[Card] = []
        for item in api_cards:
            card_id = (
                item.get("name", "")
                .lower()
                .replace(" ", "_")
                .replace(".", "")
                .replace("-", "_")
            )
            card = db.get(card_id)
            if card:
                cards.append(card)
            else:
                # Try to find by name
                card = db.find(item.get("name", ""))
                if card:
                    cards.append(card)
        return Deck(cards=cards)

    def _summarize(self, report: DeckReport) -> str:
        """Generate a summary string for the report."""
        parts = []
        if report.is_valid:
            parts.append("✅ Deck passes all hard rules")
        else:
            parts.append(f"❌ Deck has {len(report.errors)} critical issue(s)")

        if report.warnings:
            parts.append(f"⚠️  {len(report.warnings)} warning(s)")

        parts.append(f"Score: {report.score:.1f}/100")
        parts.append(f"Archetype: {report.archetype}")
        parts.append(f"Avg Elixir: {report.avg_elixir:.1f}")
        return " | ".join(parts)

    def suggest_improvements(self, deck: Deck) -> list[str]:
        """Suggest specific card swaps to improve the deck."""
        suggestions: list[str] = []
        report = validate_deck(deck)

        for err in report.errors:
            if err.code == "no_win_condition":
                wc = db.win_conditions()[:5]
                names = ", ".join(c.name for c in wc)
                suggestions.append(f"Add a win condition. Options: {names}")
            elif err.code == "no_tank_killer":
                tk = db.tank_killers()[:5]
                names = ", ".join(c.name for c in tk)
                suggestions.append(f"Add a tank killer. Options: {names}")
            elif err.code == "no_splash":
                sp = db.splash()[:5]
                names = ", ".join(c.name for c in sp)
                suggestions.append(f"Add splash damage. Options: {names}")

        for w in report.warnings:
            if w.code == "weak_anti_air":
                aa = db.anti_air()[:5]
                names = ", ".join(c.name for c in aa)
                suggestions.append(f"Add anti-air. Options: {names}")
            elif w.code == "no_small_spell":
                ss = [c for c in db.spells() if c.elixir <= 3][:5]
                names = ", ".join(c.name for c in ss)
                suggestions.append(f"Add a small spell. Options: {names}")
            elif w.code == "no_big_spell":
                bs = [c for c in db.spells() if c.elixir >= 4][:5]
                names = ", ".join(c.name for c in bs)
                suggestions.append(f"Add a medium/heavy spell. Options: {names}")
            elif w.code == "too_expensive":
                suggestions.append(
                    "Lower average elixir: swap a heavy card (6+) for a cheaper one (2-3 elixir)."
                )
            elif w.code == "no_cycle":
                cy = db.cycle_cards()[:5]
                names = ", ".join(c.name for c in cy)
                suggestions.append(f"Add cycle cards (1-2 elixir). Options: {names}")

        return suggestions
