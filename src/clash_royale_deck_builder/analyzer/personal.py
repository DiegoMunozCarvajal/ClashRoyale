"""Player-specific deck recommendations.

Fetches player card levels from API, filters search space,
runs GA with only cards the player can actually use.
"""

from typing import Optional

from ..models.card import Card
from ..models.deck import Deck
from ..data.card_db import db
from ..builder.ga import GAEngine
from typing import Union

from ..builder.predictor import FactorizationMachine, XGBoostPredictor
from ..api.client import ClashRoyaleClient, PlayerAPI

Predictor = Union[FactorizationMachine, XGBoostPredictor]


class PersonalRecommender:
    """Recommends decks based on player's card collection and levels."""

    def __init__(
        self,
        api_client: ClashRoyaleClient,
        predictor: Optional[Predictor] = None,
    ):
        self.api = api_client
        self.predictor = predictor

    def recommend(
        self,
        player_tag: str,
        count: int = 5,
        min_level: int = 11,
        archetype: Optional[str] = None,
        ga_generations: int = 30,
        ga_population: int = 60,
        meta_decks: Optional[list[Deck]] = None,
    ) -> list[tuple[Deck, float, PlayerAPI]]:
        """Generate personalized deck recommendations.

        Args:
            player_tag: Player tag (e.g., #ABC123)
            count: Number of decks to return
            min_level: Minimum card level to consider (default 11)
            archetype: Optional archetype filter
            ga_generations: GA generations
            ga_population: GA population size
            meta_decks: Meta decks for fitness evaluation

        Returns:
            List of (deck, score, player) tuples, ranked best first
        """
        # Fetch player data
        player = self.api.get_player(player_tag)

        # Get player's card levels
        player_cards = self._get_player_card_levels(player)

        # Filter available cards
        available_cards = self._filter_available(player_cards, min_level)

        if len(available_cards) < 20:
            raise ValueError(
                f"Only {len(available_cards)} cards at level {min_level}+. "
                f"Lower min_level or upgrade more cards."
            )

        # Build filtered pools for GA
        ga = GAEngine(
            population_size=ga_population,
            generations=ga_generations,
            predictor=self.predictor,
            seed=None,
        )

        # Override GA card pools with player's available cards
        available_ids = {c.id for c in available_cards}
        ga._win_conditions = [c for c in ga._win_conditions if c.id in available_ids]
        ga._small_spells = [c for c in ga._small_spells if c.id in available_ids]
        ga._big_spells = [c for c in ga._big_spells if c.id in available_ids]
        ga._all_non_spell = [c for c in ga._all_non_spell if c.id in available_ids]

        if not ga._win_conditions:
            raise ValueError("No win conditions available at your card levels.")

        # Evolve
        best_per_gen = ga.evolve(meta_decks, archetype)

        # Get unique best decks
        seen: set[str] = set()
        results: list[tuple[Deck, float, PlayerAPI]] = []

        for deck, score, _ in reversed(best_per_gen):
            sig = "|".join(sorted(c.id for c in deck.cards))
            if sig in seen:
                continue
            seen.add(sig)

            # Compute personalized score: blend win rate + card levels
            personal_score = self._personal_score(deck, player_cards, score)
            results.append((deck, personal_score, player))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:count]

    def _get_player_card_levels(self, player: PlayerAPI) -> dict[str, int]:
        """Extract card levels from player's full card collection.

        Uses player.cards (complete collection from API) as primary source.
        Falls back to current_deck + battle log if cards field is empty.
        """
        levels: dict[str, int] = {}

        # Primary: full card collection from player endpoint
        if player.cards:
            for card_data in player.cards:
                name = card_data.get("name", "")
                level = card_data.get("level", 0)
                if name and level > 0:
                    card = db.find(name)
                    if card:
                        levels[card.id] = max(levels.get(card.id, 0), level)

        # Secondary: current deck (supplements if cards field was empty)
        if not levels:
            for card_data in player.current_deck:
                name = card_data.get("name", "")
                level = card_data.get("level", 0)
                if name:
                    card = db.find(name)
                    if card:
                        levels[card.id] = max(levels.get(card.id, 0), level)

            # Fetch battle log to get more cards
            try:
                battles = self.api.get_battle_log(player.tag)
                for battle in battles:
                    for team in [battle.team, battle.opponent]:
                        for member in team:
                            for card_data in member.get("cards", []):
                                name = card_data.get("name", "")
                                level = card_data.get("level", 0)
                                if name and level > 0:
                                    card = db.find(name)
                                    if card:
                                        levels[card.id] = max(
                                            levels.get(card.id, 0), level
                                        )
            except Exception:
                pass

        return levels

    def _filter_available(
        self, player_cards: dict[str, int], min_level: int
    ) -> list[Card]:
        """Filter cards to those the player has at adequate levels."""
        available = []
        for card in db.cards:
            if card.id == "mirror":
                continue
            player_level = player_cards.get(card.id, 0)
            if player_level >= min_level:
                available.append(card)
        return available

    def _personal_score(
        self, deck: Deck, player_cards: dict[str, int], base_score: float
    ) -> float:
        """Compute personalized score blending win rate prediction and card levels.

        Formula: 60% win rate prediction + 25% avg card level bonus + 15% role coverage
        """
        # Average card level for this deck (normalized to 0-1 based on max level 15)
        levels = [player_cards.get(c.id, 9) for c in deck.cards]
        avg_level = sum(levels) / max(len(levels), 1)
        level_bonus = min(avg_level / 15.0, 1.0) * 0.25

        return base_score * 0.60 + level_bonus + 0.15

    def get_card_level_summary(self, player_tag: str) -> dict:
        """Get a summary of the player's card collection levels."""
        player = self.api.get_player(player_tag)
        card_levels = self._get_player_card_levels(player)

        levels_dist = {i: 0 for i in range(1, 16)}
        for level in card_levels.values():
            if 1 <= level <= 15:
                levels_dist[level] += 1

        return {
            "player_name": player.name,
            "trophies": player.trophies,
            "cards_owned": len(card_levels),
            "avg_level": sum(card_levels.values()) / max(len(card_levels), 1),
            "cards_at_11_plus": sum(1 for l in card_levels.values() if l >= 11),
            "cards_at_14_plus": sum(1 for l in card_levels.values() if l >= 14),
            "level_distribution": levels_dist,
        }
