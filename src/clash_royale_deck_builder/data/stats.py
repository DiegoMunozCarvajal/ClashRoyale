"""Stats computation engine — card usage, win rates, pair synergies, meta analysis.

All stats computed from local SQLite battle database. Results cached as JSON
for fast loading without re-querying.
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import Optional

from ..data.card_db import db as card_db
from ..data.database import BattleDB

CACHE_PATH = Path(__file__).parent.parent.parent.parent / "data" / "meta_cache.json"


class CardStat:
    """Computed stat for a single card."""

    def __init__(self, card_id: str):
        self.card_id = card_id
        self.appearances = 0
        self.wins = 0
        self.total_elixir_in_decks = 0.0

    @property
    def usage_rate(self) -> float:
        return 0.0  # Set externally (depends on total decks)

    @property
    def win_rate(self) -> float:
        if self.appearances == 0:
            return 0.0
        return self.wins / self.appearances

    @property
    def avg_elixir_in_decks(self) -> float:
        if self.appearances == 0:
            return 0.0
        return self.total_elixir_in_decks / (self.appearances * 8)

    def to_dict(self) -> dict:
        return {
            "card_id": self.card_id,
            "appearances": self.appearances,
            "wins": self.wins,
            "win_rate": round(self.win_rate, 4),
            "avg_elixir_in_decks": round(self.avg_elixir_in_decks, 2),
            "total_elixir_in_decks": self.total_elixir_in_decks,  # Exact value for cache reload
        }


class PairStat:
    """Computed stat for a card pair."""

    def __init__(self, card_a: str, card_b: str):
        # Normalize order
        ids = sorted([card_a, card_b])
        self.card_a = ids[0]
        self.card_b = ids[1]
        self.co_occurrences = 0
        self.wins = 0
        self.synergy_score = 0.0

    @property
    def pair_win_rate(self) -> float:
        if self.co_occurrences == 0:
            return 0.0
        return self.wins / self.co_occurrences

    def to_dict(self) -> dict:
        return {
            "card_a": self.card_a,
            "card_b": self.card_b,
            "co_occurrences": self.co_occurrences,
            "wins": self.wins,
            "pair_win_rate": round(self.pair_win_rate, 4),
            "synergy_score": round(self.synergy_score, 4),
        }


class DeckArchetype:
    """Identified deck archetype cluster."""

    def __init__(self, name: str, core_cards: list[str]):
        self.name = name
        self.core_cards = core_cards
        self.total_decks = 0
        self.wins = 0

    @property
    def win_rate(self) -> float:
        if self.total_decks == 0:
            return 0.0
        return self.wins / self.total_decks

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "core_cards": self.core_cards,
            "total_decks": self.total_decks,
            "wins": self.wins,
            "win_rate": round(self.win_rate, 4),
        }


class MetaCache:
    """Aggregated meta stats loaded from cache or computed from DB."""

    def __init__(self):
        self.total_battles = 0
        self.total_wins = 0
        self.card_stats: dict[str, CardStat] = {}
        self.pair_stats: dict[str, PairStat] = {}
        self.top_decks: list[dict] = []
        self.archetypes: list[DeckArchetype] = []
        self.computed_at: str = ""

    @property
    def global_win_rate(self) -> float:
        if self.total_battles == 0:
            return 0.5
        return self.total_wins / self.total_battles

    def get_card(self, card_id: str) -> Optional[CardStat]:
        return self.card_stats.get(card_id)

    def get_pair(self, card_a: str, card_b: str) -> Optional[PairStat]:
        key = make_pair_key(card_a, card_b)
        return self.pair_stats.get(key)

    def get_top_synergies(self, card_id: str, limit: int = 5) -> list[PairStat]:
        """Get top synergy pairs for a card, sorted by synergy score."""
        pairs = []
        for key, ps in self.pair_stats.items():
            if ps.card_a == card_id or ps.card_b == card_id:
                pairs.append(ps)
        pairs.sort(key=lambda p: p.synergy_score, reverse=True)
        return pairs[:limit]

    def to_dict(self) -> dict:
        return {
            "total_battles": self.total_battles,
            "total_wins": self.total_wins,
            "global_win_rate": round(self.global_win_rate, 4),
            "computed_at": self.computed_at,
            "card_stats": {k: v.to_dict() for k, v in self.card_stats.items()},
            "pair_stats": {k: v.to_dict() for k, v in self.pair_stats.items()},
            "top_decks": self.top_decks,
            "archetypes": [a.to_dict() for a in self.archetypes],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MetaCache":
        mc = cls()
        mc.total_battles = data.get("total_battles", 0)
        mc.total_wins = data.get("total_wins", 0)
        mc.computed_at = data.get("computed_at", "")
        mc.top_decks = data.get("top_decks", [])

        for k, v in data.get("card_stats", {}).items():
            cs = CardStat(k)
            cs.appearances = v["appearances"]
            cs.wins = v["wins"]
            # Use exact stored value if available, else reconstruct
            if "total_elixir_in_decks" in v:
                cs.total_elixir_in_decks = v["total_elixir_in_decks"]
            else:
                cs.total_elixir_in_decks = (
                    v.get("avg_elixir_in_decks", 0) * v["appearances"] * 8
                )
            mc.card_stats[k] = cs

        for k, v in data.get("pair_stats", {}).items():
            ps = PairStat(v["card_a"], v["card_b"])
            ps.co_occurrences = v["co_occurrences"]
            ps.wins = v["wins"]
            ps.synergy_score = v.get("synergy_score", v.get("synergy_score", 1.0))
            mc.pair_stats[k] = ps

        for a in data.get("archetypes", []):
            da = DeckArchetype(a["name"], a["core_cards"])
            da.total_decks = a["total_decks"]
            da.wins = a["wins"]
            mc.archetypes.append(da)

        return mc


def make_pair_key(card_a: str, card_b: str) -> str:
    ids = sorted([card_a, card_b])
    return f"{ids[0]}||{ids[1]}"


def compute_stats(db: BattleDB) -> MetaCache:
    """Compute all meta stats from the battle database."""
    import time as _time
    from collections import Counter

    battles = db.get_all_battles()
    if not battles:
        return MetaCache()

    cache = MetaCache()
    cache.total_battles = len(battles)

    card_counter: dict[str, CardStat] = {}
    pair_counter: dict[str, PairStat] = {}
    deck_counter: Counter[str] = Counter()

    for battle in battles:
        deck = (
            json.loads(battle["deck"])
            if isinstance(battle["deck"], str)
            else battle["deck"]
        )
        won = battle["won"]

        if won:
            cache.total_wins += 1

        # Deck signature for top decks
        deck_sig = "|".join(sorted(deck))
        deck_counter[deck_sig] += 1

        # Card stats
        deck_elixir = 0.0
        for card_name in deck:
            card = card_db.find(card_name)
            if card:
                deck_elixir += card.elixir
                cid = card.id
                if cid not in card_counter:
                    card_counter[cid] = CardStat(cid)
                card_counter[cid].appearances += 1
                if won:
                    card_counter[cid].wins += 1

        # Set elixir per card after summing
        if deck_elixir > 0 and len(deck) > 0:
            for card_name in deck:
                card = card_db.find(card_name)
                if card and card.id in card_counter:
                    card_counter[card.id].total_elixir_in_decks += deck_elixir

        # Pair stats
        deck_ids = []
        for card_name in deck:
            card = card_db.find(card_name)
            if card:
                deck_ids.append(card.id)

        for i in range(len(deck_ids)):
            for j in range(i + 1, len(deck_ids)):
                key = make_pair_key(deck_ids[i], deck_ids[j])
                if key not in pair_counter:
                    pair_counter[key] = PairStat(deck_ids[i], deck_ids[j])
                pair_counter[key].co_occurrences += 1
                if won:
                    pair_counter[key].wins += 1

    cache.card_stats = card_counter

    # Compute synergy scores for pairs
    for key, ps in pair_counter.items():
        wr_a = card_counter.get(ps.card_a, CardStat(ps.card_a)).win_rate
        wr_b = card_counter.get(ps.card_b, CardStat(ps.card_b)).win_rate
        expected = wr_a * wr_b
        if expected > 0:
            ps.synergy_score = ps.pair_win_rate / expected
        else:
            ps.synergy_score = 1.0
    cache.pair_stats = pair_counter

    # Top decks (min 2 occurrences, sorted by win rate potential)
    top_decks = []
    for deck_sig, count in deck_counter.most_common(50):
        if count >= 2:
            top_decks.append({"deck": deck_sig, "occurrences": count})
    cache.top_decks = top_decks

    # Archetype detection — manual well-known archetypes
    cache.archetypes = _detect_archetypes(
        card_counter, deck_counter, cache.total_battles
    )

    from datetime import datetime

    cache.computed_at = datetime.now().isoformat()

    return cache


def _detect_archetypes(
    card_counter: dict[str, CardStat],
    deck_counter: Counter[str],
    total_battles: int,
) -> list[DeckArchetype]:
    """Detect meta archetypes from battle data."""
    # Define known archetype signatures by core cards
    known_archetypes = [
        (
            "2.6 Hog Cycle",
            [
                "hog_rider",
                "musketeer",
                "ice_spirit",
                "skeletons",
                "cannon",
                "fireball",
                "log",
            ],
        ),
        (
            "Log Bait",
            ["goblin_barrel", "princess", "log", "rocket", "gang", "dart_goblin"],
        ),
        (
            "Golem Beatdown",
            [
                "golem",
                "night_witch",
                "baby_dragon",
                "lumberjack",
                "lightning",
                "tornado",
            ],
        ),
        ("LavaLoon", ["lava_hound", "balloon", "minions", "tombstone", "arrows"]),
        (
            "X-Bow Siege",
            ["x_bow", "tesla", "knight", "archers", "skeletons", "log", "fireball"],
        ),
        (
            "PEKKA Bridge Spam",
            ["pekka", "battle_ram", "bandit", "royal_ghost", "poison", "zap"],
        ),
        ("Royal Giant", ["royal_giant", "fisherman", "fireball", "zap", "firecracker"]),
        ("Miner Poison", ["miner", "poison", "wall_breakers", "magic_archer", "bats"]),
        (
            "Graveyard",
            ["graveyard", "poison", "giant", "bowler", "baby_dragon", "ice_wizard"],
        ),
        ("Mortar", ["mortar", "miner", "knight", "archers", "log", "rocket"]),
        ("Goblin Drill", ["goblin_drill", "poison", "bomb_tower", "magic_archer"]),
    ]

    detected = []
    for name, core_ids in known_archetypes:
        # Count decks containing ≥60% of core cards
        matches = 0
        wins = 0
        # Approximate: check card appearances
        # More precise would require iterating battles, but card stats give presence
        min_core = max(3, int(len(core_ids) * 0.6))
        # Count any deck that has at least min_core of the core cards
        # We approximate from card co-occurrence data
        if all(cid in card_counter for cid in core_ids[:min_core]):
            # Estimate from card appearances
            min_appearances = min(
                card_counter[cid].appearances for cid in core_ids[:min_core]
            )
            if min_appearances > 0:
                da = DeckArchetype(name, core_ids)
                da.total_decks = min_appearances
                da.wins = min(card_counter[cid].wins for cid in core_ids[:min_core])
                detected.append(da)

    return detected


def load_cache(path: Optional[Path] = None) -> Optional[MetaCache]:
    """Load cached stats from JSON."""
    p = path or CACHE_PATH
    if not p.exists():
        return None
    data = json.loads(p.read_text())
    return MetaCache.from_dict(data)


def save_cache(cache: MetaCache, path: Optional[Path] = None):
    """Save computed stats to JSON cache."""
    p = path or CACHE_PATH
    p.write_text(json.dumps(cache.to_dict(), indent=2))


def compute_and_cache(db: BattleDB) -> MetaCache:
    """Compute stats from DB and save to cache."""
    cache = compute_stats(db)
    save_cache(cache)
    return cache
