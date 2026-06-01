"""Deck generation engine — rule-based + meta-aware."""

import random
from typing import Optional

from ..models.card import Card, CardRole, CardType
from ..models.deck import Deck
from ..data.card_db import db
from ..data.stats import MetaCache
from .rules import validate_deck, determine_archetype
from .scorer import score_deck


class DeckEngine:
    """Generates and ranks valid Clash Royale decks."""

    def __init__(self, seed: Optional[int] = None, meta: Optional[MetaCache] = None):
        self.rng = random.Random(seed)
        self.meta = meta

    def _pick_card(
        self, pool: list[Card], exclude_ids: set[str], prefer: list[str] = []
    ) -> Optional[Card]:
        """Pick a card from pool, preferring synergy matches.
        If meta cache is available, bias toward high-win-rate cards.
        """
        available = [c for c in pool if c.id not in exclude_ids]
        if not available:
            return None

        # If we have meta data, use weighted random selection
        if self.meta and self.meta.total_battles > 10:
            weights = []
            for c in available:
                cs = self.meta.get_card(c.id)
                if cs and cs.appearances >= 3:
                    # Weight by win rate, with a floor for unseen cards
                    w = max(cs.win_rate, 0.3) * 100
                else:
                    w = 30.0  # Default weight for unknown cards
                # Bonus for synergy preference
                for pref_id in prefer:
                    pref_card = db.get(pref_id)
                    if pref_card and c.id in pref_card.synergies:
                        w *= 1.5
                        break
                weights.append(w)
            return self.rng.choices(available, weights=weights, k=1)[0]

        # Fallback: static synergy preference
        for pref_id in prefer:
            pref_card = db.get(pref_id)
            if pref_card:
                for s_id in pref_card.synergies:
                    for c in available:
                        if c.id == s_id:
                            return c
        return self.rng.choice(available)

    def generate(self, archetype: Optional[str] = None) -> Deck:
        """Generate one valid deck."""
        picked: dict[str, Card] = {}
        picked_ids: set[str] = set()

        # Step 1: Pick win condition (meta-weighted)
        wc_pool = db.win_conditions()
        wc_pool = [c for c in wc_pool if c.id != "mirror"]
        if archetype:
            wc_pool = self._filter_by_archetype(wc_pool, archetype)
            if not wc_pool:
                wc_pool = db.win_conditions()
        wc = self._pick_card(wc_pool, picked_ids)
        if not wc:
            wc = self.rng.choice(wc_pool)
        picked[wc.id] = wc
        picked_ids.add(wc.id)

        # Step 2: Small spell
        small_spells = [
            c
            for c in db.spells()
            if 2 <= c.elixir <= 3 and "spell_small" in [r.value for r in c.roles]
        ]
        if small_spells:
            ss = self._pick_card(small_spells, picked_ids, [wc.id])
            if ss:
                picked[ss.id] = ss
                picked_ids.add(ss.id)

        # Step 3: Medium/heavy spell
        big_spells = [
            c
            for c in db.spells()
            if c.elixir >= 4
            and any(r in (CardRole.SPELL_MEDIUM, CardRole.SPELL_HEAVY) for r in c.roles)
        ]
        if big_spells:
            bs = self._pick_card(big_spells, picked_ids, [wc.id])
            if bs:
                picked[bs.id] = bs
                picked_ids.add(bs.id)

        # If no big spell, add another small one or a versatile spell
        if not any(c.is_spell and c.elixir >= 4 for c in picked.values()):
            extra_spells = [
                c for c in db.spells() if c.id not in picked_ids and c.elixir >= 4
            ]
            if extra_spells:
                es = self._pick_card(extra_spells, picked_ids, [wc.id])
                if es:
                    picked[es.id] = es
                    picked_ids.add(es.id)

        # Step 4: Anti-air
        aa_pool = db.anti_air()
        aa_pool = [c for c in aa_pool if c.type == CardType.TROOP]
        for _ in range(2):
            card = self._pick_card(aa_pool, picked_ids, [wc.id])
            if card:
                picked[card.id] = card
                picked_ids.add(card.id)

        # Step 5: Tank killer
        tk_pool = db.tank_killers()
        card = self._pick_card(tk_pool, picked_ids, [wc.id])
        if card:
            picked[card.id] = card
            picked_ids.add(card.id)

        # Step 6: Splash
        splash_pool = db.splash()
        splash_pool = [c for c in splash_pool if c.type == CardType.TROOP]
        card = self._pick_card(splash_pool, picked_ids, [wc.id])
        if card:
            picked[card.id] = card
            picked_ids.add(card.id)

        # Step 7: Fill remaining slots — exclude win conditions, spells
        all_troops = [
            c
            for c in db.cards
            if c.type == CardType.TROOP
            and c.id not in ("mirror",)
            and not c.is_win_condition
            and not c.is_spell
        ]
        buildings = db.buildings()
        buildings = [c for c in buildings if c.id not in ("mirror",)]

        target_avg = 3.5
        if archetype and "beatdown" in archetype.lower():
            target_avg = 4.0
        elif archetype and "cycle" in archetype.lower():
            target_avg = 3.0

        while len(picked) < 8:
            remaining = 8 - len(picked)
            desired_elixir = max(
                1,
                int(target_avg * 8 - sum(c.elixir for c in picked.values()))
                // max(remaining, 1),
            )

            pool: list[Card] = []
            if self.rng.random() < 0.15 and buildings:
                pool = [c for c in buildings if c.id not in picked_ids]
            if not pool:
                pool = [c for c in all_troops if c.id not in picked_ids]

            if pool:
                close = [c for c in pool if abs(c.elixir - desired_elixir) <= 1]
                if close:
                    pool = close
                card = self._pick_card(pool, picked_ids, list(picked.keys()))
                if card:
                    picked[card.id] = card
                    picked_ids.add(card.id)
                else:
                    break
            else:
                break

        # If still under 8, force fill
        if len(picked) < 8:
            remaining_pool = [c for c in all_troops if c.id not in picked_ids]
            self.rng.shuffle(remaining_pool)
            for card in remaining_pool:
                if len(picked) >= 8:
                    break
                picked[card.id] = card
                picked_ids.add(card.id)

        deck = Deck(cards=list(picked.values())[:8])
        return deck

    def generate_best(
        self, count: int = 10, archetype: Optional[str] = None
    ) -> list[tuple[Deck, float]]:
        """Generate multiple decks and return the best scored ones."""
        results: list[tuple[Deck, float]] = []
        attempts = count * 4
        seen: set[str] = set()

        for _ in range(attempts):
            deck = self.generate(archetype)
            signature = "|".join(sorted(c.id for c in deck.cards))
            if signature in seen:
                continue
            seen.add(signature)
            dmg = score_deck(deck, self.meta)
            results.append((deck, dmg))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:count]

    def _filter_by_archetype(self, pool: list[Card], archetype: str) -> list[Card]:
        a = archetype.lower()
        beatdown = {"golem", "lava_hound", "elixir_golem", "electro_giant", "giant"}
        cycle = {
            "hog_rider",
            "miner",
            "wall_breakers",
            "goblin_barrel",
            "skeleton_barrel",
            "evo_wall_breakers",
        }
        siege = {"x_bow", "mortar", "evo_mortar"}
        control = {
            "pekka",
            "graveyard",
            "sparky",
            "royal_giant",
            "megaknight",
            "balloon",
            "goblin_drill",
            "goblin_giant",
        }

        if "beatdown" in a:
            ids = beatdown
        elif "cycle" in a:
            ids = cycle
        elif "siege" in a:
            ids = siege
        elif "control" in a:
            ids = control
        else:
            return pool

        return [c for c in pool if c.id in ids]
