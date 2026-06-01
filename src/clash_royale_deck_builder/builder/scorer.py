"""Deck quality scoring — rule-based + data-driven (when meta cache available)."""

from typing import Optional

from ..models.card import Card, CardRole
from ..models.deck import Deck
from ..data.card_db import db
from ..data.stats import MetaCache, make_pair_key


def score_deck(deck: Deck, meta: Optional[MetaCache] = None) -> float:
    """Score a deck from 0–100.

    With meta cache: 60% data-driven + 40% rule-based.
    Without meta cache: 100% rule-based.
    """
    if len(deck.cards) != 8:
        return 0.0

    if meta and meta.total_battles > 0:
        # Blend: 60% data, 40% rules
        data_score = _score_data_driven(deck, meta)
        rule_score = _score_rule_based(deck)
        return data_score * 0.6 + rule_score * 0.4

    return _score_rule_based(deck)


def _score_rule_based(deck: Deck) -> float:
    """Original rule-based scoring."""
    scores: dict[str, float] = {}
    scores["role_coverage"] = _score_role_coverage(deck)
    scores["elixir_curve"] = _score_elixir_curve(deck)
    scores["spell_balance"] = _score_spell_balance(deck)
    scores["synergy"] = _score_synergy(deck)
    scores["diversity"] = _score_diversity(deck)
    return sum(scores.values())


def _score_data_driven(deck: Deck, meta: MetaCache) -> float:
    """Score deck using real meta data. Max 100."""
    scores: dict[str, float] = {}

    # 1. Card win rates (max 35 pts) — how good are the individual cards?
    scores["card_wr"] = _score_card_win_rates(deck, meta)

    # 2. Pair synergy (max 30 pts) — how well do cards work together?
    scores["pair_synergy"] = _score_pair_synergy(deck, meta)

    # 3. Elixir curve (max 20 pts) — still important
    scores["elixir_curve"] = _score_elixir_curve(deck) * 0.8

    # 4. Role coverage (max 15 pts) — reduced weight, data knows better
    scores["role_coverage"] = _score_role_coverage(deck) * 0.43

    return min(sum(scores.values()), 100.0)


def _score_card_win_rates(deck: Deck, meta: MetaCache) -> float:
    """Score based on individual card win rates. Max 35."""
    total = 0.0
    count = 0
    for card in deck.cards:
        cs = meta.get_card(card.id)
        if cs and cs.appearances >= 3:
            # Cards with win rate > 50% are positive
            wr = cs.win_rate
            usage_bonus = min(cs.appearances / max(1, meta.total_battles) * 3, 1.0)
            total += (wr - 0.45) * 35 + usage_bonus * 5
            count += 1
        else:
            total += 0  # Unknown card, no contribution
            count += 1
    if count == 0:
        return 17.5  # Neutral
    return max(0.0, min(total / count, 35.0))


def _score_pair_synergy(deck: Deck, meta: MetaCache) -> float:
    """Score based on real card-pair synergy data. Max 30."""
    deck_ids = [c.id for c in deck.cards]
    total_synergy = 0.0
    pair_count = 0

    for i in range(len(deck_ids)):
        for j in range(i + 1, len(deck_ids)):
            pair_key = make_pair_key(deck_ids[i], deck_ids[j])
            ps = meta.pair_stats.get(pair_key)
            if ps and ps.co_occurrences >= 2:
                # synergy_score > 1.0 = cards win more together than separately
                # Cap at 2.0 to avoid outliers dominating
                synergy = min(ps.synergy_score, 2.0)
                confidence = min(
                    ps.co_occurrences / 10, 1.0
                )  # More data = more confident
                total_synergy += (synergy - 0.8) * confidence * 15
            pair_count += 1

    if pair_count == 0:
        return 10.0  # Neutral
    return max(0.0, min(total_synergy / max(1, pair_count / 2) * 1.5, 30.0))


def _score_role_coverage(deck: Deck) -> float:
    """Score how well the deck covers essential roles. Max 35."""
    points = 0.0
    wc = deck.win_conditions
    points += min(len(wc), 2) * 5.0
    aa = deck.anti_air_cards
    points += min(len(aa), 4) * 2.0
    tk = deck.tank_killers
    points += min(len(tk), 2) * 3.5
    sp = deck.splash_cards
    points += min(len(sp), 3) * 2.0
    cy = deck.cycle_cards or [c for c in deck.cards if c.elixir <= 2]
    points += min(len(cy), 3) * 1.33
    return min(points, 35.0)


def _score_elixir_curve(deck: Deck) -> float:
    """Score elixir distribution. Max 25."""
    avg = deck.avg_elixir
    if avg < 2.5 or avg > 4.8:
        return 0.0
    if 3.0 <= avg <= 4.0:
        base = 20.0
    elif 2.6 <= avg <= 4.5:
        base = 15.0
    else:
        base = 8.0
    cheap = [c for c in deck.cards if c.elixir <= 2]
    base += min(len(cheap), 3) * 1.5
    heavy = [c for c in deck.cards if c.elixir >= 6]
    if len(heavy) > 1:
        base -= (len(heavy) - 1) * 3.0
    return max(0.0, min(base, 25.0))


def _score_spell_balance(deck: Deck) -> float:
    """Score spell selection. Max 15."""
    spells = deck.spells
    if len(spells) == 0:
        return 2.0
    points = 0.0
    spell_elixirs = sorted(s.elixir for s in spells)
    has_small = any(e <= 3 for e in spell_elixirs)
    has_medium = any(4 <= e <= 5 for e in spell_elixirs)
    has_heavy = any(e >= 6 for e in spell_elixirs)
    if has_small:
        points += 6.0
    if has_medium:
        points += 6.0
    elif has_heavy:
        points += 4.0
    if len(spells) > 3:
        points -= (len(spells) - 3) * 2.0
    return max(0.0, min(points, 15.0))


def _score_synergy(deck: Deck) -> float:
    """Score static card synergy (from cards.json). Max 15."""
    deck_ids = {c.id for c in deck.cards}
    synergy_pairs = 0
    total_pairs = 0
    for c in deck.cards:
        for s_id in c.synergies:
            if s_id in deck_ids:
                synergy_pairs += 1
        total_pairs += len(c.synergies)
    if total_pairs == 0:
        return 5.0
    ratio = synergy_pairs / max(1, len(deck.cards) * 2)
    return min(ratio * 15.0, 15.0)


def _score_diversity(deck: Deck) -> float:
    """Score rarity/type diversity. Max 10."""
    rarities = {c.rarity for c in deck.cards}
    types = {c.type for c in deck.cards}
    return float(len(rarities) * 1.5 + len(types) * 2.0)
