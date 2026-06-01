"""Genetic algorithm for evolving optimal Clash Royale decks.

Evolves a population of decks over generations using:
- Tournament selection
- Crossover with role-aware repair
- Mutation
- Elitism
- Fitness = predicted win rate vs meta snapshot

Reference: CreativeStone (França et al., IEEE Trans. Games 2024)
"""

import random
from typing import Optional

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from ..models.card import Card, CardRole, CardType
from ..models.deck import Deck, DeckReport
from ..data.card_db import db
from ..builder.rules import validate_deck, ALL_CHECKS
from typing import Union

console = Console()

# Any predictor with predict(deck_a, deck_b) -> float and predict_vs_meta(deck, list) -> float
Predictor = Union["FactorizationMachine", "XGBoostPredictor"]


class GAEngine:
    """Genetic algorithm for deck optimization."""

    def __init__(
        self,
        population_size: int = 100,
        generations: int = 50,
        mutation_rate: float = 0.2,
        elitism: float = 0.05,
        tournament_size: int = 3,
        seed: Optional[int] = None,
        predictor: Optional[Predictor] = None,
    ):
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.elitism = max(1, int(population_size * elitism))
        self.tournament_size = tournament_size
        self.rng = random.Random(seed)
        self.predictor = predictor

        # Card pools for fast repair
        self._all_non_spell = [
            c
            for c in db.cards
            if c.type != CardType.SPELL and c.id != "mirror" and not c.is_win_condition
        ]
        self._win_conditions = [c for c in db.win_conditions() if c.id != "mirror"]
        self._small_spells = [c for c in db.spells() if 2 <= c.elixir <= 3]
        self._big_spells = [c for c in db.spells() if c.elixir >= 4]

    def evolve(
        self, meta_decks: Optional[list[Deck]] = None, archetype: Optional[str] = None
    ) -> list[tuple[Deck, float, int]]:
        """Run evolution. Returns best decks per generation.

        If meta_decks provided, fitness = avg predicted win vs meta.
        Otherwise, falls back to rule-based scoring.
        """
        # Initialize population
        population = self._init_population(archetype)
        best_per_gen: list[tuple[Deck, float, int]] = []
        best_overall: tuple[Deck, float] = (population[0], 0.0)
        no_improve = 0

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console,
        ) as progress:
            task = progress.add_task("[cyan]Evolving decks...", total=self.generations)

            for gen in range(self.generations):
                # Evaluate fitness
                scores = [self._fitness(d, meta_decks) for d in population]
                scored = list(zip(population, scores))
                scored.sort(key=lambda x: x[1], reverse=True)

                best_deck, best_score = scored[0]
                best_per_gen.append((best_deck, best_score, gen + 1))

                if best_score > best_overall[1]:
                    best_overall = (best_deck, best_score)
                    no_improve = 0
                else:
                    no_improve += 1

                # Early stop
                if no_improve >= 10:
                    progress.update(
                        task, description=f"[green]Converged at gen {gen + 1}"
                    )
                    break

                # Create next generation
                new_population = []

                # Elitism: keep top N
                new_population.extend([d for d, _ in scored[: self.elitism]])

                # Fill rest via selection + crossover
                while len(new_population) < self.population_size:
                    parent_a = self._tournament_select(scored)
                    parent_b = self._tournament_select(scored)
                    child = self._crossover(parent_a, parent_b)

                    if self.rng.random() < self.mutation_rate:
                        child = self._mutate(child)

                    new_population.append(child)

                population = new_population[: self.population_size]
                progress.update(
                    task,
                    advance=1,
                    description=f"[cyan]Gen {gen + 1}: best={best_score:.3f}",
                )

        # Return all best decks from each generation (for progress display)
        return best_per_gen

    def _init_population(self, archetype: Optional[str] = None) -> list[Deck]:
        """Create initial random valid population."""
        population = []
        attempts = 0
        while (
            len(population) < self.population_size
            and attempts < self.population_size * 10
        ):
            deck = self._random_deck(archetype)
            if self._is_valid(deck):
                population.append(deck)
            attempts += 1
        # If not enough valid decks, force-fill
        while len(population) < self.population_size:
            population.append(self._random_deck(archetype))
        return population

    def _random_deck(self, archetype: Optional[str] = None) -> Deck:
        """Generate a random deck with basic role coverage."""
        picked: dict[str, Card] = {}
        pids: set[str] = set()

        # Win condition
        wc_pool = self._win_conditions
        if archetype and "beatdown" in archetype.lower():
            wc_pool = [
                c
                for c in wc_pool
                if c.id
                in {"golem", "lava_hound", "elixir_golem", "electro_giant", "giant"}
            ]
        elif archetype and "cycle" in archetype.lower():
            wc_pool = [
                c
                for c in wc_pool
                if c.id in {"hog_rider", "miner", "wall_breakers", "goblin_barrel"}
            ]
        elif archetype and "siege" in archetype.lower():
            wc_pool = [c for c in wc_pool if c.id in {"x_bow", "mortar", "evo_mortar"}]
        if not wc_pool:
            wc_pool = self._win_conditions
        c = self.rng.choice(wc_pool)
        picked[c.id] = c
        pids.add(c.id)

        # Small spell
        if self._small_spells:
            avail = [s for s in self._small_spells if s.id not in pids]
            if avail:
                c = self.rng.choice(avail)
                picked[c.id] = c
                pids.add(c.id)

        # Big spell
        if self._big_spells:
            avail = [s for s in self._big_spells if s.id not in pids]
            if avail:
                c = self.rng.choice(avail)
                picked[c.id] = c
                pids.add(c.id)

        # Fill with troops
        remaining = 8 - len(picked)
        troops = [c for c in self._all_non_spell if c.id not in pids]
        self.rng.shuffle(troops)
        for c in troops[:remaining]:
            picked[c.id] = c
            pids.add(c.id)

        # Force fill if under 8
        all_cards = [c for c in db.cards if c.id not in pids and c.id != "mirror"]
        self.rng.shuffle(all_cards)
        for c in all_cards:
            if len(picked) >= 8:
                break
            picked[c.id] = c
            pids.add(c.id)

        return Deck(cards=list(picked.values())[:8])

    def _is_valid(self, deck: Deck) -> bool:
        """Check if deck passes hard rules."""
        if len(deck.cards) != 8:
            return False
        report = validate_deck(deck)
        return report.is_valid

    def _fitness(self, deck: Deck, meta_decks: Optional[list[Deck]]) -> float:
        """Compute fitness score."""
        if self.predictor and meta_decks:
            return self.predictor.predict_vs_meta(deck, meta_decks)
        # Fallback: rule-based scoring
        from .scorer import score_deck

        return score_deck(deck) / 100.0

    def _tournament_select(self, scored: list[tuple[Deck, float]]) -> Deck:
        """Tournament selection: pick N random, return best."""
        candidates = self.rng.sample(scored, min(self.tournament_size, len(scored)))
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0][0]

    def _crossover(self, parent_a: Deck, parent_b: Deck) -> Deck:
        """Crossover: take half from A, half from B, repair if needed."""
        cards_a = list(parent_a.cards)
        cards_b = list(parent_b.cards)
        self.rng.shuffle(cards_a)
        self.rng.shuffle(cards_b)

        split = self.rng.randint(3, 5)
        child_cards = cards_a[:split] + cards_b[split:]

        # Deduplicate
        seen: dict[str, Card] = {}
        for c in child_cards:
            if c.id not in seen:
                seen[c.id] = c

        # If too few unique cards, add more
        if len(seen) < 6:
            remaining = [c for c in cards_a + cards_b if c.id not in seen]
            for c in remaining:
                if len(seen) >= 8:
                    break
                seen[c.id] = c

        cards = list(seen.values())[:8]
        deck = Deck(cards=cards)

        # Repair if invalid
        if not self._is_valid(deck):
            deck = self._repair(deck)

        return deck

    def _repair(self, deck: Deck) -> Deck:
        """Fix a deck that fails validation by adding missing roles."""
        report = validate_deck(deck)
        error_codes = {e.code for e in report.errors}
        deck_ids = {c.id for c in deck.cards}
        cards = list(deck.cards)

        # Remove excess cards from the end to make room
        while len(cards) > 8:
            cards.pop()

        repairs = {
            "no_win_condition": (self._win_conditions, "need win condition"),
            "no_tank_killer": (
                [c for c in self._all_non_spell if CardRole.TANK_KILLER in c.roles],
                "need tank killer",
            ),
            "no_splash": (
                [c for c in self._all_non_spell if CardRole.SPLASH in c.roles],
                "need splash",
            ),
        }

        for code, (pool, _) in repairs.items():
            if code in error_codes:
                avail = [c for c in pool if c.id not in deck_ids]
                if avail and len(cards) < 8:
                    c = self.rng.choice(avail)
                    cards.append(c)
                    deck_ids.add(c.id)
                elif avail:
                    # Replace a role-redundant card
                    for i, existing in enumerate(cards):
                        if not existing.is_win_condition:
                            cards[i] = self.rng.choice(avail)
                            break

        # Fill to 8 if under
        while len(cards) < 8:
            avail = [
                c for c in self._all_non_spell if c.id not in {x.id for x in cards}
            ]
            if avail:
                cards.append(self.rng.choice(avail))
            else:
                break

        return Deck(cards=cards[:8])

    def _mutate(self, deck: Deck) -> Deck:
        """Mutate: swap 1-2 cards with random ones."""
        cards = list(deck.cards)
        swaps = self.rng.randint(1, 2)

        for _ in range(swaps):
            if not cards:
                break
            idx = self.rng.randrange(len(cards))
            deck_ids = {c.id for c in cards}
            pool = [c for c in self._all_non_spell if c.id not in deck_ids]
            if pool:
                # Prefer same elixir range for less disruption
                old_cost = cards[idx].elixir
                close = [c for c in pool if abs(c.elixir - old_cost) <= 1]
                replacement = self.rng.choice(close or pool)
                cards[idx] = replacement

        return Deck(cards=cards)
