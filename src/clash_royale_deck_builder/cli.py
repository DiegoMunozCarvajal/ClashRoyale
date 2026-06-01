"""CLI for Clash Royale Deck Builder."""

import os
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

from .data.card_db import db
from .models.card import CardRole, CardType, Rarity
from .models.deck import Deck
from .builder.engine import DeckEngine
from .builder.scorer import score_deck
from .builder.rules import validate_deck, determine_archetype
from .analyzer.deck_analyzer import DeckAnalyzer
from .analyzer.reporter import (
    print_deck,
    print_deck_report,
    print_suggestions,
    print_deck_list,
    print_card_list,
    format_card,
)
from .api.client import ClashRoyaleClient
from .data.collector import BattleCollector
from .data.database import BattleDB
from .data.stats import (
    MetaCache,
    compute_stats,
    compute_and_cache,
    load_cache,
    save_cache,
)

app = typer.Typer(
    name="cr-deck",
    help="Clash Royale Deck Builder — analyze and generate optimized decks.",
    add_completion=False,
)

console = Console()

# ── helpers ──────────────────────────────────────────────────────


def _get_api_client(api_key: Optional[str]) -> ClashRoyaleClient:
    key = api_key or os.environ.get("CLASH_ROYALE_API_KEY", "")
    if not key:
        console.print(
            "[yellow]⚠️  No API key set. Use --api-key or CLASH_ROYALE_API_KEY env var.[/yellow]"
        )
    return ClashRoyaleClient(key)


def _load_meta() -> Optional[MetaCache]:
    """Load meta cache if available."""
    return load_cache()


# ── analyze ────────────────────────────────────────────────────


@app.command()
def analyze(
    player_tag: str = typer.Argument(..., help="Player tag (e.g., #ABC123)"),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        "-k",
        help="Clash Royale API key",
        envvar="CLASH_ROYALE_API_KEY",
    ),
):
    """Analyze a player's current deck from the Clash Royale API."""
    client = _get_api_client(api_key)
    if not client.api_key:
        raise typer.Exit(code=1)

    with console.status(f"[bold]Fetching player {player_tag}...[/bold]"):
        try:
            analyzer = DeckAnalyzer(client)
            player, report = analyzer.analyze_player(player_tag)
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            raise typer.Exit(code=1)
        finally:
            client.close()

    console.print(
        f"\n[bold]👤 {player.name}[/bold] — 🏆 {player.trophies} trophies — "
        f"Arena: {player.arena.get('name', 'N/A') if player.arena else 'N/A'}"
    )

    deck = Deck(
        cards=[
            db.find(item.get("name", ""))
            or db.get(
                item.get("name", "")
                .lower()
                .replace(" ", "_")
                .replace(".", "")
                .replace("-", "_")
            )
            for item in player.current_deck
        ]
    )
    deck.cards = [c for c in deck.cards if c is not None]

    print_deck(deck, f"{player.name}'s Deck")
    print_deck_report(report, player.name)

    suggestions = analyzer.suggest_improvements(deck)
    print_suggestions(suggestions)


# ── build ───────────────────────────────────────────────────────


@app.command()
def build(
    count: int = typer.Argument(1, help="Number of decks to generate"),
    archetype: Optional[str] = typer.Option(
        None,
        "--archetype",
        "-a",
        help="Filter by archetype: beatdown, cycle, siege, control",
    ),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        "-k",
        help="Clash Royale API key",
        envvar="CLASH_ROYALE_API_KEY",
    ),
    seed: Optional[int] = typer.Option(
        None, "--seed", "-s", help="Random seed for reproducibility"
    ),
    no_meta: bool = typer.Option(
        False, "--no-meta", help="Disable meta-driven scoring"
    ),
):
    """Generate optimized Clash Royale decks."""
    meta = None if no_meta else _load_meta()
    engine = DeckEngine(seed=seed, meta=meta)

    label = "data-driven" if meta else "rule-based"
    with console.status(f"[bold]Generating {count} deck(s) ({label})...[/bold]"):
        decks = engine.generate_best(count, archetype=archetype)

    if not decks:
        console.print(
            "[red]Could not generate any decks. Try a different archetype.[/red]"
        )
        raise typer.Exit(code=1)

    if meta:
        console.print(
            f"[dim]Scored with meta data: {meta.total_battles} battles analyzed[/dim]"
        )

    print_deck_list(decks, f"Top {len(decks)} Generated Decks")

    best_deck, best_score = decks[0]
    console.print("[bold]🏆 Best Deck Details:[/bold]")
    print_deck(best_deck, "Best Deck")
    report = validate_deck(best_deck)
    report.score = best_score
    report.archetype = determine_archetype(best_deck)
    print_deck_report(report)


# ── cards ───────────────────────────────────────────────────────


@app.command()
def cards(
    query: Optional[str] = typer.Argument(None, help="Search cards by name"),
    role: Optional[str] = typer.Option(None, "--role", "-r", help="Filter by role"),
    rarity: Optional[str] = typer.Option(
        None, "--rarity", "--rare", help="Filter by rarity"
    ),
    card_type: Optional[str] = typer.Option(
        None, "--type", "-t", help="Filter by type: troop, building, spell"
    ),
    max_elixir: Optional[int] = typer.Option(
        None, "--max-elixir", "-M", help="Max elixir cost"
    ),
    min_elixir: Optional[int] = typer.Option(
        None, "--min-elixir", "-m", help="Min elixir cost"
    ),
    hits_air: Optional[bool] = typer.Option(
        None, "--air/--no-air", help="Filter by hits air"
    ),
):
    """List and search cards."""
    results = db.cards

    try:
        rarity_val = Rarity(rarity) if rarity else None
    except ValueError:
        console.print(
            f"[red]Invalid rarity: {rarity}. Options: {[r.value for r in Rarity]}[/red]"
        )
        raise typer.Exit(code=1)

    try:
        type_val = CardType(card_type) if card_type else None
    except ValueError:
        console.print(
            f"[red]Invalid type: {card_type}. Options: {[t.value for t in CardType]}[/red]"
        )
        raise typer.Exit(code=1)

    try:
        role_val = CardRole(role) if role else None
    except ValueError:
        console.print(
            f"[red]Invalid role: {role}. Options: {[r.value for r in CardRole]}[/red]"
        )
        raise typer.Exit(code=1)

    results = db.filter(
        rarity=rarity_val,
        card_type=type_val,
        role=role_val,
        max_elixir=max_elixir,
        min_elixir=min_elixir,
        hits_air=hits_air,
    )

    if query:
        results = [c for c in results if query.lower() in c.name.lower()]

    title = f"Cards ({len(results)})"
    if query:
        title = f"Search: '{query}' — {len(results)} results"
    print_card_list(results, title)


# ── counters ────────────────────────────────────────────────────


@app.command()
def counters(
    card_name: str = typer.Argument(..., help="Card name to find counters for"),
):
    """Show counters and synergies for a card."""
    card = db.find(card_name)
    if not card:
        console.print(f"[red]Card not found: {card_name}[/red]")
        raise typer.Exit(code=1)

    console.print(f"\n[bold]{format_card(card)}[/bold]")
    console.print(
        f"  Elixir: {card.elixir} | Rarity: {card.rarity.value} | Type: {card.type.value}"
    )
    roles = ", ".join(r.value.replace("_", " ") for r in card.roles)
    console.print(f"  Roles: {roles or 'none'}")

    # Show static synergies
    if card.synergies:
        console.print("\n[bold green]🤝 Static Synergies:[/bold green]")
        for s_id in card.synergies:
            s_card = db.get(s_id)
            if s_card:
                console.print(f"  {format_card(s_card)}")

    # Show data-driven synergies if available
    meta = _load_meta()
    if meta and meta.total_battles > 0:
        top_pairs = meta.get_top_synergies(card.id, limit=5)
        if top_pairs:
            console.print(
                "\n[bold cyan]📊 Data-Driven Synergies (from meta):[/bold cyan]"
            )
            for ps in top_pairs:
                other_id = ps.card_b if ps.card_a == card.id else ps.card_a
                other_card = db.get(other_id)
                if other_card:
                    console.print(
                        f"  {format_card(other_card)} — "
                        f"synergy: {ps.synergy_score:.2f}x, "
                        f"pair WR: {ps.pair_win_rate:.1%}, "
                        f"({ps.co_occurrences} games)"
                    )

    # Counters
    console.print("\n[bold red]⚔️  Countered by:[/bold red]")
    counter_cards: list[tuple[str, str]] = []

    if card.type == CardType.TROOP:
        if card.hits_air:
            counter_cards.append(("Air-only troops", "Use ground troops that hit air"))
        else:
            counter_cards.append(("Air troops", "Use any air-targeting troop"))
        if card.is_splash and card.elixir >= 4:
            counter_cards.append(
                ("Tank + support", "Drop tank to absorb splash, support to kill")
            )
        if not card.is_splash and card.elixir <= 2:
            counter_cards.append(("Splash", "Splash damage clears cheap swarms"))
    if card.is_win_condition:
        counter_cards.extend(
            [
                ("Buildings", "Place building 4-3 to pull win condition"),
                (
                    "Tank killers",
                    f"High DPS units like {', '.join(format_card(c) for c in db.tank_killers()[:3])}",
                ),
            ]
        )
    if card.type == CardType.SPELL:
        counter_cards.append(
            ("Spread troops", "Don't clump units — mitigate spell value")
        )
    if card.type == CardType.BUILDING:
        counter_cards.append(("Earthquake", "Direct building damage"))
        counter_cards.append(("Spells", "Spell the building down plus tower chip"))

    for reason, detail in counter_cards:
        console.print(f"  • [bold]{reason}[/bold]: {detail}")

    console.print("\n[bold]🛡️  General counters:[/bold]")
    if card.elixir >= 6:
        console.print(
            "  • Positive elixir trade: defend with cheap cards, counter-push"
        )
    if card.rarity == Rarity.CHAMPION:
        console.print("  • Bait out the ability before committing")


# ── info ────────────────────────────────────────────────────────


@app.command()
def info():
    """Show deck building rules and tips."""
    console.print("[bold]Clash Royale Deck Building Rules[/bold]")
    console.print("─" * 40)
    console.print()
    console.print("[bold]Hard Rules:[/bold]")
    console.print("  1. Exactly 8 cards")
    console.print("  2. 1-2 win conditions (Hog Rider, Giant, Golem, etc.)")
    console.print("  3. 1+ tank killer (Mini P.E.K.K.A., Inferno Dragon, etc.)")
    console.print("  4. 1+ splash damage (Valkyrie, Wizard, Baby Dragon, etc.)")
    console.print("  5. 2+ anti-air cards (Musketeer, Archers, Mega Minion, etc.)")
    console.print()
    console.print("[bold]Soft Guidelines:[/bold]")
    console.print("  • 1 small spell (2-3 elixir) + 1 medium/heavy spell (4+)")
    console.print("  • Max 1 card costing 6+ elixir")
    console.print("  • 2-3 cycle cards (1-2 elixir)")
    console.print("  • Average elixir: 2.6–4.5 (ideal 3.0–4.0)")
    console.print()
    console.print("[bold]Archetypes:[/bold]")
    console.print("  🐇 Cycle (2.6–3.1): Hog Rider, Miner, Goblin Barrel")
    console.print("  ⚖️  Control (3.3–4.0): P.E.K.K.A., Graveyard, Royal Giant")
    console.print("  🦍 Beatdown (4.1–4.8): Golem, Lava Hound, Electro Giant")
    console.print("  🏰 Siege (3.5–4.2): X-Bow, Mortar")
    console.print()
    console.print("[bold]Meta-Driven Scoring:[/bold]")
    meta = _load_meta()
    if meta:
        console.print(
            f"  ✅ Meta cache loaded: {meta.total_battles} battles from {meta.computed_at}"
        )
    else:
        console.print(
            "  ⚠️  No meta cache yet. Run [bold]cr-deck fetch[/bold] to collect data."
        )


# ── validate ────────────────────────────────────────────────────


@app.command()
def validate(
    card_names: list[str] = typer.Argument(..., help="List of 8 card names"),
):
    """Validate a deck by listing its 8 cards."""
    cards_list = []
    for name in card_names:
        card = db.find(name)
        if not card:
            console.print(f"[red]Card not found: {name}[/red]")
            raise typer.Exit(code=1)
        cards_list.append(card)

    if len(cards_list) != 8:
        console.print(f"[red]Expected 8 cards, got {len(cards_list)}[/red]")
        raise typer.Exit(code=1)

    meta = _load_meta()
    deck = Deck(cards=cards_list)
    print_deck(deck, "Your Deck")
    report = validate_deck(deck)
    report.score = score_deck(deck, meta)
    report.archetype = determine_archetype(deck)
    print_deck_report(report)


# ── fetch ───────────────────────────────────────────────────────


@app.command()
def fetch(
    player_tag: Optional[str] = typer.Argument(
        None, help="Player tag to fetch battles for"
    ),
    clan_tag: Optional[str] = typer.Option(
        None, "--clan", "-c", help="Fetch all clan members' battles"
    ),
    top: Optional[int] = typer.Option(
        None, "--top", "-t", help="Fetch top N leaderboard players"
    ),
    top_clans: Optional[int] = typer.Option(
        None,
        "--top-clans",
        "-C",
        help="Fetch top N clans' members (best for bulk data)",
    ),
    path_of_legend: Optional[int] = typer.Option(
        None,
        "--pol",
        "-P",
        help="Fetch top N Path of Legends players (global ranking)",
    ),
    pol_season: Optional[str] = typer.Option(
        None,
        "--season",
        "-S",
        help="Season ID for --pol (YYYY-MM). Use 2026-04, 2026-03, etc.",
    ),
    pol_after: Optional[str] = typer.Option(
        None,
        "--after",
        help="Cursor to skip N players. 'eyJwb3MiOjIwMH0' = start at rank 200",
    ),
    members_per_clan: int = typer.Option(
        50, "--members-per-clan", "-m", help="Max members per clan (default 50)"
    ),
    location: str = typer.Option(
        "57000000", "--location", "-l", help="Location ID (57000000=Europe)"
    ),
    all_regions: bool = typer.Option(
        False, "--all-regions", help="Fetch from all 5 regions sequentially"
    ),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        "-k",
        help="Clash Royale API key",
        envvar="CLASH_ROYALE_API_KEY",
    ),
    recompute: bool = typer.Option(
        True, "--recompute/--no-recompute", help="Recompute stats after fetch"
    ),
):
    """Collect battle data from the Clash Royale API."""
    key = api_key or os.environ.get("CLASH_ROYALE_API_KEY", "")
    if not key:
        console.print(
            "[red]API key required. Set CLASH_ROYALE_API_KEY or use --api-key.[/red]"
        )
        raise typer.Exit(code=1)

    ALL_LOCATIONS = {
        "57000000": "Europe",
        "57000001": "North America",
        "57000002": "South America",
        "57000003": "Asia",
        "57000004": "Oceania",
    }

    collector = BattleCollector(key)
    total = 0

    # Determine which locations to fetch
    if all_regions and top_clans:
        locations = ALL_LOCATIONS
    elif all_regions:
        locations = ALL_LOCATIONS
        top_clans = 10  # Default per region
    else:
        locations = {location: "custom"}

    if top_clans and all_regions:
        for loc_id, loc_name in locations.items():
            console.print(f"\n[bold]🌍 Region: {loc_name} ({loc_id})[/bold]")
            region_total = collector.collect_top_clans(
                top_clans, members_per_clan, loc_id
            )
            total += region_total
            console.print(f"  {loc_name}: +{region_total} battles (total: {total})")

    elif player_tag:
        total = collector.collect_player(player_tag)
    elif clan_tag:
        total = collector.collect_clan(clan_tag)
    elif top:
        total = collector.collect_top_players(top, location)
    elif top_clans:
        total = collector.collect_top_clans(top_clans, members_per_clan, location)
    elif path_of_legend:
        total = collector.collect_path_of_legend(path_of_legend, pol_season, pol_after)
    else:
        console.print(
            "[red]Specify a player tag, --clan, --top, --top-clans, or --pol.[/red]"
        )
        console.print("Example: cr-deck fetch #ABC123")
        console.print("Example: cr-deck fetch --clan #CLANTAG")
        console.print("Example: cr-deck fetch --top 50")
        console.print("Example: cr-deck fetch --top-clans 40  # ~10k battles")
        console.print(
            "Example: cr-deck fetch --top-clans 10 --all-regions  # all 5 regions"
        )
        console.print("Example: cr-deck fetch --pol 200  # top PoL players")
        raise typer.Exit(code=1)

    if player_tag:
        source = player_tag
    elif clan_tag:
        source = clan_tag
    elif top:
        source = f"top_{top}"
    elif top_clans:
        source = f"top_clans_{top_clans}_{'all' if all_regions else location}"
    elif path_of_legend:
        source = f"pol_{path_of_legend}"
    else:
        source = "unknown"
    collector.db.log_fetch(source=source, battles_added=total)
    collector.client.close()

    stats = collector.db.get_fetch_stats()
    console.print(
        f"\n[bold]📊 Database:[/bold] {stats['total_battles']} battles from {stats['unique_players']} players"
    )

    if recompute and total > 0:
        with console.status("[bold]Recomputing meta stats...[/bold]"):
            cache = compute_and_cache(collector.db)
            console.print(
                f"[green]✅ Meta cache updated: {cache.total_battles} battles, {len(cache.card_stats)} cards analyzed[/green]"
            )


# ── meta ────────────────────────────────────────────────────────


@app.command()
def meta(
    archetypes: bool = typer.Option(
        False, "--archetypes", help="Show archetype clusters"
    ),
    top_cards: int = typer.Option(
        0, "--top-cards", "-n", help="Show top N cards by win rate"
    ),
    min_games: int = typer.Option(
        5, "--min-games", help="Minimum appearances for stats"
    ),
):
    """Show meta snapshot from collected battle data."""
    cache = _load_meta()
    if not cache or cache.total_battles == 0:
        console.print(
            "[yellow]No meta data yet. Run [bold]cr-deck fetch[/bold] first.[/yellow]"
        )
        raise typer.Exit(code=1)

    console.print(f"\n[bold]📊 Meta Snapshot[/bold]")
    console.print(f"  Battles analyzed: {cache.total_battles}")
    console.print(f"  Global win rate: {cache.global_win_rate:.1%}")
    console.print(f"  Cards tracked: {len(cache.card_stats)}")
    console.print(f"  Computed: {cache.computed_at}")
    console.print()

    # Top cards by win rate
    if top_cards > 0 or not archetypes:
        n = top_cards or 15
        console.print(f"[bold]Top {n} Cards by Win Rate[/bold] (min {min_games} games)")
        table = Table(box=box.SIMPLE)
        table.add_column("#", justify="right", style="dim")
        table.add_column("Card")
        table.add_column("Win Rate", justify="right")
        table.add_column("Games", justify="right")
        table.add_column("Avg Deck ⏃", justify="right")

        sorted_cards = sorted(
            [cs for cs in cache.card_stats.values() if cs.appearances >= min_games],
            key=lambda c: c.win_rate,
            reverse=True,
        )[:n]

        for i, cs in enumerate(sorted_cards, 1):
            card = db.get(cs.card_id)
            name = format_card(card) if card else cs.card_id
            table.add_row(
                str(i),
                name,
                f"{cs.win_rate:.1%}",
                str(cs.appearances),
                f"{cs.avg_elixir_in_decks:.1f}",
            )

        console.print(table)

    # Archetypes
    if archetypes and cache.archetypes:
        console.print("\n[bold]Meta Archetypes[/bold]")
        atable = Table(box=box.SIMPLE)
        atable.add_column("Archetype")
        atable.add_column("Win Rate", justify="right")
        atable.add_column("Est. Decks", justify="right")
        atable.add_column("Core Cards")

        for a in sorted(cache.archetypes, key=lambda x: x.win_rate, reverse=True):
            cores = ", ".join(
                db.get(cid).name if db.get(cid) else cid for cid in a.core_cards[:4]
            )
            atable.add_row(a.name, f"{a.win_rate:.1%}", str(a.total_decks), cores)

        console.print(atable)


# ── stats ───────────────────────────────────────────────────────


@app.command()
def stats(
    card_name: str = typer.Argument(..., help="Card name to show stats for"),
    compare: Optional[str] = typer.Option(
        None, "--compare", help="Compare with another card"
    ),
    min_games: int = typer.Option(3, "--min-games", help="Minimum pair appearances"),
):
    """Show data-driven stats for a card."""
    cache = _load_meta()
    if not cache or cache.total_battles == 0:
        console.print(
            "[yellow]No meta data yet. Run [bold]cr-deck fetch[/bold] first.[/yellow]"
        )
        raise typer.Exit(code=1)

    card = db.find(card_name)
    if not card:
        console.print(f"[red]Card not found: {card_name}[/red]")
        raise typer.Exit(code=1)

    cs = cache.get_card(card.id)

    console.print(f"\n[bold]{format_card(card)}[/bold]")
    if cs and cs.appearances >= min_games:
        console.print(f"  Appearances: {cs.appearances} decks")
        console.print(f"  Win Rate: [bold]{cs.win_rate:.1%}[/bold]")
        console.print(f"  Avg Elixir in Deck: {cs.avg_elixir_in_decks:.1f}")

        # Win rate gauge
        wr = cs.win_rate
        color = "green" if wr >= 0.55 else "yellow" if wr >= 0.48 else "red"
        bar_len = int(wr * 30)
        console.print(
            f"  [{color}]{'█' * bar_len}{'░' * (30 - bar_len)}[/{color}] {wr:.1%}"
        )
    else:
        console.print(f"  [dim]Insufficient data (need {min_games}+ games)[/dim]")

    # Top synergies
    top_pairs = cache.get_top_synergies(card.id, limit=8)
    real_pairs = [p for p in top_pairs if p.co_occurrences >= min_games]
    if real_pairs:
        console.print("\n[bold cyan]📊 Top Synergies (data-driven):[/bold cyan]")
        for ps in real_pairs[:8]:
            other_id = ps.card_b if ps.card_a == card.id else ps.card_a
            other_card = db.get(other_id)
            if other_card:
                syn_color = (
                    "green"
                    if ps.synergy_score > 1.1
                    else "yellow"
                    if ps.synergy_score > 0.9
                    else "red"
                )
                console.print(
                    f"  {format_card(other_card)}  "
                    f"[{syn_color}]syn: {ps.synergy_score:.2f}x[/{syn_color}]  "
                    f"pair WR: {ps.pair_win_rate:.1%}  "
                    f"({ps.co_occurrences} games)"
                )

    # Compare
    if compare:
        other_card = db.find(compare)
        if other_card:
            other_cs = cache.get_card(other_card.id)
            console.print(f"\n[bold]🔄 Compare: {format_card(other_card)}[/bold]")
            if other_cs and other_cs.appearances >= min_games:
                console.print(f"  Win Rate: [bold]{other_cs.win_rate:.1%}[/bold]")
                console.print(f"  Appearances: {other_cs.appearances}")
                if cs and cs.appearances >= min_games:
                    diff = cs.win_rate - other_cs.win_rate
                    arrow = "↑" if diff > 0 else "↓" if diff < 0 else "="
                    diff_color = "green" if diff > 0 else "red" if diff < 0 else "dim"
                    console.print(
                        f"  [{diff_color}]{arrow} {abs(diff):.1%} vs {card.name}[/{diff_color}]"
                    )

            # Show their pair stat
            pair_key = f"{min(card.id, other_card.id)}||{max(card.id, other_card.id)}"
            ps = cache.pair_stats.get(pair_key)
            if ps and ps.co_occurrences >= min_games:
                console.print(
                    f"\n  Together: {ps.co_occurrences} games, "
                    f"{ps.pair_win_rate:.1%} win rate, "
                    f"synergy: {ps.synergy_score:.2f}x"
                )


# ── evolve ──────────────────────────────────────────────────────


@app.command()
def evolve(
    generations: int = typer.Option(
        50, "--generations", "-g", help="Evolution generations"
    ),
    population: int = typer.Option(100, "--population", "-p", help="Population size"),
    archetype: Optional[str] = typer.Option(
        None, "--archetype", "-a", help="Archetype: beatdown, cycle, siege, control"
    ),
    seed: Optional[int] = typer.Option(None, "--seed", "-s", help="Random seed"),
    vs_meta: bool = typer.Option(
        False, "--vs-meta", help="Show matchups vs top meta decks"
    ),
):
    """Evolve optimal deck using genetic algorithm."""
    from .builder.predictor import load_predictor, load_xgboost_predictor
    from .builder.ga import GAEngine
    from .data.stats import load_cache

    meta = load_cache()
    predictor = load_xgboost_predictor() or load_predictor()

    if not predictor:
        console.print(
            "[yellow]No predictor trained. Run [bold]cr-deck train[/bold] first.[/yellow]"
        )
        console.print("[dim]Falling back to rule-based scoring...[/dim]")

    # Build meta snapshot for fitness evaluation
    meta_decks: list[Deck] = []
    if meta and meta.top_decks:
        for entry in meta.top_decks[:10]:
            card_ids = entry["deck"].split("|")
            cards = [db.get(cid) for cid in card_ids if db.get(cid)]
            if len(cards) == 8:
                meta_decks.append(Deck(cards=cards))

    ga = GAEngine(
        population_size=population,
        generations=generations,
        predictor=predictor,
        seed=seed,
    )

    best_per_gen = ga.evolve(meta_decks if meta_decks else None, archetype)

    # Show results
    console.print(f"\n[bold]🏆 Evolution Complete[/bold]")
    console.print(f"Generations: {len(best_per_gen)}")

    best_deck, best_score, best_gen = best_per_gen[-1]
    console.print(
        f"Best fitness: [bold green]{best_score:.3f}[/bold green] at generation {best_gen}"
    )

    print_deck(best_deck, "Evolved Deck")
    report = validate_deck(best_deck)
    report.score = best_score * 100
    report.archetype = determine_archetype(best_deck)
    print_deck_report(report)

    # Show improvement over generations
    if len(best_per_gen) > 1:
        console.print("\n[bold]📈 Fitness Progress:[/bold]")
        first_score = best_per_gen[0][1]
        improvement = (best_score - first_score) * 100
        console.print(
            f"  Start: {first_score:.3f} → End: {best_score:.3f} (+{improvement:.1f}%)"
        )

    # Show matchups vs meta
    if vs_meta and meta_decks and predictor:
        console.print("\n[bold]⚔️  Matchups vs Meta:[/bold]")
        for i, md in enumerate(meta_decks[:5]):
            pred = predictor.predict(best_deck, md)
            color = "green" if pred > 0.5 else "red"
            card_names = " | ".join(c.name for c in md.cards[:4])
            console.print(f"  vs [{color}]{pred:.1%}[/{color}] — {card_names}...")


# ── matchup ─────────────────────────────────────────────────────


@app.command()
def matchup(
    deck_a: str = typer.Argument(..., help="Deck A: 8 card names in quotes"),
    deck_b: str = typer.Argument(..., help="Deck B: 8 card names in quotes"),
):
    """Predict win probability between two decks."""
    from .builder.predictor import load_predictor, load_xgboost_predictor

    predictor = load_xgboost_predictor() or load_predictor()
    if not predictor:
        console.print("[red]No predictor trained. Run 'cr-deck train' first.[/red]")
        raise typer.Exit(code=1)

    # Parse deck A
    cards_a = _parse_deck_string(deck_a)
    if len(cards_a) != 8:
        console.print(f"[red]Deck A: expected 8 cards, got {len(cards_a)}[/red]")
        raise typer.Exit(code=1)

    # Parse deck B
    cards_b = _parse_deck_string(deck_b)
    if len(cards_b) != 8:
        console.print(f"[red]Deck B: expected 8 cards, got {len(cards_b)}[/red]")
        raise typer.Exit(code=1)

    deck_a_obj = Deck(cards=cards_a)
    deck_b_obj = Deck(cards=cards_b)

    prob = predictor.predict(deck_a_obj, deck_b_obj)

    console.print(f"\n[bold]⚔️  Matchup Prediction[/bold]")
    console.print(f"Deck A: {' | '.join(format_card(c) for c in cards_a)}")
    console.print(f"Deck B: {' | '.join(format_card(c) for c in cards_b)}")
    console.print()

    color_a = "green" if prob > 0.5 else "red"
    color_b = "red" if prob > 0.5 else "green"
    console.print(f"  Deck A wins: [{color_a} bold]{prob:.1%}[/{color_a} bold]")
    console.print(f"  Deck B wins: [{color_b} bold]{1 - prob:.1%}[/{color_b} bold]")

    # Show card contributions
    if predictor._trained:
        console.print("\n[dim]Top cards favoring Deck A:[/dim]")
        strengths = predictor.get_card_strength()
        a_ids = {c.id for c in cards_a}
        for card_id, weight in strengths[:5]:
            card = db.get(card_id)
            if card and card.id in a_ids:
                console.print(f"  {format_card(card)}: +{weight:.3f}")


def _parse_deck_string(s: str) -> list:
    """Parse card names from a string. Use commas or line breaks as separators."""
    result = []

    # Split by comma or newline
    parts = s.replace("\n", ",").split(",")

    for part in parts:
        part = part.strip().replace("_", " ")
        if not part:
            continue
        card = db.find(part)
        if card:
            result.append(card)
        else:
            # Try removing dots for matching (e.g., "P.E.K.K.A." -> "PEKKA")
            no_dots = part.replace(".", "")
            card = db.find(no_dots)
            if card:
                result.append(card)
            else:
                console.print(f"[yellow]Card not found: {part}[/yellow]")
    return result


# ── recommend ───────────────────────────────────────────────────


@app.command()
def recommend(
    player_tag: str = typer.Argument(..., help="Your player tag (e.g., #ABC123)"),
    count: int = typer.Option(5, "--count", "-n", help="Number of decks to recommend"),
    min_level: int = typer.Option(
        11, "--min-level", "-l", help="Minimum card level to consider"
    ),
    archetype: Optional[str] = typer.Option(
        None, "--archetype", "-a", help="Archetype filter"
    ),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        "-k",
        help="Clash Royale API key",
        envvar="CLASH_ROYALE_API_KEY",
    ),
):
    """Get personalized deck recommendations based on your card levels."""
    from .builder.predictor import load_predictor, load_xgboost_predictor
    from .analyzer.personal import PersonalRecommender

    key = api_key or os.environ.get("CLASH_ROYALE_API_KEY", "")
    if not key:
        console.print("[red]API key required.[/red]")
        raise typer.Exit(code=1)

    client = ClashRoyaleClient(key)
    predictor = load_xgboost_predictor() or load_predictor()

    try:
        recommender = PersonalRecommender(client, predictor)

        with console.status(
            f"[bold]Analyzing {player_tag}'s card collection...[/bold]"
        ):
            results = recommender.recommend(
                player_tag,
                count=count,
                min_level=min_level,
                archetype=archetype,
            )

        if not results:
            console.print("[red]Could not generate recommendations.[/red]")
            raise typer.Exit(code=1)

        player = results[0][2]
        console.print(
            f"\n[bold]👤 {player.name}[/bold] — 🏆 {player.trophies} trophies"
        )
        console.print(
            f"[dim]Cards at level {min_level}+ considered for recommendations[/dim]"
        )

        for rank, (deck, score, _) in enumerate(results, 1):
            avg_elixir = deck.avg_elixir
            archetype_name = determine_archetype(deck)
            console.print(
                f"\n[bold]#{rank}[/bold] Score: [green]{score:.1%}[/green] | {avg_elixir:.1f}⏃ | {archetype_name}"
            )
            card_names = " | ".join(format_card(c) for c in deck.cards)
            console.print(f"   {card_names}")

    finally:
        client.close()


# ── train ───────────────────────────────────────────────────────


@app.command()
def train(
    k: int = typer.Option(32, "--factors", "-k", help="FM latent factor dimensions"),
    epochs: int = typer.Option(100, "--epochs", "-e", help="Training epochs"),
    model: str = typer.Option(
        "xgb",
        "--model",
        "-m",
        help="Model type: xgb (XGBoost) or fm (Factorization Machine)",
    ),
):
    """Train the matchup predictor on collected battles."""
    from .builder.predictor import train_predictor, train_xgboost
    from .data.database import BattleDB

    db_battle = BattleDB()
    n = db_battle.count_battles()
    if n == 0:
        console.print("[red]No battles in database. Run 'cr-deck fetch' first.[/red]")
        raise typer.Exit(code=1)

    if model == "xgb":
        console.print(f"Training XGBoost on {n} battles...")
        pred = train_xgboost(db_battle, verbose=True)

        console.print("\n[bold]📊 Card Importance (top 10):[/bold]")
        for card_id, imp in pred.get_card_strength()[:10]:
            card = db.get(card_id)
            name = card.name if card else card_id
            console.print(f"  {imp:.4f} {name}")

        console.print(
            "\n[dim]XGBoost doesn't expose pairwise synergies. "
            "Use FM (--model fm) for that.[/dim]"
        )
    else:
        console.print(f"Training FM (k={k}) on {n} battles...")
        fm = train_predictor(db_battle, k=k, epochs=epochs, verbose=True)

        console.print("\n[bold]📊 Learned Card Strengths (top 10):[/bold]")
        for card_id, weight in fm.get_card_strength()[:10]:
            card = db.get(card_id)
            name = card.name if card else card_id
            color = "green" if weight > 0 else "red"
            console.print(f"  [{color}]{weight:+.3f}[/{color}] {name}")

        console.print("\n[bold]🔗 Top Synergies:[/bold]")
        seen_pairs: set[str] = set()
        shown = 0
        for card_id, _ in fm.get_card_strength():
            if shown >= 5:
                break
            pairs = fm.get_top_synergies(card_id, top_k=1)
            for partner_id, score in pairs:
                pair_key = "|".join(sorted([card_id, partner_id]))
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                c1 = db.get(card_id)
                c2 = db.get(partner_id)
                if c1 and c2 and score > 0.05:
                    console.print(
                        f"  {format_card(c1)} + {format_card(c2)}: {score:.3f}"
                    )
                    shown += 1
                    break


# ── collections ──────────────────────────────────────────────────


@app.command()
def collections(
    player_tag: str = typer.Argument(..., help="Your player tag"),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        "-k",
        help="Clash Royale API key",
        envvar="CLASH_ROYALE_API_KEY",
    ),
):
    """Show your card collection levels."""
    from .analyzer.personal import PersonalRecommender

    key = api_key or os.environ.get("CLASH_ROYALE_API_KEY", "")
    if not key:
        console.print("[red]API key required.[/red]")
        raise typer.Exit(code=1)

    client = ClashRoyaleClient(key)
    try:
        recommender = PersonalRecommender(client)
        summary = recommender.get_card_level_summary(player_tag)

        console.print(
            f"\n[bold]👤 {summary['player_name']}[/bold] — 🏆 {summary['trophies']} trophies"
        )
        console.print(f"Cards in collection: {summary['cards_owned']}")
        console.print(f"Average level: {summary['avg_level']:.1f}")
        console.print(f"At level 11+: {summary['cards_at_11_plus']}")
        console.print(f"At level 14+: {summary['cards_at_14_plus']}")

        # Level distribution bar
        console.print("\n[bold]Level Distribution:[/bold]")
        dist = summary["level_distribution"]
        max_count = max(dist.values()) if dist else 1
        for level in range(1, 16):
            count = dist.get(level, 0)
            if count > 0:
                bar = "█" * int(count / max_count * 30)
                console.print(f"  Lvl {level:2d}: {bar} {count}")

    finally:
        client.close()


def main():
    app()


if __name__ == "__main__":
    main()
