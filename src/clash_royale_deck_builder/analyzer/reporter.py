"""Format deck analysis and generation results using Rich."""

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import box

from ..models.card import Card, CardType, Rarity
from ..models.deck import Deck, DeckReport, DeckValidationError
from ..builder.scorer import score_deck
from ..builder.rules import determine_archetype

console = Console()

RARITY_COLORS = {
    Rarity.COMMON: "grey70",
    Rarity.RARE: "bright_yellow",
    Rarity.EPIC: "purple",
    Rarity.LEGENDARY: "cyan",
    Rarity.CHAMPION: "gold1",
}

RARITY_EMOJI = {
    Rarity.COMMON: "⬜",
    Rarity.RARE: "🟨",
    Rarity.EPIC: "🟪",
    Rarity.LEGENDARY: "🟦",
    Rarity.CHAMPION: "🟫",
}


def format_card(card: Card) -> str:
    """Format a single card name with rarity color."""
    color = RARITY_COLORS.get(card.rarity, "white")
    emoji = RARITY_EMOJI.get(card.rarity, "")
    return f"[{color}]{emoji} {card.name} ({card.elixir}⏃)[/{color}]"


def print_deck(deck: Deck, title: str = "Deck"):
    """Display a deck as a formatted table."""
    avg = deck.avg_elixir
    archetype = determine_archetype(deck)
    dmg = score_deck(deck)

    # Build table
    table = Table(
        title=f"{title} — {archetype} | Avg Elixir: {avg:.1f} | Score: {dmg:.0f}/100",
        box=box.ROUNDED,
        title_style="bold",
    )
    table.add_column("#", style="dim", width=3)
    table.add_column("Card", style="bold")
    table.add_column("Elixir", justify="center")
    table.add_column("Rarity", justify="center")
    table.add_column("Type", justify="center")
    table.add_column("Roles")

    for i, card in enumerate(deck.cards, 1):
        rarity_color = RARITY_COLORS.get(card.rarity, "white")
        roles = ", ".join(r.value.replace("_", " ") for r in card.roles[:3])
        if len(card.roles) > 3:
            roles += f" +{len(card.roles) - 3}"
        table.add_row(
            str(i),
            format_card(card),
            str(card.elixir),
            f"[{rarity_color}]{card.rarity.value}[/{rarity_color}]",
            card.type.value,
            roles if roles else "—",
        )

    console.print(table)


def print_deck_report(report: DeckReport, player_name: str = ""):
    """Display a full deck analysis report."""
    if player_name:
        console.print(f"\n[bold]👤 {player_name}'s Deck Analysis[/bold]")
        console.print("─" * 50)

    # Score gauge
    score_color = (
        "green" if report.score >= 70 else "yellow" if report.score >= 50 else "red"
    )
    console.print(
        f"\nScore: [{score_color} bold]{report.score:.0f}/100[/{score_color} bold]  "
        f"Avg Elixir: {report.avg_elixir:.1f}  "
        f"Archetype: [bold]{report.archetype}[/bold]"
    )

    # Errors
    if report.errors:
        console.print("\n[bold red]❌ Issues:[/bold red]")
        for err in report.errors:
            console.print(f"  • {err.message}")

    # Warnings
    if report.warnings:
        console.print("\n[bold yellow]⚠️  Warnings:[/bold yellow]")
        for w in report.warnings:
            console.print(f"  • {w.message}")

    # Elixir distribution
    if report.avg_elixir > 0:
        console.print("\n[bold]Elixir Distribution:[/bold]")
        if report.avg_elixir < 3.0:
            icon = "🐇"
            desc = "Very fast cycle"
        elif report.avg_elixir < 3.5:
            icon = "🐎"
            desc = "Fast cycle / control"
        elif report.avg_elixir < 4.0:
            icon = "🐘"
            desc = "Balanced / control"
        elif report.avg_elixir < 4.5:
            icon = "🦍"
            desc = "Heavy / beatdown"
        else:
            icon = "🐢"
            desc = "Very heavy"
        console.print(f"  {icon} {desc} ({report.avg_elixir:.1f} avg)")

    if not report.errors and not report.warnings:
        console.print(
            "\n[bold green]✅ Deck looks solid! No issues found.[/bold green]"
        )


def print_suggestions(suggestions: list[str]):
    """Display improvement suggestions."""
    if not suggestions:
        return
    console.print("\n[bold cyan]💡 Suggestions:[/bold cyan]")
    for i, s in enumerate(suggestions, 1):
        console.print(f"  {i}. {s}")


def print_deck_list(decks: list[tuple[Deck, float]], title: str = "Generated Decks"):
    """Display a list of generated decks with scores."""
    console.print(f"\n[bold]{title}[/bold]")
    console.print("─" * 60)

    for rank, (deck, dmg) in enumerate(decks, 1):
        avg = deck.avg_elixir
        archetype = determine_archetype(deck)
        card_names = " | ".join(format_card(c) for c in deck.cards)
        console.print(
            f"[bold]#{rank}[/bold] [{('green' if dmg >= 70 else 'yellow' if dmg >= 55 else 'red')}]{dmg:.0f} pts[/] "
            f"[dim]{archetype} | {avg:.1f}⏃[/dim]"
        )
        console.print(f"   {card_names}")
        console.print()


def print_card_list(cards: list[Card], title: str = "Cards"):
    """Display a list of cards."""
    table = Table(title=title, box=box.SIMPLE)
    table.add_column("Card", style="bold")
    table.add_column("Elixir", justify="center")
    table.add_column("Rarity")
    table.add_column("Type")
    table.add_column("Roles")

    for card in cards:
        rarity_color = RARITY_COLORS.get(card.rarity, "white")
        roles = ", ".join(r.value.replace("_", " ") for r in card.roles[:4])
        table.add_row(
            format_card(card),
            str(card.elixir),
            f"[{rarity_color}]{card.rarity.value}[/{rarity_color}]",
            card.type.value,
            roles if roles else "—",
        )

    console.print(table)
