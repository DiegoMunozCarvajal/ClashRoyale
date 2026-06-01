"""Battle log collector — fetches battles from CR API and stores in SQLite."""

import time
from typing import Optional

from rich.console import Console

from ..api.client import ClashRoyaleClient
from ..api.rate_limiter import RateLimiter
from ..data.card_db import db as card_db
from ..data.database import BattleDB

console = Console()


class BattleCollector:
    """Fetches battle logs from the Clash Royale API and stores them locally."""

    def __init__(self, api_key: str, db: Optional[BattleDB] = None):
        self.client = ClashRoyaleClient(api_key)
        self.db = db or BattleDB()
        self.limiter = RateLimiter(max_requests=60, per_seconds=60.0)

    def collect_player(self, player_tag: str) -> int:
        """Fetch battle log for a single player. Returns battles added."""
        console.print(f"Fetching battles for [bold]{player_tag}[/bold]...")
        self.limiter.wait()

        try:
            battles = self.client.get_battle_log(clean_tag(player_tag))
        except Exception as e:
            console.print(f"  [red]Error: {e}[/red]")
            return 0

        added = 0
        for b in battles:
            # Extract deck from team (player's side)
            player_team = b.team or []
            opponent_team = b.opponent or []

            player_deck = self._extract_deck(player_team, player_tag)
            opponent_deck = self._extract_deck(opponent_team)

            if not player_deck:
                continue

            # Determine if won (player's crowns > opponent's)
            player_crowns = sum(t.get("crowns", 0) for t in player_team)
            opponent_crowns = sum(t.get("crowns", 0) for t in opponent_team)
            won = player_crowns > opponent_crowns

            # Get arena
            arena_name = ""
            if b.arena:
                arena_name = b.arena.get("name", "")

            if self.db.insert_battle(
                player_tag=clean_tag(player_tag),
                player_name="",
                battle_time=b.battle_time,
                battle_type=b.type,
                season=getattr(self, "_current_season", ""),
                game_mode=b.game_mode.get("name", "") if b.game_mode else "",
                arena_name=arena_name,
                deck=player_deck,
                opponent_deck=opponent_deck,
                won=won,
                crowns=player_crowns,
                opponent_crowns=opponent_crowns,
            ):
                added += 1

        console.print(f"  Added {added} new battle(s)")
        return added

    def collect_clan(self, clan_tag: str) -> int:
        """Fetch battles for all members of a clan."""
        console.print(f"Fetching clan [bold]{clan_tag}[/bold] members...")
        self.limiter.wait()

        try:
            clan = self.client.get_clan(clean_tag(clan_tag))
        except Exception as e:
            console.print(f"  [red]Error fetching clan: {e}[/red]")
            return 0

        members = clan.get("memberList", [])
        console.print(f"  Found {len(members)} member(s)")

        total_added = 0
        for i, member in enumerate(members):
            tag = member.get("tag", "")
            if tag:
                console.print(f"  [{i + 1}/{len(members)}] {member.get('name', tag)}")
                total_added += self.collect_player(tag)

        return total_added

    def collect_top_players(
        self, count: int = 50, location_id: str = "57000000"
    ) -> int:
        """Fetch battles from top players via leaderboards.

        The /locations/{id}/rankings/players endpoint doesn't work (404).
        Instead, use /leaderboards which returns event leaderboards with player tags.
        """
        console.print(f"Fetching top players from leaderboards...")

        self.limiter.wait()
        try:
            resp = self.client._client.get("/leaderboards")
            resp.raise_for_status()
            leaderboards = resp.json().get("items", [])
        except Exception as e:
            console.print(f"  [red]Error fetching leaderboards: {e}[/red]")
            return 0

        console.print(f"  Got {len(leaderboards)} leaderboard(s)")

        total_added = 0
        players_processed = 0
        seen_tags: set[str] = set()

        for lb in leaderboards:
            if players_processed >= count:
                break

            lb_id = lb.get("id")
            lb_name = lb.get("name", "unnamed")
            console.print(f"  Leaderboard: {lb_name}")

            self.limiter.wait()
            try:
                lb_resp = self.client._client.get(
                    f"/leaderboard/{lb_id}",
                    params={"limit": min(count - players_processed, 50)},
                )
                lb_resp.raise_for_status()
                entries = lb_resp.json().get("items", [])
            except Exception as e:
                console.print(f"    [red]Error: {e}[/red]")
                continue

            for entry in entries:
                if players_processed >= count:
                    break
                tag = entry.get("tag", "")
                if tag in seen_tags:
                    continue
                seen_tags.add(tag)

                name = entry.get("name", "")
                score = entry.get("score", 0)
                console.print(
                    f"    [{players_processed + 1}/{count}] {name} ({tag}) score={score}"
                )
                total_added += self.collect_player(tag)
                players_processed += 1

        return total_added

    def collect_top_clans(
        self,
        clan_count: int = 10,
        members_per_clan: int = 50,
        location_id: str = "57000000",
    ) -> int:
        """Fetch battles from top clans' members. Best way to get bulk data.

        Top 50 clans × 50 members = 2500 players → ~12k battles.
        """
        console.print(f"Fetching top {clan_count} clans from location {location_id}...")

        self.limiter.wait()
        try:
            resp = self.client._client.get(
                f"/locations/{location_id}/rankings/clans",
                params={"limit": min(clan_count, 50)},
            )
            resp.raise_for_status()
            clans = resp.json().get("items", [])
        except Exception as e:
            console.print(f"  [red]Error fetching clan rankings: {e}[/red]")
            return 0

        console.print(f"  Got {len(clans)} top clan(s)")

        total_added = 0
        players_total = 0
        seen_tags: set[str] = set()

        for clan_idx, clan_rank in enumerate(clans):
            clan_tag = clan_rank.get("tag", "")
            clan_name = clan_rank.get("name", "")

            self.limiter.wait()
            try:
                encoded_tag = clean_tag(clan_tag).replace("#", "%23")
                clan_resp = self.client._client.get(f"/clans/{encoded_tag}")
                clan_resp.raise_for_status()
                members = clan_resp.json().get("memberList", [])
            except Exception as e:
                console.print(f"  Clan {clan_name}: [red]Error: {e}[/red]")
                continue

            members_sorted = sorted(
                members, key=lambda m: m.get("trophies", 0), reverse=True
            )[:members_per_clan]

            console.print(
                f"  [{clan_idx + 1}/{len(clans)}] {clan_name}: {len(members_sorted)} members"
            )

            for member in members_sorted:
                tag = member.get("tag", "")
                if tag in seen_tags:
                    continue
                seen_tags.add(tag)
                total_added += self.collect_player(tag)
                players_total += 1

        console.print(
            f"\nTotal: {total_added} new battles from {players_total} players"
        )
        return total_added

    def collect_path_of_legend(
        self,
        count: int = 100,
        season: Optional[str] = None,
        start_after: Optional[str] = None,
    ) -> int:
        """Fetch battles from top Path of Legends players (global ranking).

        These players are the best competitive ladder players — their recent
        battles are almost exclusively pathOfLegend/PvP (constructed deck).

        Args:
            count: Number of players to fetch.
            season: Season ID in YYYY-MM format (e.g. '2026-04').
            start_after: Pagination cursor to skip N players.
                         Use 'eyJwb3MiOjIwMH0' to start from rank 200,
                         'eyJwb3MiOjUwMH0' for rank 500, etc.
                         Base64 of '{\"pos\": N}'.
        """
        if season:
            url = f"/locations/global/pathoflegend/{season}/rankings/players"
            desc = f"top {count} PoL players (season {season})"
        else:
            url = "/locations/global/pathoflegend/players"
            desc = f"top {count} PoL players (current)"

        # Tag all battles from this fetch with the season
        self._current_season = season or ""

        if start_after:
            desc += f" starting after cursor {start_after[:20]}..."

        console.print(f"Fetching {desc}...")

        total_added = 0
        players_processed = 0
        seen_tags: set[str] = set()
        after_cursor: str | None = start_after

        while players_processed < count:
            params = {"limit": min(count - players_processed, 200)}
            if after_cursor:
                params["after"] = after_cursor

            self.limiter.wait()
            try:
                resp = self.client._client.get(url, params=params)
                resp.raise_for_status()
                data = resp.json()
                entries = data.get("items", [])
                # Get cursor for next page
                cursors = data.get("paging", {}).get("cursors", {})
                after_cursor = cursors.get("after", "")
            except Exception as e:
                console.print(f"  [red]Error fetching rankings: {e}[/red]")
                break

            if not entries:
                break

            for entry in entries:
                if players_processed >= count:
                    break
                tag = entry.get("tag", "")
                if tag in seen_tags:
                    continue
                seen_tags.add(tag)

                name = entry.get("name", "")
                rank = entry.get("rank", "?")
                elo = entry.get("eloRating", "?")
                console.print(
                    f"  [{players_processed + 1}/{count}] #{rank} {name} "
                    f"(elo={elo}) ({tag})"
                )
                total_added += self.collect_player(tag)
                players_processed += 1

            # Stop if no cursor for next page
            if not after_cursor:
                break

        console.print(
            f"\nTotal: {total_added} new battles from {players_processed} players"
        )
        return total_added

    def _extract_deck(self, team: list[dict], player_tag: str = "") -> list[str]:
        """Extract card names from a team's deck data.

        For 2v2 battles, matches the specific player by tag.
        Falls back to first team member if tag not found.
        """
        clean_player_tag = clean_tag(player_tag) if player_tag else ""

        # If we have a player tag, find that specific member
        if clean_player_tag:
            for member in team:
                member_tag = member.get("tag", "")
                if member_tag == clean_player_tag:
                    return [
                        card_data.get("name", "")
                        for card_data in member.get("cards", [])
                        if card_data.get("name")
                    ]

        # Fallback: return first member's cards
        for member in team:
            cards = [
                card_data.get("name", "")
                for card_data in member.get("cards", [])
                if card_data.get("name")
            ]
            if cards:
                return cards
        return []


def clean_tag(tag: str) -> str:
    """Ensure tag has # prefix and is uppercase."""
    tag = tag.strip().upper()
    if not tag.startswith("#"):
        tag = f"#{tag}"
    return tag
