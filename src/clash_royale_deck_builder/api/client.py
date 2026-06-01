"""Clash Royale API client."""

import os
from typing import Optional

import httpx
from pydantic import BaseModel

BASE_URL = "https://api.clashroyale.com/v1"


class PlayerAPI(BaseModel):
    tag: str
    name: str
    exp_level: int = 0
    trophies: int = 0
    best_trophies: int = 0
    wins: int = 0
    losses: int = 0
    battle_count: int = 0
    three_crown_wins: int = 0
    challenge_cards_won: int = 0
    challenge_max_wins: int = 0
    tournament_cards_won: int = 0
    tournament_battle_count: int = 0
    role: str = ""
    clan: Optional[dict] = None
    arena: Optional[dict] = None
    current_deck: list[dict] = []
    current_favourite_card: Optional[dict] = None
    cards: list[dict] = []
    badges: list[dict] = []
    star_points: int = 0
    exp_points: int = 0


class BattleAPI(BaseModel):
    type: str = ""
    battle_time: str = ""
    arena: dict = {}
    game_mode: dict = {}
    deck_selection: str = ""
    team: list[dict] = []
    opponent: list[dict] = []
    challenge: Optional[dict] = None


class ClashRoyaleClient:
    """HTTP client for the official Clash Royale API."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("CLASH_ROYALE_API_KEY", "")
        self._client = httpx.Client(
            base_url=BASE_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "application/json",
            },
            timeout=30.0,
        )

    def _tag(self, tag: str) -> str:
        """URL-encode a player/clan tag."""
        return tag.replace("#", "%23")

    def get_player(self, player_tag: str) -> PlayerAPI:
        """Get player information including current deck."""
        resp = self._client.get(f"/players/{self._tag(player_tag)}")
        resp.raise_for_status()
        return PlayerAPI(**resp.json())

    def get_battle_log(self, player_tag: str) -> list[BattleAPI]:
        """Get recent battle log for a player."""
        resp = self._client.get(f"/players/{self._tag(player_tag)}/battlelog")
        resp.raise_for_status()
        return [BattleAPI(**b) for b in resp.json()]

    def get_upcoming_chests(self, player_tag: str) -> dict:
        """Get upcoming chests for a player."""
        resp = self._client.get(f"/players/{self._tag(player_tag)}/upcomingchests")
        resp.raise_for_status()
        return resp.json()

    def get_cards(self) -> list[dict]:
        """Get all available cards from the API."""
        resp = self._client.get("/cards")
        resp.raise_for_status()
        return resp.json()["items"]

    def get_clan(self, clan_tag: str) -> dict:
        """Get clan information."""
        resp = self._client.get(f"/clans/{self._tag(clan_tag)}")
        resp.raise_for_status()
        return resp.json()

    def close(self):
        self._client.close()


def get_client(api_key: Optional[str] = None) -> ClashRoyaleClient:
    return ClashRoyaleClient(api_key)
