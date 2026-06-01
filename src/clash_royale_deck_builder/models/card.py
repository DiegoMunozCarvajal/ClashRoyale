"""Card model."""

from enum import StrEnum
from typing import Optional

from pydantic import BaseModel


class Rarity(StrEnum):
    COMMON = "common"
    RARE = "rare"
    EPIC = "epic"
    LEGENDARY = "legendary"
    CHAMPION = "champion"


class CardType(StrEnum):
    TROOP = "troop"
    BUILDING = "building"
    SPELL = "spell"


class CardRole(StrEnum):
    WIN_CONDITION = "win_condition"
    TANK = "tank"
    TANK_KILLER = "tank_killer"
    SPLASH = "splash"
    ANTI_AIR = "anti_air"
    SPELL_SMALL = "spell_small"
    SPELL_MEDIUM = "spell_medium"
    SPELL_HEAVY = "spell_heavy"
    CYCLE = "cycle"
    BUILDING = "building"
    SUPPORT = "support"
    SIEGE = "siege"
    SWARM = "swarm"


class Target(StrEnum):
    GROUND = "ground"
    AIR = "air"
    BUILDINGS = "buildings"


class Card(BaseModel):
    id: str
    name: str
    elixir: int
    rarity: Rarity
    type: CardType
    roles: list[CardRole] = []
    targets: list[Target] = []
    evolution: bool = False
    evolution_of: str = ""  # Base card ID if this is an evolution (e.g., "knight")
    arena: int = 0
    synergies: list[str] = []

    @property
    def is_evolution(self) -> bool:
        """True if this card IS an evolved version of another card."""
        return bool(self.evolution_of)

    @property
    def base_card_id(self) -> str:
        """Return the effective card ID — base card for evos, self for regular cards."""
        return self.evolution_of if self.evolution_of else self.id

    @property
    def is_win_condition(self) -> bool:
        return CardRole.WIN_CONDITION in self.roles

    @property
    def is_spell(self) -> bool:
        return self.type == CardType.SPELL

    @property
    def is_building(self) -> bool:
        return self.type == CardType.BUILDING

    @property
    def hits_air(self) -> bool:
        return Target.AIR in self.targets

    @property
    def is_tank_killer(self) -> bool:
        return CardRole.TANK_KILLER in self.roles

    @property
    def is_splash(self) -> bool:
        return CardRole.SPLASH in self.roles
