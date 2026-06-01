"""SQLite storage for battle data."""

import json
import sqlite3
from pathlib import Path
from typing import Optional


class BattleDB:
    """SQLite database for storing Clash Royale battle logs."""

    def __init__(self, db_path: Optional[Path] = None):
        if db_path is None:
            db_path = Path(__file__).parent.parent.parent.parent / "data" / "battles.db"
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_db(self):
        with self._connect() as conn:
            # Create base tables (without battle_type for backward compat)
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS battles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    player_tag TEXT NOT NULL,
                    player_name TEXT,
                    battle_time TEXT NOT NULL,
                    game_mode TEXT,
                    arena_name TEXT,
                    deck TEXT NOT NULL,
                    opponent_deck TEXT NOT NULL,
                    won INTEGER NOT NULL,
                    crowns INTEGER DEFAULT 0,
                    opponent_crowns INTEGER DEFAULT 0,
                    trophy_change INTEGER DEFAULT 0,
                    UNIQUE(player_tag, battle_time, deck)
                );

                CREATE TABLE IF NOT EXISTS fetch_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    fetched_at TEXT DEFAULT (datetime('now')),
                    battles_added INTEGER DEFAULT 0,
                    errors TEXT
                );
            """)
            # Migration: add battle_type column if it doesn't exist
            try:
                conn.execute(
                    "ALTER TABLE battles ADD COLUMN battle_type TEXT DEFAULT ''"
                )
            except sqlite3.OperationalError:
                pass  # Column already exists
            # Migration: add season column
            try:
                conn.execute("ALTER TABLE battles ADD COLUMN season TEXT DEFAULT ''")
            except sqlite3.OperationalError:
                pass  # Column already exists
            # Indices (safe to create after migration)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_battles_type ON battles(battle_type)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_battles_season ON battles(season)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_battles_player ON battles(player_tag)"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_battles_won ON battles(won)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_battles_time ON battles(battle_time)"
            )

    def insert_battle(
        self,
        player_tag: str,
        player_name: str,
        battle_time: str,
        game_mode: str,
        arena_name: str,
        deck: list[str],
        opponent_deck: list[str],
        won: bool,
        crowns: int = 0,
        opponent_crowns: int = 0,
        trophy_change: int = 0,
        battle_type: str = "",
        season: str = "",
    ) -> bool:
        """Insert a battle. Returns True if inserted, False if duplicate."""
        with self._connect() as conn:
            try:
                conn.execute(
                    """INSERT OR IGNORE INTO battles
                       (player_tag, player_name, battle_time, battle_type, season, game_mode, arena_name,
                        deck, opponent_deck, won, crowns, opponent_crowns, trophy_change)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        player_tag,
                        player_name,
                        battle_time,
                        battle_type,
                        season,
                        game_mode,
                        arena_name,
                        json.dumps(deck),
                        json.dumps(opponent_deck),
                        1 if won else 0,
                        crowns,
                        opponent_crowns,
                        trophy_change,
                    ),
                )
                return conn.total_changes > 0
            except sqlite3.IntegrityError:
                return False

    def insert_batch(self, battles: list[dict]) -> int:
        """Batch insert. Returns count of new rows."""
        count = 0
        with self._connect() as conn:
            for b in battles:
                try:
                    before = conn.total_changes
                    conn.execute(
                        """INSERT OR IGNORE INTO battles
                           (player_tag, player_name, battle_time, battle_type, season, game_mode, arena_name,
                            deck, opponent_deck, won, crowns, opponent_crowns, trophy_change)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            b["player_tag"],
                            b.get("player_name", ""),
                            b["battle_time"],
                            b.get("battle_type", ""),
                            b.get("season", ""),
                            b.get("game_mode", ""),
                            b.get("arena_name", ""),
                            json.dumps(b["deck"]),
                            json.dumps(b["opponent_deck"]),
                            1 if b.get("won") else 0,
                            b.get("crowns", 0),
                            b.get("opponent_crowns", 0),
                            b.get("trophy_change", 0),
                        ),
                    )
                    if conn.total_changes > before:
                        count += 1
                except sqlite3.IntegrityError:
                    pass
        return count

    def log_fetch(self, source: str, battles_added: int, errors: str = ""):
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO fetch_log (source, battles_added, errors) VALUES (?, ?, ?)",
                (source, battles_added, errors),
            )

    def count_battles(self) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM battles").fetchone()[0]

    def get_all_battles(
        self,
        battle_types: Optional[list[str]] = None,
        season: Optional[str] = None,
    ) -> list[dict]:
        """Get all battles for stats computation. Optionally filter by type(s)
        and/or season."""
        with self._connect() as conn:
            conditions = []
            params: list[str] = []

            if battle_types:
                placeholders = ",".join("?" * len(battle_types))
                conditions.append(f"battle_type IN ({placeholders})")
                params.extend(battle_types)

            if season:
                conditions.append("season = ?")
                params.append(season)

            if conditions:
                where = " WHERE " + " AND ".join(conditions)
                rows = conn.execute(
                    f"SELECT * FROM battles{where} ORDER BY battle_time DESC",
                    params,
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM battles ORDER BY battle_time DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    def get_player_battles(self, player_tag: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM battles WHERE player_tag = ? ORDER BY battle_time DESC",
                (player_tag,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_unique_players(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT DISTINCT player_tag FROM battles").fetchall()
            return [r[0] for r in rows]

    def get_fetch_stats(self) -> dict:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM battles").fetchone()[0]
            unique_players = conn.execute(
                "SELECT COUNT(DISTINCT player_tag) FROM battles"
            ).fetchone()[0]
            last_fetch = conn.execute(
                "SELECT * FROM fetch_log ORDER BY id DESC LIMIT 1"
            ).fetchone()
            return {
                "total_battles": total,
                "unique_players": unique_players,
                "last_fetch": dict(last_fetch) if last_fetch else None,
            }
