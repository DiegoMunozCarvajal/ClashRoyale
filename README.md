# Clash Royale Deck Builder

CLI tool to analyze the Clash Royale meta, generate optimized decks, and get personalized recommendations based on your card collection.

## Features

- **Meta Analysis** — Fetch battle data from the official Clash Royale API and compute win rates, card synergies, and archetype clusters.
- **Deck Generation** — Generate optimized decks using meta-driven scoring and rule-based validation.
- **Genetic Algorithm** — Evolve decks over generations with ML-powered fitness evaluation.
- **Matchup Prediction** — Train XGBoost or Factorization Machine models to predict win probability between any two decks.
- **Personalized Recommendations** — Get deck suggestions tailored to your card levels.
- **Card Lookup** — Search cards, view stats, counters, and synergies.

## Installation

```bash
# Clone the repo
git clone https://github.com/DiegoMunozCarvajal/ClashRoyale.git
cd ClashRoyale

# Install with uv
uv sync
```

Requires Python >=3.12.

## Quick Start

```bash
# Set your API key (get one at developer.clashroyale.com)
export CLASH_ROYALE_API_KEY="your-key-here"

# Fetch top player battles to build meta data (~10k battles)
cr-deck fetch --top-clans 10 --all-regions

# View meta snapshot
cr-deck meta --top-cards 15

# Generate 3 optimized decks
cr-deck build 3

# See what your current deck looks like
cr-deck analyze #PLAYERTAG
```

## Commands

| Command       | Description                                |
| ------------- | ------------------------------------------ |
| `fetch`       | Collect battle data from Clash Royale API  |
| `meta`        | Show meta snapshot (win rates, archetypes) |
| `build`       | Generate optimized decks                   |
| `evolve`      | Evolve decks via genetic algorithm         |
| `analyze`     | Analyze a player's current deck            |
| `recommend`   | Personalized deck recommendations          |
| `validate`    | Validate a deck against building rules     |
| `matchup`     | Predict win probability between two decks  |
| `cards`       | Search and filter cards                    |
| `counters`    | Show counters and synergies for a card     |
| `stats`       | Data-driven stats for a card               |
| `train`       | Train ML predictor on collected battles    |
| `collections` | Show your card levels                      |
| `info`        | Deck building rules and tips               |

### Fetch Options

```bash
cr-deck fetch #PLAYERTAG            # Single player
cr-deck fetch --clan #CLANTAG       # Entire clan
cr-deck fetch --top 50              # Top 50 leaderboard
cr-deck fetch --top-clans 10        # Top 10 clans (~2.5k battles)
cr-deck fetch --top-clans 10 --all-regions  # All 5 regions (~12k battles)
cr-deck fetch --pol 200             # Top 200 Path of Legends
```

### Deck Building

```bash
cr-deck build 5                     # Generate 5 decks
cr-deck build 3 --archetype cycle   # Only cycle decks
cr-deck build 2 --seed 42           # Reproducible results
cr-deck build 1 --no-meta           # Rule-based only (no data)
```

### ML Training

```bash
cr-deck train                       # Train XGBoost (default)
cr-deck train --model fm --factors 64  # Factorization Machine
```

## Architecture

```
src/clash_royale_deck_builder/
├── api/          # Clash Royale API client + rate limiter
├── analyzer/     # Deck analysis, personal recommendations, reporting
├── builder/      # Deck engine, GA, ML predictors, scoring, rules
├── data/         # Card database, battle collector, SQLite storage, stats
├── models/       # Card and Deck data models
└── cli.py        # Typer CLI entry point
```

## Data

Battle data is stored locally in `data/battles.db` (SQLite). Meta caches are JSON files in `data/`. Re-fetch periodically to keep meta current — the meta shifts with balance changes.

## API Key

Get a key at [developer.clashroyale.com](https://developer.clashroyale.com). Set via:

- Environment: `CLASH_ROYALE_API_KEY`
- Flag: `--api-key` on any command that needs it

## License

MIT
