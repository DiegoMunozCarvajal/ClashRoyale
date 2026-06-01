"""Matchup predictor using Factorization Machines.

FM learns latent card vectors and pairwise interactions from battle data.
Prediction: y = bias + sum(w_i * x_i) + 0.5 * sum((Vx)^2 - V^2 x^2)

Where:
  - x_i ∈ {0,1}: card presence in (deck - opponent_deck) difference vector
  - w_i: linear weight (card's standalone strength)
  - V[i]: k-dim latent vector (card's interaction embedding)
  - <V[i], V[j]>: pairwise interaction strength between cards i and j

This naturally discovers card synergies without manual tagging.
"""

import json
import math
from pathlib import Path
from typing import Optional

import numpy as np

from ..models.card import Card
from ..models.deck import Deck
from ..data.card_db import db as card_db
from ..data.database import BattleDB

CACHE_PATH = (
    Path(__file__).parent.parent.parent.parent / "data" / "predictor_cache.json"
)


class FactorizationMachine:
    """Factorization Machine for deck matchup prediction.

    Learns:
    - Card embeddings (k-dim vectors encoding interaction patterns)
    - Linear weights (standalone card strength)
    - Global bias (baseline win rate)

    Training: SGD with binary cross-entropy loss, L2 regularization, Adam.
    """

    def __init__(self, n_cards: int, k: int = 32):
        self.n_cards = n_cards
        self.k = k

        # Parameters
        self.bias = 0.0
        self.W = np.zeros(n_cards)  # Linear weights
        self.V = np.random.normal(0, 0.01, (n_cards, k))  # Latent vectors

        # Adam state
        self._m_bias = 0.0
        self._v_bias = 0.0
        self._m_W = np.zeros(n_cards)
        self._v_W = np.zeros(n_cards)
        self._m_V = np.zeros((n_cards, k))
        self._v_V = np.zeros((n_cards, k))

        self._card_to_idx: dict[str, int] = {}
        self._idx_to_card: dict[int, str] = {}
        self._trained = False

    def _build_index(self, card_ids: list[str]):
        """Map card IDs to array indices."""
        self._card_to_idx = {cid: i for i, cid in enumerate(sorted(card_ids))}
        self._idx_to_card = {i: cid for cid, i in self._card_to_idx.items()}

    def _deck_to_vector(self, deck_cards: list[Card]) -> np.ndarray:
        """Convert deck to binary presence vector."""
        vec = np.zeros(self.n_cards)
        for card in deck_cards:
            idx = self._card_to_idx.get(card.id)
            if idx is not None:
                vec[idx] = 1.0
        return vec

    def _predict_raw(self, x_diff: np.ndarray) -> float:
        """Raw FM prediction score (before sigmoid)."""
        # Linear term
        linear = np.dot(self.W, x_diff)

        # Pairwise interaction term
        # 0.5 * sum_f [(sum_i V[i,f]*x_i)^2 - sum_i V[i,f]^2 * x_i^2]
        xv = x_diff @ self.V  # (k,) vector
        xv2 = (x_diff**2) @ (self.V**2)  # (k,) vector
        interaction = 0.5 * np.sum(xv**2 - xv2)

        return self.bias + linear + interaction

    def predict(self, deck_a: Deck, deck_b: Deck) -> float:
        """Predict P(deck_A beats deck_B)."""
        if not self._trained:
            return 0.5
        vec_a = self._deck_to_vector(deck_a.cards)
        vec_b = self._deck_to_vector(deck_b.cards)
        diff = vec_a - vec_b
        raw = self._predict_raw(diff)
        return 1.0 / (1.0 + math.exp(-raw))  # Sigmoid

    def predict_vs_meta(self, deck: Deck, meta_decks: list[Deck]) -> float:
        """Average predicted win rate against a set of meta decks."""
        if not meta_decks:
            return 0.5
        return float(np.mean([self.predict(deck, md) for md in meta_decks]))

    def train(
        self,
        X_decks: list[list[str]],
        X_opp_decks: list[list[str]],
        y: list[int],
        epochs: int = 100,
        lr: float = 0.01,
        l2_reg: float = 0.001,
        batch_size: int = 32,
        verbose: bool = False,
    ) -> dict:
        """Train FM with Adam on battle data.

        Args:
            X_decks: List of player deck card names per battle
            X_opp_decks: List of opponent deck card names per battle
            y: 1 if player won, 0 if lost
            epochs: Training epochs
            lr: Learning rate
            l2_reg: L2 regularization strength
            batch_size: Mini-batch size
            verbose: Print progress

        Returns:
            Dict with training history (loss, accuracy per epoch)
        """
        # Known API name → DB id aliases
        _ALIASES = {"giant snowball": "snowball"}

        def _resolve_id(api_name: str) -> str | None:
            card = card_db.find(api_name)
            if card:
                return card.id
            # Try alias
            return _ALIASES.get(api_name.lower().strip())

        # Build card index from resolved card IDs
        all_ids: set[str] = set()
        for deck in X_decks:
            for name in deck:
                cid = _resolve_id(name)
                if cid:
                    all_ids.add(cid)
        for deck in X_opp_decks:
            for name in deck:
                cid = _resolve_id(name)
                if cid:
                    all_ids.add(cid)

        self._build_index(list(all_ids))

        # Reinitialize if card count changed
        if self.n_cards != len(self._card_to_idx):
            self.n_cards = len(self._card_to_idx)
            self.W = np.zeros(self.n_cards)
            self.V = np.random.normal(0, 0.01, (self.n_cards, self.k))
            self._m_W = np.zeros(self.n_cards)
            self._v_W = np.zeros(self.n_cards)
            self._m_V = np.zeros((self.n_cards, self.k))
            self._v_V = np.zeros((self.n_cards, self.k))

        # Convert to difference vectors
        n = len(y)
        X_diff = np.zeros((n, self.n_cards))
        for i in range(n):
            deck_ids = [cid for cn in X_decks[i] if (cid := _resolve_id(cn))]
            opp_ids = [cid for cn in X_opp_decks[i] if (cid := _resolve_id(cn))]
            for cid in deck_ids:
                idx = self._card_to_idx.get(cid)
                if idx is not None:
                    X_diff[i, idx] += 1.0
            for cid in opp_ids:
                idx = self._card_to_idx.get(cid)
                if idx is not None:
                    X_diff[i, idx] -= 1.0

        y_arr = np.array(y, dtype=np.float64)

        # Adam training
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        t = 0
        history = {"loss": [], "accuracy": []}

        for epoch in range(epochs):
            # Shuffle
            perm = np.random.permutation(n)
            X_shuffled = X_diff[perm]
            y_shuffled = y_arr[perm]

            epoch_loss = 0.0
            correct = 0

            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                # Forward pass
                # Linear
                linear = X_batch @ self.W

                # Interaction
                xv = X_batch @ self.V  # (batch, k)
                xv2 = (X_batch**2) @ (self.V**2)  # (batch, k)
                interaction = 0.5 * np.sum(xv**2 - xv2, axis=1)  # (batch,)

                raw = self.bias + linear + interaction
                preds = 1.0 / (1.0 + np.exp(-np.clip(raw, -20, 20)))

                # Binary cross-entropy loss
                preds_clipped = np.clip(preds, 1e-7, 1 - 1e-7)
                loss = -np.mean(
                    y_batch * np.log(preds_clipped)
                    + (1 - y_batch) * np.log(1 - preds_clipped)
                )

                # L2 regularization
                l2_loss = l2_reg * (np.sum(self.W**2) + np.sum(self.V**2))
                loss += l2_loss

                epoch_loss += loss * (end - start)
                correct += np.sum((preds >= 0.5) == y_batch)

                # Backward pass (gradients)
                error = preds - y_batch  # (batch,)

                # Bias gradient (no L2 regularization on bias)
                g_bias = np.mean(error)

                # Linear weights gradient
                g_W = (X_batch.T @ error) / len(X_batch)  # (n_cards,)
                g_W += 2 * l2_reg * self.W

                # Latent vectors gradient (vectorized)
                # g_V[i,f] = mean(error * (x_i * (X @ V[:,f]) - V[i,f] * x_i^2))
                xv = X_batch @ self.V  # (batch, k)
                term1 = X_batch.T @ (error[:, None] * xv)  # (n_cards, k)
                term2 = self.V * ((X_batch**2).T @ error)[:, None]  # (n_cards, k)
                g_V = (term1 - term2) / len(X_batch)
                g_V += 2 * l2_reg * self.V

                # Adam update
                t += 1
                lr_t = lr * math.sqrt(1 - beta2**t) / (1 - beta1**t)

                # Bias
                self._m_bias = beta1 * self._m_bias + (1 - beta1) * g_bias
                self._v_bias = beta2 * self._v_bias + (1 - beta2) * g_bias**2
                self.bias -= lr_t * self._m_bias / (math.sqrt(self._v_bias) + eps)

                # W
                self._m_W = beta1 * self._m_W + (1 - beta1) * g_W
                self._v_W = beta2 * self._v_W + (1 - beta2) * g_W**2
                self.W -= lr_t * self._m_W / (np.sqrt(self._v_W) + eps)

                # V
                self._m_V = beta1 * self._m_V + (1 - beta1) * g_V
                self._v_V = beta2 * self._v_V + (1 - beta2) * g_V**2
                self.V -= lr_t * self._m_V / (np.sqrt(self._v_V) + eps)

            avg_loss = epoch_loss / n
            acc = correct / n
            history["loss"].append(avg_loss)
            history["accuracy"].append(acc)

            if verbose and (epoch + 1) % 10 == 0:
                print(
                    f"  Epoch {epoch + 1}/{epochs}: loss={avg_loss:.4f}, acc={acc:.3f}"
                )

        self._trained = True
        return history

    def get_card_strength(self) -> list[tuple[str, float]]:
        """Return cards ranked by linear weight (standalone strength)."""
        items = [
            (self._idx_to_card.get(i, f"card_{i}"), self.W[i])
            for i in range(len(self.W))
        ]
        items.sort(key=lambda x: x[1], reverse=True)
        return items

    def get_top_synergies(
        self, card_id: str, top_k: int = 5
    ) -> list[tuple[str, float]]:
        """Return top interaction partners for a card from latent vectors."""
        idx = self._card_to_idx.get(card_id)
        if idx is None:
            return []
        vec = self.V[idx]
        scores = []
        for other_idx in range(self.n_cards):
            if other_idx == idx:
                continue
            other_vec = self.V[other_idx]
            score = float(np.dot(vec, other_vec))
            scores.append((self._idx_to_card.get(other_idx, ""), score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def to_dict(self) -> dict:
        return {
            "n_cards": self.n_cards,
            "k": self.k,
            "bias": self.bias,
            "W": self.W.tolist(),
            "V": self.V.tolist(),
            "card_to_idx": self._card_to_idx,
            "trained": self._trained,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FactorizationMachine":
        fm = cls(n_cards=data["n_cards"], k=data["k"])
        fm.bias = data["bias"]
        fm.W = np.array(data["W"])
        fm.V = np.array(data["V"])
        fm._card_to_idx = data["card_to_idx"]
        fm._idx_to_card = {i: cid for cid, i in fm._card_to_idx.items()}
        fm._trained = data.get("trained", True)
        return fm

    @classmethod
    def from_cache(
        cls, path: Optional[Path] = None
    ) -> Optional["FactorizationMachine"]:
        p = path or CACHE_PATH
        if not p.exists():
            return None
        return cls.from_dict(json.loads(p.read_text()))

    def save(self, path: Optional[Path] = None):
        p = path or CACHE_PATH
        p.write_text(json.dumps(self.to_dict(), indent=2))


class XGBoostPredictor:
    """XGBoost-based matchup predictor — better accuracy than FM (~59% vs ~55%).

    Uses card presence difference vectors same as FM but captures non-linear
    interactions via gradient-boosted trees.
    """

    def __init__(self):
        self._model = None
        self._card_to_idx: dict[str, int] = {}
        self._idx_to_card: dict[int, str] = {}
        self._n_cards = 0
        self._trained = False

    def _build_index(self, card_ids: list[str]):
        self._card_to_idx = {cid: i for i, cid in enumerate(sorted(card_ids))}
        self._idx_to_card = {i: cid for cid, i in self._card_to_idx.items()}
        self._n_cards = len(self._card_to_idx)

    def _deck_to_vector(self, deck_cards: list[Card]) -> np.ndarray:
        vec = np.zeros(self._n_cards)
        for card in deck_cards:
            idx = self._card_to_idx.get(card.id)
            if idx is not None:
                vec[idx] = 1.0
        return vec

    def predict(self, deck_a: Deck, deck_b: Deck) -> float:
        if not self._trained or self._model is None:
            return 0.5
        vec_a = self._deck_to_vector(deck_a.cards)
        vec_b = self._deck_to_vector(deck_b.cards)
        diff = (vec_a - vec_b).reshape(1, -1)
        return float(self._model.predict_proba(diff)[0, 1])

    def predict_vs_meta(self, deck: Deck, meta_decks: list[Deck]) -> float:
        if not meta_decks:
            return 0.5
        return float(np.mean([self.predict(deck, md) for md in meta_decks]))

    def get_card_strength(self) -> list[tuple[str, float]]:
        """Card strengths from feature importance (gain)."""
        if self._model is None:
            return []
        imp = self._model.feature_importances_
        items = [
            (self._idx_to_card.get(i, f"card_{i}"), float(imp[i]))
            for i in range(len(imp))
        ]
        items.sort(key=lambda x: x[1], reverse=True)
        return items

    def get_top_synergies(
        self, card_id: str, top_k: int = 5
    ) -> list[tuple[str, float]]:
        """XGBoost doesn't have explicit embeddings — use SHAP-like proxy via
        feature importance of card pairs. Returns empty for now."""
        return []

    def to_dict(self) -> dict:
        """Serialize model to JSON-compatible dict."""
        import base64
        import pickle
        import io

        buf = io.BytesIO()
        pickle.dump(self._model, buf)
        model_b64 = base64.b64encode(buf.getvalue()).decode()

        return {
            "model_type": "xgboost",
            "n_cards": self._n_cards,
            "card_to_idx": self._card_to_idx,
            "trained": self._trained,
            "model_base64": model_b64,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "XGBoostPredictor":
        import base64
        import pickle

        pred = cls()
        pred._n_cards = data["n_cards"]
        pred._card_to_idx = data["card_to_idx"]
        pred._idx_to_card = {i: cid for cid, i in pred._card_to_idx.items()}
        pred._trained = data.get("trained", True)

        if "model_base64" in data:
            model_bytes = base64.b64decode(data["model_base64"])
            pred._model = pickle.loads(model_bytes)

        return pred

    @classmethod
    def from_cache(cls, path: Optional[Path] = None) -> Optional["XGBoostPredictor"]:
        p = path or Path(str(CACHE_PATH).replace(".json", "_xgb.json"))
        if not p.exists():
            return None
        return cls.from_dict(json.loads(p.read_text()))

    def save(self, path: Optional[Path] = None):
        p = path or Path(str(CACHE_PATH).replace(".json", "_xgb.json"))
        p.write_text(json.dumps(self.to_dict(), indent=2))


def train_xgboost(
    db: BattleDB,
    battle_types: list[str] | None = None,
    season: Optional[str] = None,
    max_depth: int = 4,
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    reg_lambda: float = 5.0,
    verbose: bool = True,
) -> XGBoostPredictor:
    """Train XGBoost on 1v1 battle data.

    Uses player-level train/test split for honest evaluation.
    """
    from xgboost import XGBClassifier

    if battle_types is None:
        battle_types = ["pathOfLegend"]

    battles = db.get_all_battles(
        battle_types=battle_types if battle_types else None,
        season=season,
    )
    if not battles:
        raise ValueError("No battles in database.")

    X_decks, X_opps, y, p_tags = [], [], [], []
    for b in battles:
        deck = json.loads(b["deck"]) if isinstance(b["deck"], str) else b["deck"]
        opp = (
            json.loads(b["opponent_deck"])
            if isinstance(b["opponent_deck"], str)
            else b["opponent_deck"]
        )
        if deck and opp and len(deck) == 8 and len(opp) == 8:
            X_decks.append(deck)
            X_opps.append(opp)
            y.append(1 if b["won"] else 0)
            p_tags.append(b["player_tag"])

    if verbose:
        print(
            f"Training XGBoost on {len(y)} battles, "
            f"{len(set(sum(X_decks + X_opps, [])))} unique cards"
        )

    # Build card index
    _ALIASES = {"giant snowball": "snowball"}

    def _resolve_id(api_name: str) -> str | None:
        card = card_db.find(api_name)
        if card:
            return card.id
        return _ALIASES.get(api_name.lower().strip())

    all_ids: set[str] = set()
    for deck in X_decks:
        for name in deck:
            cid = _resolve_id(name)
            if cid:
                all_ids.add(cid)
    for deck in X_opps:
        for name in deck:
            cid = _resolve_id(name)
            if cid:
                all_ids.add(cid)

    card_ids = sorted(all_ids)
    card_to_idx = {cid: i for i, cid in enumerate(card_ids)}
    n_cards = len(card_ids)

    # Build diff vectors
    X = np.zeros((len(y), n_cards))
    for i in range(len(y)):
        for cn in X_decks[i]:
            cid = _resolve_id(cn)
            if cid and cid in card_to_idx:
                X[i, card_to_idx[cid]] += 1.0
        for cn in X_opps[i]:
            cid = _resolve_id(cn)
            if cid and cid in card_to_idx:
                X[i, card_to_idx[cid]] -= 1.0

    y_arr = np.array(y)

    # Scale for imbalance
    scale = (y_arr == 0).sum() / max(1, (y_arr == 1).sum())

    # Train
    model = XGBClassifier(
        max_depth=max_depth,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        reg_lambda=reg_lambda,
        reg_alpha=reg_lambda / 2,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale,
        eval_metric="logloss",
        verbosity=0,
        random_state=42,
    )
    model.fit(X, y_arr)

    train_acc = float(model.score(X, y_arr))

    # Evaluate with player-level split (honest metric)
    unique_players = list(set(p_tags))
    rng = np.random.RandomState(42)
    rng.shuffle(unique_players)
    split_idx = int(len(unique_players) * 0.8)
    train_players = set(unique_players[:split_idx])
    test_idx = [i for i, pt in enumerate(p_tags) if pt not in train_players]
    train_idx = [i for i, pt in enumerate(p_tags) if pt in train_players]

    if test_idx and train_idx:
        X_train, y_train = X[train_idx], y_arr[train_idx]
        X_test, y_test = X[test_idx], y_arr[test_idx]

        eval_model = XGBClassifier(
            max_depth=max_depth,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            reg_lambda=reg_lambda,
            reg_alpha=reg_lambda / 2,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale,
            eval_metric="logloss",
            verbosity=0,
            random_state=42,
        )
        eval_model.fit(X_train, y_train)
        train_acc_split = float(eval_model.score(X_train, y_train))
        test_acc = float(eval_model.score(X_test, y_test))

        if verbose:
            print(
                f"Player-level split: train={train_acc_split:.3f}, "
                f"test={test_acc:.3f} "
                f"(train={len(train_idx)}, test={len(test_idx)} battles)"
            )

    # Retrain final model on all data
    pred = XGBoostPredictor()
    pred._model = model
    pred._build_index(card_ids)
    pred._n_cards = n_cards
    pred._trained = True
    pred.save()

    if verbose:
        print(f"Training accuracy (full data): {train_acc:.3f}")
        print(f"Saved XGBoost predictor.")

    return pred


def load_xgboost_predictor() -> Optional[XGBoostPredictor]:
    return XGBoostPredictor.from_cache()


def train_predictor(
    db: BattleDB,
    k: int = 32,
    epochs: int = 100,
    lr: float = 0.01,
    l2: float = 0.001,
    verbose: bool = True,
    battle_types: list[str] | None = None,
    season: Optional[str] = None,
) -> FactorizationMachine:
    """Train a Factorization Machine on 1v1 ladder battle data.

    Args:
        battle_types: Filter battles by type. Default: ["PvP", "pathOfLegend", "trail"].
                      Pass empty list for all battles.
        season: Filter battles by season (YYYY-MM). Default: no filter.
    """
    if battle_types is None:
        battle_types = ["PvP", "pathOfLegend", "trail"]
    battles = db.get_all_battles(
        battle_types=battle_types if battle_types else None,
        season=season,
    )
    if not battles:
        mode_desc = f"{battle_type} " if battle_type else ""
        raise ValueError(
            f"No {mode_desc}battles in database. Run 'cr-deck fetch' first."
        )

    X_decks = []
    X_opps = []
    y = []

    for b in battles:
        deck = json.loads(b["deck"]) if isinstance(b["deck"], str) else b["deck"]
        opp_deck = (
            json.loads(b["opponent_deck"])
            if isinstance(b["opponent_deck"], str)
            else b["opponent_deck"]
        )
        # Only 1v1 battles: exactly 8 cards on each side
        if deck and opp_deck and len(deck) == 8 and len(opp_deck) == 8:
            X_decks.append(deck)
            X_opps.append(opp_deck)
            y.append(1 if b["won"] else 0)

    if verbose:
        print(
            f"Training FM on {len(y)} battles, {len(set(sum(X_decks + X_opps, [])))} unique cards"
        )

    fm = FactorizationMachine(n_cards=0, k=k)
    history = fm.train(
        X_decks, X_opps, y, epochs=epochs, lr=lr, l2_reg=l2, verbose=verbose
    )
    fm.save()

    if verbose:
        final_acc = history["accuracy"][-1] if history["accuracy"] else 0
        print(f"Final accuracy: {final_acc:.3f}")

    return fm


def load_predictor() -> Optional[FactorizationMachine]:
    """Load trained predictor from cache."""
    return FactorizationMachine.from_cache()
