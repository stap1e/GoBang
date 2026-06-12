from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from aigobang.env import Board, encode_board


@dataclass(slots=True)
class MCTSConfig:
    num_simulations: int = 96
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25
    temperature_moves: int = 12


@dataclass
class SearchNode:
    prior: float
    visit_count: int = 0
    value_sum: float = 0.0
    children: dict[int, "SearchNode"] = field(default_factory=dict)

    @property
    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


class MCTSRunner:
    def __init__(self, network: torch.nn.Module, config: MCTSConfig, device: str = "cpu") -> None:
        self.network = network
        self.config = config
        self.device = device

    def search(self, board: Board, add_noise: bool = False) -> np.ndarray:
        return self.analyze(board, add_noise=add_noise)["visit_probs"]

    def analyze(self, board: Board, add_noise: bool = False) -> dict[str, np.ndarray | float]:
        root = SearchNode(prior=1.0)
        policy, value = self._evaluate(board)
        self._expand(root, board, policy)
        root.value_sum += value
        root.visit_count += 1

        if add_noise and root.children:
            self._add_dirichlet_noise(root)

        for _ in range(self.config.num_simulations):
            search_board = board.clone()
            path = [root]
            action, node = self._select_child(root)

            while action is not None and node.children:
                search_board.apply_action(action)
                path.append(node)
                action, node = self._select_child(node)

            if action is not None:
                result = search_board.apply_action(action)
                path.append(node)
            else:
                result = search_board.result()

            if result.terminated:
                value = self._terminal_value(result.winner, search_board.current_player)
            else:
                policy_leaf, value = self._evaluate(search_board)
                self._expand(node, search_board, policy_leaf)

            self._backpropagate(path, value)

        visit_counts = np.zeros(board.size * board.size, dtype=np.float32)
        for action, child in root.children.items():
            visit_counts[action] = child.visit_count
        total = float(visit_counts.sum())
        if total <= 0:
            legal = board.legal_actions()
            visit_counts[legal] = 1.0 / len(legal)
        else:
            visit_counts /= total
        return {
            "visit_probs": visit_counts,
            "policy_probs": policy,
            "root_value": float(root.q_value),
            "policy_value": float(value),
        }

    def select_action(self, visit_probs: np.ndarray, move_count: int) -> int:
        if move_count < self.config.temperature_moves:
            return int(np.random.choice(len(visit_probs), p=visit_probs))
        return int(np.argmax(visit_probs))

    def _evaluate(self, board: Board) -> tuple[np.ndarray, float]:
        encoded = torch.from_numpy(encode_board(board)).unsqueeze(0).to(self.device)
        self.network.eval()
        with torch.no_grad():
            logits, value = self.network(encoded)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        mask = np.zeros_like(probs)
        legal = board.legal_actions()
        mask[legal] = 1.0
        probs = probs * mask
        total = float(probs.sum())
        if total <= 0:
            probs[legal] = 1.0 / len(legal)
        else:
            probs /= total
        return probs, float(value.item())

    def _expand(self, node: SearchNode, board: Board, policy: np.ndarray) -> None:
        for action in board.legal_actions():
            if action not in node.children:
                node.children[action] = SearchNode(prior=float(policy[action]))

    def _select_child(self, node: SearchNode) -> tuple[int | None, SearchNode]:
        if not node.children:
            return None, node

        total_visits = sum(child.visit_count for child in node.children.values())
        best_action = None
        best_child = None
        best_score = -float("inf")
        sqrt_total = np.sqrt(total_visits + 1.0)

        for action, child in node.children.items():
            exploration = self.config.c_puct * child.prior * sqrt_total / (1 + child.visit_count)
            score = -child.q_value + exploration
            if score > best_score:
                best_score = score
                best_action = action
                best_child = child

        assert best_action is not None and best_child is not None
        return best_action, best_child

    def _backpropagate(self, path: list[SearchNode], value: float) -> None:
        current = value
        for node in reversed(path):
            node.visit_count += 1
            node.value_sum += current
            current = -current

    def _terminal_value(self, winner: int, current_player: int) -> float:
        if winner == 0:
            return 0.0
        return 1.0 if winner == current_player else -1.0

    def _add_dirichlet_noise(self, root: SearchNode) -> None:
        actions = list(root.children.keys())
        noise = np.random.dirichlet([self.config.dirichlet_alpha] * len(actions))
        for action, sample in zip(actions, noise):
            child = root.children[action]
            child.prior = (1 - self.config.dirichlet_epsilon) * child.prior + self.config.dirichlet_epsilon * float(sample)
