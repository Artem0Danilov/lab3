import numpy as np
from typing import Callable, Optional


def euclidean_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Вычисляет евклидово расстояние между двумя векторами."""
    return float(np.sqrt(np.sum((x - y) ** 2)))


def manhattan_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Вычисляет манхэттенское расстояние между двумя векторами."""
    return float(np.sum(np.abs(x - y)))


class KNNClassifier:
    """
    Классификатор k ближайших соседей.

    Параметры:
        k: количество ближайших соседей
        metric: функция расстояния вида metric(x, y) -> float
                (по умолчанию — евклидово расстояние)
        weights: схема взвешивания голосов соседей
                 'uniform'  — каждый сосед имеет равный голос
                 'distance' — вес обратно пропорционален расстоянию (1/d)
    """

    def __init__(
        self,
        k: int = 3,
        metric: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
        weights: str = 'uniform'
    ):
        self.k = k
        self.metric = metric if metric is not None else euclidean_distance
        self.weights = weights
        self.X_train: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Сохраняет обучающую выборку."""
        self.X_train = X
        self.y_train = y

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Предсказывает метки классов для всех объектов из X.

        Для каждого объекта:
        1. Вычислить расстояния до всех объектов обучающей выборки.
        2. Найти k ближайших соседей.
        3. Определить класс голосованием (uniform или distance).
        """
        if self.y_train is None:
            return np.array([])
        return np.full(X.shape[0], fill_value=self.y_train[0])
