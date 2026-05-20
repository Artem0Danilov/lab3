import numpy as np


class LinearSVM:
    """
    Линейный метод опорных векторов (SVM).

    Обучается методом стохастического градиентного спуска (SGD),
    минимизируя hinge loss с L2-регуляризацией

    Параметры:
        learning_rate: скорость обучения
        lambda_param: коэффициент L2-регуляризации
        n_iters: количество итераций обучения
    """

    def __init__(
        self,
        learning_rate: float = 0.001,
        lambda_param: float = 0.01,
        n_iters: int = 1000
    ):
        self.learning_rate = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Обучает модель на данных X с метками y.

        Метки y должны быть в формате {-1, +1}.
        """
        pass

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Вычисляет значение решающей функции f(x) = w · x + b."""
        return np.zeros(X.shape[0])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Предсказывает метки классов {-1, +1} на основе знака решающей функции."""
        return np.zeros(X.shape[0], dtype=int)
