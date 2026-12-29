"""Задание 3. LUP-разложение и статистика. Вариант 3."""
import numpy as np
from scipy import linalg, stats


class StatLab:
    SEED = 42
    LOW, HIGH = 0, 20  # общий интервал [0, 20]

    def __init__(self):
        rng = np.random.default_rng(self.SEED)
        # матрица системы из пункта 1.10, вариант 3
        self.M = np.array([[3, -1.2, -8, 8],
                           [21, -19, 0.5, 0],
                           [7, 0, -4.9, -2],
                           [1, -2, 13, 9]], dtype=float)
        self.uniform = rng.integers(self.LOW, self.HIGH + 1, 100)
        normal = np.rint(rng.normal(10, 3, 100)).astype(int)
        self.normal = np.clip(normal, self.LOW, self.HIGH)

    def show_matrix(self):
        print("1. Матрица:\n", self.M)

    def lup(self):
        self.P, self.L, self.U = linalg.lu(self.M)  # M = P L U
        print("2. P:\n", self.P, "\nL:\n", self.L, "\nU:\n", self.U)
        print("Проверка M = P·L·U:", np.allclose(self.M, self.P @ self.L @ self.U))

    def determinant(self):
        det = (np.prod(np.diag(self.L)) * np.prod(np.diag(self.U))
               * np.linalg.det(np.linalg.inv(self.P)))
        print(f"3. det = {det:.4f}; проверка np.linalg.det: {np.linalg.det(self.M):.4f}")

    def samples(self):
        print("4. Равномерная выборка:\n", self.uniform)
        print("Нормальная выборка:\n", self.normal)

    def describe(self):
        for name, s in (("равномерная", self.uniform), ("нормальная", self.normal)):
            print(f"5. Выборка {name}:")
            print("  среднее:", s.mean())
            print("  мода:", stats.mode(s).mode)
            print("  медиана:", np.median(s))
            print("  минимум:", s.min(), " максимум:", s.max())
            print(f"  стандартное отклонение: {s.std():.4f}")

    def chi_square(self):
        print("6. Критерий хи-квадрат (H0 критерия: распределение равномерное)")
        for name, s in (("равномерная", self.uniform), ("нормальная", self.normal)):
            observed = np.bincount(s - self.LOW, minlength=self.HIGH - self.LOW + 1)
            p = stats.chisquare(observed).pvalue
            verdict = ("отвергаем равномерность" if p < 0.05
                       else "нет оснований отвергать равномерность")
            print(f"  {name}: p-value = {p:.6g} -> {verdict}")

    def run(self):
        self.show_matrix()
        self.lup()
        self.determinant()
        self.samples()
        self.describe()
        self.chi_square()


if __name__ == "__main__":
    StatLab().run()