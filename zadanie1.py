"""Задание 1. Матрицы NumPy. Вариант 3."""
import numpy as np


class MatrixLab:
    SEED = 42

    def __init__(self):
        self.rng = np.random.default_rng(self.SEED)

    def step1(self):
        self.my_array = np.arange(10, 70, 2)
        print("\n1. Массив my_array:\n", self.my_array)

    def step2(self):
        self.A = self.my_array.reshape(6, 5).T
        print("\n2. Размер матрицы A (после транспонирования):", self.A.shape)

    def step3(self):
        self.A = self.A * 2.5 - 5
        print("\n3. A * 2.5 - 5:\n", self.A, "\nМинимальный элемент:", self.A.min())

    def step4(self):
        self.B = self.rng.integers(0, 11, size=(6, 3)).astype(float)
        print("\n4. Матрица B:\n", self.B, "\nРазмерность:", self.B.shape)

    def step5(self):
        a, b = self.A.sum(axis=1), self.B.sum(axis=0)
        print("\n5. Суммы по строкам A:", a, "размер:", a.shape)
        print("Суммы по столбцам B:", b, "размер:", b.shape)

    def step6(self):
        C = self.A @ self.B
        print("\n6. A · B:\n", C, "\nРазмерность:", C.shape)

    def step7(self):
        self.A = np.delete(self.A, 2, axis=1)
        new = self.rng.integers(10, 21, size=(6, 3))
        self.B = np.hstack((self.B, new))
        print("\n7. Размеры: A", self.A.shape, ", B", self.B.shape)

    def step8(self):
        print("\n8. Определители и обратные матрицы")
        for name, M in (("A", self.A), ("B", self.B)):
            # ранг надёжнее сравнения определителя с нулём
            if np.linalg.matrix_rank(M) < M.shape[0]:
                print(f"det({name}) = 0: матрица вырождена, обратной не существует")
                continue
            try:
                print(f"det({name}) = {np.linalg.det(M):.4f}")
                print(f"Обратная к {name}:\n", np.linalg.inv(M))
            except np.linalg.LinAlgError as error:
                print(f"Ошибка для {name}: {error}")

    def step9(self):
        self.A6 = np.linalg.matrix_power(self.A, 6)
        self.B14 = np.linalg.matrix_power(self.B, 14)
        print("\n9. A^6:\n", self.A6, "\nB^14:\n", self.B14)

    def step10(self):
        M = np.array([[3, -1.2, -8, 8],
                      [21, -19, 0.5, 0],
                      [7, 0, -4.9, -2],
                      [1, -2, 13, 9]], dtype=float)
        v = np.array([20, -8, 11, 3], dtype=float)
        x = np.linalg.solve(M, v)
        r = M @ x - v
        print("\n10. Решение (вариант 3):", x)
        print("Невязка:", r, "\nБлизка к нулю:", np.allclose(r, 0))

    def step11(self):
        print("\n11. Дополнительный анализ")
        for name, M in (("A^6", self.A6), ("B^14", self.B14)):
            print(f"\nРанг {name}:", np.linalg.matrix_rank(M))
            print(f"Среднее {name}:", M.mean())
            print(f"Ковариационная матрица {name}:\n", np.cov(M))
        row, col = np.unravel_index(np.argmax(self.A6), self.A6.shape)
        print(f"Максимум A^6: строка {row}, столбец {col} (нумерация с 0)")
        print("Размер вектора из B^14:", self.B14.flatten().shape)

    def step12(self):
        print("\n12. Сохранение и загрузка")
        for name, M in (("A", self.A6), ("B", self.B14)):
            np.savetxt(f"{name}.csv", M, delimiter=",", fmt="%.18e")
            loaded = np.loadtxt(f"{name}.csv", delimiter=",")
            print(f"Максимальная разница для {name}:", np.abs(M - loaded).max())

    def run(self):
        for i in range(1, 13):
            getattr(self, f"step{i}")()


if __name__ == "__main__":
    MatrixLab().run()