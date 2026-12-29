"""Задание 2. Производные, интегралы, оптимизация. Вариант 3."""
import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import minimize

try:
    from scipy.differentiate import derivative  # SciPy >= 1.14
except ImportError:
    derivative = None


class CalculusLab:
    x0, a, b = 3.5, 0.0, 1.0

    def f(self, x):
        return np.sin(np.sqrt(2 * x))

    def derivatives(self):
        if derivative is not None:
            d1 = float(derivative(self.f, self.x0).df)
            d2 = float(derivative(
                lambda x: derivative(self.f, x).df, self.x0).df)
        else:
            from scipy.misc import derivative as old
            d1 = old(self.f, self.x0, dx=1e-5, n=1)
            d2 = old(self.f, self.x0, dx=1e-4, n=2)
        print(f"1. y'({self.x0}) = {d1:.6f}, y''({self.x0}) = {d2:.6f}")

    def symbolic_derivative(self):
        x = sp.symbols("x")
        print("2. y' =", sp.diff(sp.sin(sp.sqrt(2 * x)), x))

    def integral(self, n=1000):
        # метод средних прямоугольников; quad из SciPy - для проверки
        h = (self.b - self.a) / n
        mid = self.a + h * (np.arange(n) + 0.5)
        value = h * np.sum(self.f(mid))
        check, _ = quad(self.f, self.a, self.b)
        print(f"3. Метод прямоугольников: {value:.8f}; проверка quad: {check:.8f}")

    def symbolic_integral(self):
        x = sp.symbols("x")
        print("4. Неопределённый интеграл:", sp.integrate(sp.sin(sp.sqrt(2 * x)), x), "+ C")

    def optimization(self):
        objective = lambda v: (v[0] + 3) ** 3 + (v[1] - 3) ** 2
        constraints = [{"type": "ineq", "fun": lambda v: v[0] - 4 * v[1] - 12}]
        result = minimize(objective, [20.0, 1.0], method="SLSQP",
                          bounds=[(0, None), (0, None)], constraints=constraints)
        print("5. Решение: x1 = {:.4f}, x2 = {:.4f}".format(*result.x))
        print(f"Минимальное значение: {result.fun:.4f} (успех: {result.success})")

    def run(self):
        self.derivatives()
        self.symbolic_derivative()
        self.integral()
        self.symbolic_integral()
        self.optimization()


if __name__ == "__main__":
    CalculusLab().run()