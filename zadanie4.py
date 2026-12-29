"""Задание 4. Графики matplotlib. Вариант 3."""
import matplotlib.pyplot as plt
import numpy as np

from zadanie3 import StatLab


class PlotLab:
    def __init__(self):
        # 1. разбиение отрезка [0, 1] и значения функции
        self.x = np.linspace(0, 1, 100)
        self.y = np.sin(np.sqrt(2 * self.x))
        rng = np.random.default_rng(42)
        self.values, self.counts = np.unique(rng.integers(1, 5, 50), return_counts=True)
        self.names = np.char.add("Число ", self.values.astype(str))
        self.colors = ["tomato", "gold", "seagreen", "royalblue"]

    def line(self, ax):
        ax.plot(self.x, self.y, color="navy", label="y = sin(√(2x))")
        ax.set_title("График функции", fontsize=14)
        ax.set_xlabel("x", fontsize=12)
        ax.set_ylabel("y", fontsize=12)
        ax.legend()

    def scatter(self, ax):
        ax.scatter(self.x, self.y, marker="^", color=(0.8, 0.2, 0.4))
        ax.set_title("Точечный график", fontsize=14)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True, color="gray", alpha=0.4)

    def histograms(self):
        data = StatLab()
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, s, color, bins, title in (
                (axes[0], data.uniform, "steelblue", 10, "Равномерное распределение"),
                (axes[1], data.normal, "orange", 15, "Нормальное распределение")):
            ax.hist(s, bins=bins, color=color, edgecolor="black")
            ax.set_title(title)
            ax.set_xlabel("Значение")
            ax.set_ylabel("Частота")
        fig.tight_layout()

    def pie(self, ax):
        ax.pie(self.counts, labels=self.names,
               colors=self.colors, autopct="%1.0f%%")
        ax.set_title("Круговая диаграмма")

    def bar(self, ax):
        bars = ax.bar(self.names, self.counts, color=self.colors)
        ax.bar_label(bars)
        ax.set_title("Столбчатая диаграмма")
        ax.set_ylabel("Количество")

    def surface(self, ax):
        # функция из задачи оптимизации, вариант 3
        x1, x2 = np.meshgrid(np.linspace(0, 15, 50), np.linspace(0, 6, 50))
        ax.plot_wireframe(x1, x2, (x1 + 3) ** 3 + (x2 - 3) ** 2, color="purple", rcount=15, ccount=15)
        ax.set_title("f(x1, x2) = (x1+3)^3 + (x2-3)^2")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")

    def grid(self, title):
        fig = plt.figure(figsize=(12, 9))
        fig.suptitle(title, fontsize=18)
        first = fig.add_subplot(2, 2, 1)
        first.set_facecolor("lightyellow")
        self.line(first)
        self.scatter(fig.add_subplot(2, 2, 2))
        self.pie(fig.add_subplot(2, 2, 3))
        self.surface(fig.add_subplot(2, 2, 4, projection="3d"))
        fig.tight_layout()

    def run(self):
        print("1. x:", self.x, "\ny:", self.y)
        for draw in (self.line, self.scatter):      # пункты 2 и 3
            draw(plt.subplots()[1])
        self.histograms()                           # пункт 4
        print("5. Числа:", self.values, "количество:", self.counts)
        self.pie(plt.subplots()[1])
        self.bar(plt.subplots()[1])
        self.surface(plt.figure().add_subplot(projection="3d"))  # пункт 6
        self.grid("Сетка графиков")                 # пункт 7
        for style in ("ggplot", "bmh", "dark_background"):       # пункт 8
            with plt.style.context(style):
                self.grid(f"Стиль: {style}")
        plt.show()


if __name__ == "__main__":
    PlotLab().run()