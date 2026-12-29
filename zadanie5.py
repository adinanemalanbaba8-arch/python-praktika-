"""Задание 5. Анализ данных средствами pandas (часть 1)."""
import pandas as pd

URL_DRIVE = ("https://drive.google.com/uc?export=download"
             "&id=16gikf9vvMLyldkdHtoDYrPDbqTHP1BxG")
URL_GIST = ("https://gist.githubusercontent.com/zaryanezrya/"
            "8b4ef51c707cb16d5e88a44dc00a1bb2/raw/"
            "41230f49c6268e072dbf102672f670be256922ab/gistfile1.txt")
DISASTER_YEAR = 1912  # год крушения «Титаника»


def show(title, data):
    print(f"\n{title}")
    print(data.to_string() if hasattr(data, "to_string") else data)


class PandasLab:
    def step1(self):
        self.people = pd.DataFrame({
            "Name": ["Strom, Mrs. Wilhelm (Elna Matilda Persson)",
                     'Navratil, Mr. Michel ("Louis M Hoffman")',
                     "Minahan, Miss. Daisy E"],
            "Age": [29, 36.5, 33],
            "Sex": ["female", "male", "female"]})
        show("1. Созданный датафрейм:", self.people)

    def step2(self):
        self.df_drive = pd.read_csv(URL_DRIVE, sep=None, engine="python")
        show("2. Данные из Google Drive (первые строки):", self.df_drive.head())
        print("Размер:", self.df_drive.shape)

    def step3(self):
        self.df_gist = pd.read_csv(URL_GIST, sep=None, engine="python")
        # во втором файле имена столбцов в нижнем регистре - приводим к одному виду
        self.df_gist = self.df_gist.rename(
            columns={c.lower(): c for c in self.df_drive.columns})
        show("3. Данные по прямой ссылке (первые строки):", self.df_gist.head())
        print("Размер:", self.df_gist.shape)

    def step4(self):
        both = pd.concat([self.df_drive, self.df_gist], ignore_index=True)
        self.df = both.drop_duplicates()
        print(f"\n4. Строк до удаления дубликатов: {len(both)}, после: {len(self.df)}")

    def step5(self):
        self.df = self.df.set_index("PassengerId").sort_values(by="PassengerId")
        show("5. Индекс PassengerId, сортировка:", self.df.head(10))

    def step6(self):
        print("\n6. Информация о датафрейме:")
        self.df.info()
        show("Базовая статистика:", self.df.describe())

    def swap_with_first(self, label):
        order = list(range(len(self.df)))
        pos = self.df.index.get_loc(label)
        order[0], order[pos] = order[pos], order[0]
        self.df = self.df.iloc[order]

    def step7(self):
        self.swap_with_first(2)
        show("7. Нулевая строка заменена местами со строкой с индексом 2:",
             self.df.head())

    def step8(self):
        self.df = self.df.assign(Sex=self.df["Sex"].map({"female": "f", "male": "m"}))
        show("8. Столбец Sex:", self.df[["Name", "Sex"]].head())

    def step9(self):
        counts = self.df.groupby("Ticket")["Name"].count()
        big = counts[counts >= 6]
        show("9. Билеты, по которым плыли 6 и более человек:", big)
        people = self.df[self.df["Ticket"].isin(big.index)]
        show("Список людей:", people[["Name", "Ticket"]].sort_values("Ticket"))

    def step10(self):
        known = self.df["Name"].isin(self.people["Name"])
        show("10. Люди из п. 1 и их каюты:", self.df.loc[known, ["Name", "Cabin"]])
        cabins = self.df.loc[known, "Cabin"].dropna()
        neighbours = self.df[self.df["Cabin"].isin(cabins) & ~known]
        if neighbours.empty:
            print("Соседей по каютам не найдено.")
        else:
            show("Соседи по каютам:", neighbours[["Name", "Cabin"]])

    def step11(self):
        year = (DISASTER_YEAR - self.df["Age"]).round()
        self.df = self.df.assign(BirthYear=year.astype("Int64"))
        show("11. Год рождения:", self.df[["Name", "Age", "BirthYear"]].head(10))

    def step12(self):
        size = self.df.groupby("Cabin")["Name"].transform("count")
        self.df = self.df.assign(Companion=(size - 1).astype("Int64"))
        show("12. Количество попутчиков в каюте (<NA> - каюта неизвестна):",
             self.df.loc[self.df["Cabin"].notna(), ["Name", "Cabin", "Companion"]].head(15))

    def step13(self):
        self.swap_with_first(1)
        show("13. Нулевая строка заменена местами со строкой с индексом 1:",
             self.df.head())

    def step14(self):
        self.df.to_csv("result.csv", encoding="utf-8")
        print("\n14. Датафрейм записан в файл result.csv")

    def step15(self):
        top = self.df.nlargest(10, "Fare")
        show("15. Топ-10 по стоимости билета:", top[["Name", "Fare"]])

    def step16(self):
        table = self.df.groupby(["Sex", "Survived"]).size().unstack(fill_value=0)
        show("16. Выживаемость по полу (0 - не выжил, 1 - выжил):", table)

    def step17(self):
        table = self.df.groupby(["Pclass", "Survived"]).size().unstack(fill_value=0)
        show("17. Выживаемость по классам (0 - не выжил, 1 - выжил):", table)

    def run(self):
        for i in range(1, 18):
            getattr(self, f"step{i}")()


if __name__ == "__main__":
    PandasLab().run()