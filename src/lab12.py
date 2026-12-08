import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from ucimlrepo import fetch_ucirepo

# Графіки зберігаємо в кореневу папку
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT, name))
    plt.close()


# --- Завантаження даних (Breast Cancer Wisconsin Diagnostic, ID 17) ---
dataset = fetch_ucirepo(id=17)
X = dataset.data.features
y = dataset.data.targets

df = X.copy()
df["diagnosis"] = y.iloc[:, 0]  # M - злоякісна, B - доброякісна

# --- Ознайомлення з даними ---
print("Метадані:")
print(dataset.metadata)
print("\nІнформація про змінні:")
print(dataset.variables)
print("\nПерші 5 рядків датасету:")
print(df.head())
print("\nОписова статистика:")
print(df.describe())

sns.set_theme(style="whitegrid")

# 1. Гістограма
plt.figure(figsize=(8, 6))
sns.histplot(df["radius1"], bins=25, kde=True, color="steelblue")
plt.title("Розподіл середнього радіусу пухлини")
plt.xlabel("Середній радіус")
plt.ylabel("Частота")
save("histogram.png")

# 2. Діаграма розсіювання
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x="radius1", y="area1", hue="diagnosis",
                palette={"B": "green", "M": "red"})
plt.title("Залежність площі пухлини від радіусу")
plt.xlabel("Середній радіус")
plt.ylabel("Середня площа")
plt.legend(title="Діагноз")
save("scatterplot.png")

# 3. Ящик з вусами
plt.figure(figsize=(8, 6))
sns.boxplot(data=df, x="diagnosis", y="radius1", hue="diagnosis",
            palette={"B": "green", "M": "red"}, legend=False)
plt.title("Радіус пухлини для різних діагнозів")
plt.xlabel("Діагноз (B - доброякісна, M - злоякісна)")
plt.ylabel("Середній радіус")
save("boxplot.png")

# 4. Кругова діаграма
plt.figure(figsize=(7, 7))
counts = df["diagnosis"].value_counts()
labels = ["Доброякісна (B)" if i == "B" else "Злоякісна (M)" for i in counts.index]
colors = ["green" if i == "B" else "red" for i in counts.index]
plt.pie(counts, labels=labels, autopct="%1.1f%%", colors=colors, startangle=90)
plt.title("Співвідношення діагнозів")
save("piechart.png")

# 5. Теплова карта кореляцій (перші 10 ознак)
plt.figure(figsize=(12, 9))
corr = df[X.columns[:10]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Теплова карта кореляцій")
save("heatmap.png")

print("\nГрафіки збережено у файли .png")