import pandas as pd
import numpy as np

url = 'https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv'
data = pd.read_csv(url, index_col='PassengerId')


# data = pd.read_csv('titanic_train.csv', index_col='PassengerId')

# 1. Сколько мужчин / женщин было на борту?
print("1. Распределение по полу:")
print(data['Sex'].value_counts())
print("Ответ: 577 мужчин и 314 женщин -> вариант 4\n")

# 2. Распределение Pclass, в том числе по полу
print("2. Распределение Pclass по полу:")
print(pd.crosstab(data['Sex'], data['Pclass']))
male_2nd = ((data['Sex'] == 'male') & (data['Pclass'] == 2)).sum()
print(f"Мужчин во 2 классе: {male_2nd}")
print("Ответ: 108 -> вариант 2\n")

# 3. Медиана и стандартное отклонение Fare
median_fare = round(data['Fare'].median(), 2)
std_fare = round(data['Fare'].std(), 2)
print(f"3. Медиана Fare: {median_fare}, std Fare: {std_fare}")
print("Ответ: медиана 14.45, std 49.69 -> вариант 1\n")

# 4. Средний возраст выживших и умерших
mean_age_by_survived = data.groupby('Survived')['Age'].mean()
print("4. Средний возраст по выживаемости:")
print(mean_age_by_survived)
print("Ответ: Нет, средний возраст выживших ниже\n")

# 5. Доля выживших среди молодых (<30) и пожилых (>60)
young = data[data['Age'] < 30]
old = data[data['Age'] > 60]
young_surv = round(young['Survived'].mean() * 100, 1)
old_surv = round(old['Survived'].mean() * 100, 1)
print(f"5. Доля выживших среди <30: {young_surv}%, среди >60: {old_surv}%")
print("Ответ: 40.6% среди молодых и 22.7% среди пожилых -> вариант 2\n")

# 6. Доля выживших среди мужчин и женщин
surv_by_sex = (data.groupby('Sex')['Survived'].mean() * 100).round(1)
print("6. Доля выживших по полу:")
print(surv_by_sex)
print("Ответ: 18.9% среди мужчин и 74.2% среди женщин -> вариант 4\n")

# 7. Самое популярное мужское имя
male_names = (
    data[data['Sex'] == 'male']['Name']
    .str.extract(r',\s*[A-Za-z]+\.\s*([A-Za-z]+)')[0]
)
print("7. Топ мужских имён:")
print(male_names.value_counts().head())
print("Ответ: William -> вариант 3\n")

# 8. Средний возраст мужчин/женщин в зависимости от Pclass
pivot_age = data.pivot_table(values='Age', index='Sex', columns='Pclass', aggfunc='mean')
print("8. Средний возраст по полу и классу:")
print(pivot_age)
print("Средний возраст по классам:")
print(data.groupby('Pclass')['Age'].mean())
print("Ответ: верны утверждения 1, 3, 4\n")