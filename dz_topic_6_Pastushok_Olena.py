import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv('/Users/Olena/Downloads/weatherAUS.csv')

print ("Розмір початкових даних", df.shape)


print("=====Data info=====")
df.info()

#Проаналізувавши інформацію через data.info(), я побачила, що найбільше пропусків в колонках 
#Evaporation, Sunshine, Cloud9am, Cloud3pm

cols_to_drop = ["Evaporation", "Sunshine", "Cloud9am", "Cloud3pm"]
df = df.drop(columns=cols_to_drop, errors='ignore')

#Видаляємо рядки, де цільова змінна (RainTomorrow) є пропущеною
df = df.dropna(subset=["RainTomorrow"])

df["Date"] = pd.to_datetime(df["Date"])
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month.astype(str)

df = df.drop(columns=['Date'])

X = df.drop(columns=["RainTomorrow"])
y = df["RainTomorrow"].map({"No": 0, "Yes": 1})


num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(include=[object, "category"]).columns.tolist()

print(f"Числові ознаки (разом з Year): {num_cols}")
print(f"Категоріальні ознаки (разом з Month): {cat_cols}")

max_year = X["Year"].max()
print(f"Максимальний рік (тестова вибірка): {max_year}")

train_mask = X["Year"] < max_year
test_mask = X["Year"] == max_year

X_train_num = X.loc[train_mask, num_cols]
X_train_cat = X.loc[train_mask, cat_cols]

X_test_num = X.loc[test_mask, num_cols]
X_test_cat = X.loc[test_mask, cat_cols]

y_train = y[train_mask]
y_test = y[test_mask]

print(f"Розмірність тренувальної вибірки: {X_train_num.shape[0]} об'єктів")
print(f"Розмірність тестової вибірки: {X_test_num.shape[0]} об'єктів")

# Для числових (медіана)
num_imputer = SimpleImputer(strategy="median")
X_train_num_imp = num_imputer.fit_transform(X_train_num)
X_test_num_imp = num_imputer.transform(X_test_num)

# Для категоріальних (most_frequent)
cat_imputer = SimpleImputer(strategy="most_frequent")
X_train_cat_imp = cat_imputer.fit_transform(X_train_cat)  
X_test_cat_imp = cat_imputer.transform(X_test_cat) 

#Нормалізація числових ознак
scaler = StandardScaler()
X_train_num_scaled = scaler.fit_transform(X_train_num_imp)
X_test_num_scaled = scaler.transform(X_test_num_imp)

#Кодування категоріальних ознак
encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
X_train_cat_encoded = encoder.fit_transform(X_train_cat_imp)
X_test_cat_encoded = encoder.transform(X_test_cat_imp)

#Обʼєднання множин та побудова моделі
X_train_final = np.hstack((X_train_num_scaled, X_train_cat_encoded))
X_test_final = np.hstack((X_test_num_scaled, X_test_cat_encoded))

model = LogisticRegression(solver="liblinear", max_iter=1000, random_state=42)
model.fit(X_train_final, y_train)

y_pred = model.predict(X_test_final)


report = classification_report(
    y_test, y_pred, target_names=["No Rain", "Rain"]
    )

print(report)