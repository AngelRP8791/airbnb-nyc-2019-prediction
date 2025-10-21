## Proyecto: PREDICCIÓN DE PRECIOS AIRBNB NYC 2019

# 1- Importar librerías
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer

# 2.- Cargar datos
df = pd.read_csv("data/AB_NYC_2019.csv")
print(f"Filas y columnas: {df.shape}\n")
print(df.head())

# Exploración inicial
df.info()
df.describe()

# 4.- Limpieza y recorte
df = df[df["price"] > 1000]
df = df[df["minimum_nights"] < 365]

# EDA Visual
plt.figure(figsize = (8, 5))
sns.boxplot(x = "neighbourhood_group", y = "price", data = df)
plt.title("Precios por grupo de vecindario")
plt.show()

# 6.- Preparación para ML
df_ml = df[["neighbourhood_group", "room_type", "minimum_nights", "number_of_reviews", "reviews_per_month", "availability_365", "price"]]
df_ml = pd.get_dummies(df_ml, drop_first = True)
df_ml.head()

X = df_ml.drop("price", axis = 1)
y = df_ml["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

X_train.isnull().sum()
y_train.isnull().sum()

# 7.- Modelos
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators = 100, random_state = 42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators = 100, random_state = 42)
}

imputer = SimpleImputer(strategy = "mean")
X_train = pd.DataFrame(imputer.fit_transform(X_train), columns = X_train.columns)
X_test = pd.DataFrame(imputer.transform(X_test), columns = X_test.columns)

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results[name] = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "R2": r2_score(y_test, y_pred)
    }

results_df = pd.DataFrame(results).T
print("\nRESULTADOS COMPARATIVOS:\n")
print(results_df)

# 8.- Gráfico de importancia de variables (Random Forest)
rf = models["Random Forest"]
feat_imp = pd.Series(rf.feature_importances_, index = X.columns)
feat_imp.nlargest(10).plot(kind = "barh", figsize = (8, 6))
plt.title("Importancia de las características (Random Forest)")
plt.show()