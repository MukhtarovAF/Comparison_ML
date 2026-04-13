from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from plots import plot_mae_comparison


diabetes = load_diabetes()
X = diabetes.data
y = diabetes.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model_names = []
mae_values = []


baseline_model = LinearRegression()
baseline_model.fit(X_train, y_train)
baseline_pred = baseline_model.predict(X_test)
baseline_mae = mean_absolute_error(y_test, baseline_pred)

print("Базовая модель: LinearRegression")
print("MAE:", round(baseline_mae, 3))

model_names.append("LinearRegression")
mae_values.append(baseline_mae)


sgd_squared = make_pipeline(
    StandardScaler(),
    SGDRegressor(
        loss="squared_error",
        max_iter=10000,
        tol=1e-4,
        random_state=42
    )
)

sgd_squared.fit(X_train, y_train)
pred_squared = sgd_squared.predict(X_test)
mae_squared = mean_absolute_error(y_test, pred_squared)

print("\nSGDRegressor")
print("loss = squared_error")
print("MAE:", round(mae_squared, 3))

model_names.append("SGD squared_error")
mae_values.append(mae_squared)


sgd_huber = make_pipeline(
    StandardScaler(),
    SGDRegressor(
        loss="huber",
        epsilon=10.0,
        max_iter=10000,
        tol=1e-4,
        random_state=42
    )
)

sgd_huber.fit(X_train, y_train)
pred_huber = sgd_huber.predict(X_test)
mae_huber = mean_absolute_error(y_test, pred_huber)

print("\nSGDRegressor")
print("loss = huber")
print("epsilon = 10.0")
print("MAE:", round(mae_huber, 3))

model_names.append("SGD huber")
mae_values.append(mae_huber)


gbr_losses = ["squared_error", "absolute_error", "huber"]

for loss_name in gbr_losses:
    if loss_name == "huber":
        gbr_model = GradientBoostingRegressor(
            loss=loss_name,
            learning_rate=0.1,
            n_estimators=100,
            max_depth=3,
            alpha=0.9,
            random_state=42
        )
    else:
        gbr_model = GradientBoostingRegressor(
            loss=loss_name,
            learning_rate=0.1,
            n_estimators=100,
            max_depth=3,
            random_state=42
        )

    gbr_model.fit(X_train, y_train)
    gbr_pred = gbr_model.predict(X_test)
    gbr_mae = mean_absolute_error(y_test, gbr_pred)

    print("\nGradientBoostingRegressor")
    print("loss =", loss_name)
    if loss_name == "huber":
        print("alpha = 0.9")
    print("MAE:", round(gbr_mae, 3))

    model_names.append(f"GBR {loss_name}")
    mae_values.append(gbr_mae)


rf_model = RandomForestRegressor(random_state=42)

rf_param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [None, 3, 5, 10]
}

rf_grid = GridSearchCV(
    estimator=rf_model,
    param_grid=rf_param_grid,
    scoring="neg_mean_squared_error",
    cv=5,
    n_jobs=-1
)

rf_grid.fit(X_train, y_train)

rf_best_model = rf_grid.best_estimator_
rf_pred = rf_best_model.predict(X_test)
rf_mae = mean_absolute_error(y_test, rf_pred)

print("\nRandomForestRegressor")
print("Лучшие параметры:", rf_grid.best_params_)
print("Лучший score (neg_mean_squared_error):", round(rf_grid.best_score_, 3))
print("MAE на тесте:", round(rf_mae, 3))

model_names.append("RandomForest")
mae_values.append(rf_mae)


knn_pipeline = make_pipeline(
    StandardScaler(),
    KNeighborsRegressor()
)

knn_param_grid = {
    "kneighborsregressor__n_neighbors": [3, 5, 7, 9, 11],
    "kneighborsregressor__weights": ["uniform", "distance"]
}

knn_grid = GridSearchCV(
    estimator=knn_pipeline,
    param_grid=knn_param_grid,
    scoring="neg_mean_squared_error",
    cv=5,
    n_jobs=-1
)

knn_grid.fit(X_train, y_train)

knn_best_model = knn_grid.best_estimator_
knn_pred = knn_best_model.predict(X_test)
knn_mae = mean_absolute_error(y_test, knn_pred)

print("\nKNeighborsRegressor")
print("Лучшие параметры:", knn_grid.best_params_)
print("Лучший score (neg_mean_squared_error):", round(knn_grid.best_score_, 3))
print("MAE на тесте:", round(knn_mae, 3))

model_names.append("KNN")
mae_values.append(knn_mae)


plot_mae_comparison(
    model_names=model_names,
    mae_values=mae_values,
    output_path="results/figures/model_mae_comparison.png"
)

print("\nГрафик сохранён: results/figures/model_mae_comparison.png")