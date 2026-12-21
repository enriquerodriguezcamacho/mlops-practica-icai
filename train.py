
import os
import argparse
import json
import pandas as pd
import mlflow
import mlflow.sklearn
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


def train_model(n_estimators):

    # Configurar MLflow
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    mlflow.set_tracking_uri(tracking_uri)

    # Cargar datos
    iris = pd.read_csv("data/iris_dataset.csv")
    X = iris.drop("target", axis=1)
    y = iris["target"]

    with mlflow.start_run():

        # Dividir los datos
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )

        # Entrenar el modelo
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=42
        )

        model.fit(X_train, y_train)

        # Evaluar el modelo
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        # Guardar modelo
        joblib.dump(model, "model.pkl")

        # Registrar modelo en MLflow
        mlflow.sklearn.log_model(
            model,
            name="random-forest-model",
            skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_metric("accuracy", accuracy)

        print(f"Modelo entrenado con {n_estimators} árboles")
        print(f"Accuracy: {accuracy:.4f}")

        # Generar matriz de confusión
        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title("Matriz de Confusión")
        plt.xlabel("Predicciones")
        plt.ylabel("Valores Reales")
        plt.savefig("confusion_matrix.png")
        plt.close()

        mlflow.log_artifact("confusion_matrix.png")

        # Guardar métricas para DVC
        metrics = {"accuracy": accuracy}

        with open("mlflow_metrics.json", "w") as f:
            json.dump(metrics, f)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--n_estimators",
        type=int,
        default=100
    )

    args = parser.parse_args()

    train_model(args.n_estimators)
