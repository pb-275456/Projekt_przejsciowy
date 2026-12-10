import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from scipy.optimize import minimize
import time

from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit_aer import AerSimulator

import qiskit
print(f"Qiskit version: {qiskit.__version__}")

# topologia gwiazdy
star_backend = GenericBackendV2(
    num_qubits=5,
    coupling_map=[[0, 1], [1, 0], [0, 2], [2, 0], [0, 3], [3, 0], [0, 4], [4, 0]]
)

pm = generate_preset_pass_manager(optimization_level=3, backend=star_backend)

class QNN:
    def __init__(
        self,
        feature_map,
        ansatz,
        backend,
        pass_manager=None,
        optimizer="COBYLA",
        shots=2048,
        maxiter=120,
        lr=0.1,
        seed=42,
    ):
        self.feature_map = feature_map
        self.ansatz = ansatz
        self.backend = backend
        self.pass_manager = pass_manager
        self.optimizer = optimizer
        self.shots = shots
        self.maxiter = maxiter
        self.lr = lr
        self.seed = seed
        self.opt_weights_ = None
        self.loss_history_ = []

        # skladany obwod - feature map i ansatz
        qc = self.feature_map.compose(self.ansatz)
        qc.measure_all()

        # transpilacja
        self.transpiled_qc = self.pass_manager.run(qc) if self.pass_manager else qc.decompose()

        # pobieramy parametry - cechy x, potem wagi
        self.all_params = list(self.feature_map.parameters) + list(self.ansatz.parameters)

    def _predict_proba_class1(self, X, weights):
        weight_dict = dict(zip(self.ansatz.parameters, weights))
        qc_weighted = self.transpiled_qc.assign_parameters(weight_dict)

        # dodajemy parametry do obwodu
        feat_params = list(self.feature_map.parameters)
        bound_circuits = [
            qc_weighted.assign_parameters(dict(zip(feat_params, x)))
            for x in X
        ]

        # wysylanie paczki obwodow na qpu (jak bedzie polaczenie)
        job = self.backend.run(bound_circuits, shots=self.shots)
        counts_list = job.result().get_counts()
        if isinstance(counts_list, dict):
            counts_list = [counts_list]

        # zliczanie wynikow
        probs_1 = []
        for counts in counts_list:
            # nieparzysta liczba 1 -> klasa 1
            odd_counts = sum(
                cnt for bitstr, cnt in counts.items()
                if bitstr.replace(" ", "").count("1") % 2 == 1
            )
            probs_1.append(odd_counts / self.shots)

        return np.array(probs_1)

    def _compute_loss(self, X, y, weights):
        # obliczanie straty dla COBYLA
        p1 = self._predict_proba_class1(X, weights)
        p1 = np.clip(p1, 1e-10, 1.0 - 1e-10)
        return -np.mean(y * np.log(p1) + (1 - y) * np.log(1.0 - p1))

    def _compute_gradients(self, X, y, weights):
        # obliczanie gradientow dla ADAM i BFGS
        grads = np.zeros_like(weights)
        shift = np.pi / 2

        for i in range(len(weights)):
            w_plus = weights.copy()
            w_plus[i] += shift
            loss_plus = self._compute_loss(X, y, w_plus)

            w_minus = weights.copy()
            w_minus[i] -= shift
            loss_minus = self._compute_loss(X, y, w_minus)

            grads[i] = 0.5 * (loss_plus - loss_minus)

        return grads

    def _compute_gradients_bfgs(self, X, y, weights):
        grads = np.zeros_like(weights)
        shift = np.pi / 2

        p1 = np.clip(self._predict_proba_class1(X, weights), 1e-10, 1.0 - 1e-10)
        dL_dp = (p1 - y) / (p1 * (1.0 - p1))

        for i in range(len(weights)):
            w_plus = weights.copy()
            w_plus[i] += shift
            p_plus = self._predict_proba_class1(X, w_plus)

            w_minus = weights.copy()
            w_minus[i] -= shift
            p_minus = self._predict_proba_class1(X, w_minus)

            dp_dtheta = 0.5 * (p_plus - p_minus)
            grads[i] = np.mean(dL_dp * dp_dtheta)

        return grads

    def _line_search(self, X, y, weights, direction, curr_loss, grads, c1=1e-4, rho=0.5, max_iter=10):
        alpha = 1.0
        slope = np.dot(grads, direction)

        for _ in range(max_iter):
            new_weights = weights + alpha * direction
            new_loss = self._compute_loss(X, y, new_weights)

            # Warunek Armijo (wystarczającego spadku) - mniej niż stary loss i warunki dodatkowe
            if new_loss <= curr_loss + c1 * alpha * slope:
                return alpha, new_weights, new_loss

            #skalowanie kroku zgodnie ze współczynnikiem rho
            alpha *= rho

        return alpha, new_weights, new_loss

    def _bfgs_update(self, H, s, y_vec, eps=1e-10):
        sy = np.dot(s, y_vec)

        #Warunek krzywizny: s_k^T * y_k > 0 gwarantuje dodatnią określoność H; broni przed szumem
        if sy <= eps:
            return H

        rho = 1.0 / sy
        I = np.eye(len(s))
        V = I - rho * np.outer(s, y_vec)
        #Właściwa aktualizacja hesjanu za pomocą odpowiednich przybliżeń
        H_new = V @ H @ V.T + rho * np.outer(s, s)
        return H_new

    def _optimize_bfgs(self, X, y, theta_init, gtol=1e-5):
        weights = theta_init.copy()
        n_params = len(weights)
        H = np.eye(n_params)  # start od macierzy jednostkowej

        loss = self._compute_loss(X, y, weights)
        self.loss_history_.append(loss)
        grads = self._compute_gradients_bfgs(X, y, weights)

        for _ in range(self.maxiter):
            # Dodatkowy warunek stopu: gradient wystarczająco bliski zeru, wartość do dopasowania
            if np.linalg.norm(grads) < gtol:
                break

            # Wyznaczenie kierunku poszukiwań na podstawie hesjanu i gradientów
            direction = -H @ grads

            # Jeśli przez szum kierunek nie jest kierunkiem spadku, resetujemy H
            if np.dot(grads, direction) >= 0:
                H = np.eye(n_params)
                direction = -grads

            # Dobór długości kroku
            alpha, new_weights, new_loss = self._line_search(
                X, y, weights, direction, loss, grads
            )

            # Obliczenie nowego gradientu i aktualizacja H
            new_grads = self._compute_gradients_bfgs(X, y, new_weights)
            s = new_weights - weights
            y_vec = new_grads - grads
            H = self._bfgs_update(H, s, y_vec)

            # Przejście do kolejnej iteracji
            weights = new_weights
            loss = new_loss
            grads = new_grads
            self.loss_history_.append(loss)

        return weights

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        theta_init = rng.uniform(0, np.pi, size=self.ansatz.num_parameters)
        self.loss_history_ = []

        
        if self.optimizer == "COBYLA":
            # funkcja straty
            def loss_function(weights):
                loss = self._compute_loss(X, y, weights)
                self.loss_history_.append(loss)
                return loss

            res = minimize(
                loss_function,
                theta_init,
                method="COBYLA",
                options={"maxiter": self.maxiter, "rhobeg": 0.5}
            )
            self.opt_weights_ = res.x

        elif self.optimizer == "ADAM":
            weights = theta_init.copy()
            m = np.zeros_like(weights)
            v = np.zeros_like(weights)
            beta1, beta2, eps = 0.9, 0.999, 1e-8

            for t in range(1, self.maxiter + 1):
                loss = self._compute_loss(X, y, weights)
                self.loss_history_.append(loss)

                grads = self._compute_gradients(X, y, weights)

                m = beta1 * m + (1 - beta1) * grads
                v = beta2 * v + (1 - beta2) * (grads ** 2)
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)

                weights -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

            self.opt_weights_ = weights
        elif self.optimizer == "BFGS_own":
            self.opt_weights_ = self._optimize_bfgs(X, y, theta_init)
        elif self.optimizer == "BFGS_scipy":
            def loss_function(weights):
                loss = self._compute_loss(X, y, weights)
                self.loss_history_.append(loss)
                return loss

            def grad_function(weights):
                return self._compute_gradients_bfgs(X, y, weights)

            res = minimize(
                loss_function,
                theta_init,
                method="BFGS",
                jac=grad_function,
                options={"maxiter": self.maxiter},
            )
            self.opt_weights_ = res.x
            if not self.loss_history_ or self.loss_history_[-1] != res.fun:
                self.loss_history_.append(res.fun)
        else:
            raise ValueError(f"Nieznany optymalizator: {self.optimizer}")

        return self

    def predict(self, X):
        probs_1 = self._predict_proba_class1(X, self.opt_weights_)
        return (probs_1 >= 0.5).astype(int)

decision = "pca" #iris, ae, pca, tsne

def get_database(decision):
    if decision == "iris":
        iris = load_iris()
        X, y = iris.data, iris.target

        # setosa (0) i versicolor (1)
        mask = y < 2
        X_binary, y_binary = X[mask], y[mask]

        scaler = MinMaxScaler(feature_range=(0, 0.5))
        X_scaled = scaler.fit_transform(X_binary)

        print(f"Liczba próbek: {len(X_scaled)}, liczba cech: {X_scaled.shape[1]}")
    elif decision == "ae":
        ae_breast = pd.read_csv("./dim_reduction/breast_cancer_dataset/cancer_autoencoder_3.csv")
        X_binary = ae_breast.drop(columns=["label"]).to_numpy()

        y_binary = ae_breast["label"].map({"B": 0, "M": 1}).to_numpy()

        scaler = MinMaxScaler(feature_range=(0, 0.5))
        X_scaled = scaler.fit_transform(X_binary)

        print(f"Liczba próbek: {len(X_scaled)}, liczba cech: {X_scaled.shape[1]}")
    elif decision == "pca":
        pca_breast = pd.read_csv("./dim_reduction/breast_cancer_dataset/cancer_PCA_3.csv")
        X_binary = pca_breast.drop(columns=["label"]).to_numpy()

        y_binary = pca_breast["label"].map({"B": 0, "M": 1}).to_numpy()

        scaler = MinMaxScaler(feature_range=(0, 0.5))
        X_scaled = scaler.fit_transform(X_binary)

        print(f"Liczba próbek: {len(X_scaled)}, liczba cech: {X_scaled.shape[1]}")
    elif decision == "tsne":
        tsne_breast = pd.read_csv("./dim_reduction/breast_cancer_dataset/cancer_tsne_3.csv")
        X_binary = tsne_breast.drop(columns=["label"]).to_numpy()

        y_binary = tsne_breast["label"].map({"B": 0, "M": 1}).to_numpy()

        scaler = MinMaxScaler(feature_range=(0, 0.5))
        X_scaled = scaler.fit_transform(X_binary)

        print(f"Liczba próbek: {len(X_scaled)}, liczba cech: {X_scaled.shape[1]}")
    else:
        iris = load_iris()
        X, y = iris.data, iris.target

        # setosa (0) i versicolor (1)
        mask = y < 2
        X_binary, y_binary = X[mask], y[mask]

        scaler = MinMaxScaler(feature_range=(0, 0.5))
        X_scaled = scaler.fit_transform(X_binary)

        print(f"Liczba próbek: {len(X_scaled)}, liczba cech: {X_scaled.shape[1]}")
    return X_scaled, y_binary

dbs = ["iris", "ae", "pca", "tsne"]

ansatz_reps_list = [1, 2, 3]
# ansatz_reps_list = [3]

optimizers_list = ["COBYLA", "ADAM", "BFGS_own", "BFGS_scipy"]
# optimizers_list = ["COBYLA"]

# maxiter_list = [50]
maxiter_list = [25, 50]

for db in dbs:
    print(f"db: {db}")
    X_scaled, y_binary = get_database(db)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )

    backend = AerSimulator(seed_simulator=42)
    num_qubits = X_scaled.shape[1]
    fm = ZZFeatureMap(feature_dimension=X_train.shape[1], reps=1)

    




    results = []

    for reps in ansatz_reps_list:
        ansatz = RealAmplitudes(num_qubits=num_qubits, reps=reps)

        for opt in optimizers_list:
            for maxiter in maxiter_list:
                start_time = time.time()

                model = QNN(
                    feature_map=fm,
                    ansatz=ansatz,
                    backend=backend,
                    pass_manager=pm,
                    optimizer=opt,
                    shots=1024,
                    maxiter=maxiter,
                    lr=0.1,
                    seed=42,
                )

                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

                elapsed = time.time() - start_time
                acc = accuracy_score(y_test, y_pred)
                final_loss = model.loss_history_[-1]

                results.append({
                    "ansatz_reps": reps,
                    "num_params": ansatz.num_parameters,
                    "optimizer": opt,
                    "maxiter": maxiter,
                    "accuracy": round(acc, 4),
                    "final_loss": round(final_loss, 4),
                    "time_sec": round(elapsed, 2),
                })
                print(f"Done; iters: {maxiter}, optimizer: {opt}, reps of ansatz: {reps}")

    # Wyniki

    df_results = pd.DataFrame(results)
    print(df_results.to_string(index=False))

    output_file = f"./tests/results1_{db}.csv"
    df_results.to_csv(output_file, index=False)
    print(f"Zapisano wyniki do: {output_file}")