import numpy as np

class LDA:
    """Implémentation probabiliste de l'Analyse Discriminante Linéaire (LDA)"""

    NAME = "LDA"

    def __init__(self, reg_param=1e-4):
        self.params = {}
        self.classes_ = None
        self.shared_cov = None
        self.reg_param = reg_param

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_samples, n_features = X.shape
        
        pooled_cov = np.zeros((n_features, n_features))             # Initialisation

        for c in self.classes_:
            X_c = X[y == c]
            n_c = X_c.shape[0]

            prior = n_c / n_samples
            mean = np.mean(X_c, axis=0)

            cov_c = np.cov(X_c, rowvar=False)                       # Covariance empirique de la classe
            pooled_cov += (n_c - 1) * cov_c                         # Accumulation pondérée pour la covariance partagée
            self.params[c] = {
                "prior": prior,
                "mean": mean
            }

        
        pooled_cov /= (n_samples - len(self.classes_))              # Normalisation (Ajuste la covariance en fonction du nombre d'échantillons)
        pooled_cov += self.reg_param * np.eye(n_features)                # Régularisation numérique (Ajoute λI pour assurer l'inversibilité)

        self.shared_cov = pooled_cov
        


    def calculate_score(self, x, c):
        """
        Calcule le score discriminant linéaire delta_k(x) pour une classe c et un vecteur x
        """
        params = self.params[c]
        mean = params["mean"]
        prior = params["prior"]
        shared_cov = self.shared_cov
        inv_cov = np.linalg.inv(shared_cov)

        term1 = x.T @ inv_cov @ mean                # (x^T Sigma^-1 mu_k)
        term2 = -1/2 * mean.T @ inv_cov @ mean      # (-0.5 mu_k^T Sigma^-1 mu_k)
        term3 = np.log(prior)

        score = term1 + term2 + term3
        return score
    
    def predict(self, X):
        """
        Prédit la classe pour chaque observation de X
        """
        predictions = []

        for x in X:
            scores = []
            for c in self.classes_:
                score = self.calculate_score(x, c)
                scores.append(score)

            best_class = self.classes_[np.argmax(scores)]
            predictions.append(best_class)

        return np.array(predictions)
        