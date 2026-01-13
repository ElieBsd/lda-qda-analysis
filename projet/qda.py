import numpy as np

class QDA:
    """
    Implémentation probabiliste de l'Analyse Discriminante Quadratique (QDA).
    
    Ce classifieur modélise la distribution de chaque classe par une Gaussienne multivariée
    avec sa propre matrice de covariance.
    """
    
    def __init__(self, reg_param=1e-4):
        """
        Initialise le modèle QDA.

        Args:
            reg_param (float): Paramètre de régularisation ajouté à la diagonale des 
                               matrices de covariance pour éviter les matrices singulières.
                               Défaut à 1e-4.
        """
        self.params = {}
        self.classes_ = None
        self.reg_param = reg_param
        
    def fit(self, X, y):
        """
        Entraîne le modèle en estimant les paramètres (priors, moyennes, covariances) 
        pour chaque classe.

        Args:
            X (np.ndarray): Matrice des features d'entraînement de forme (n_samples, n_features).
            y (np.ndarray): Vecteur des labels d'entraînement de forme (n_samples,).
        """
        self.classes_ = np.unique(y)
        
        for c in self.classes_:
            X_c = X[y == c]
            prior = X_c.shape[0] / X.shape[0]
            mean = np.mean(X_c, axis=0)
            cov = np.cov(X_c, rowvar=False)
            cov += self.reg_param * np.eye(cov.shape[0])
            
            self.params[c] = {
                "prior": prior,
                "mean": mean,
                "cov": cov
            }
            
    def calculate_score(self, x, c):
        """
        Calcule le score discriminant quadratique (log-vraisemblance a posteriori) 
        pour un échantillon x et une classe c.
        
        Formule : delta_k(x) = -1/2 * log|Sigma_k| - 1/2 * (x - mu_k)^T * Sigma_k^-1 * (x - mu_k) + log(pi_k)

        Args:
            x (np.ndarray): Vecteur d'une seule observation (n_features,).
            c (int/str): La classe cible pour laquelle calculer le score.

        Returns:
            float: Le score discriminant.
        """
        params = self.params[c]
        mean = params["mean"]
        prior = params["prior"]
        cov = params["cov"]
        
        inv_cov = np.linalg.inv(cov)
        log_det = np.log(np.linalg.det(cov))
        diff = x - mean
        dist = diff.T @ inv_cov @ diff
        
        score = -1/2 * log_det - 1/2 * dist + np.log(prior)
        return score
    
    def predict(self, X):
        """
        Prédit la classe pour chaque échantillon de X.
        La classe prédite est celle qui maximise le score discriminant.

        Args:
            X (np.ndarray): Matrice des données à prédire (n_samples, n_features).

        Returns:
            np.ndarray: Vecteur des prédictions.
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