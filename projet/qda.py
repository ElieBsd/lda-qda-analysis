import numpy as np

class QDA:
    """Implémentation probabiliste de l'Analyse Discriminante Quadratique (QDA)"""
    
    NAME = "QDA"

    def __init__(self, reg_param=1e-4):
        self.params = {}
        self.classes_ = None
        self.reg_param = reg_param
        
    def fit(self, X, y):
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
        "Calcule delta_k(x) pour une seule classe c et un seul vecteur x"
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
        "X est une matrice (N_samples, N_features)"
        predictions = []
        
        for x in X:
            scores = []
            for c in self.classes_:
                score = self.calculate_score(x, c)
                scores.append(score)
                
            best_class = self.classes_[np.argmax(scores)]
            predictions.append(best_class)
            
        return np.array(predictions)