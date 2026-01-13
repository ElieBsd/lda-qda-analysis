import numpy as np

class Metrics: 
    """
    Classe utilitaire pour calculer les métriques de performance d'un modèle de classification binaire.
    Gère les calculs de la matrice de confusion, Accuracy, Précision, Rappel et F1-Score.
    """
    def __init__(self, y_true, y_pred):
        """
        Initialise l'instance avec les vraies valeurs et les prédictions.

        Args:
            y_true (array-like): Tableau des vrais labels (0 ou 1).
            y_pred (array-like): Tableau des labels prédits par le modèle (0 ou 1).
        """
        self.y_true = np.array(y_true)
        self.y_pred = np.array(y_pred)
        
        self.TP, self.TN, self.FP, self.FN = self.calculate_confusion_matrix()
        
    def calculate_confusion_matrix(self):
        """
        Calcule les composantes de la matrice de confusion.

        Returns:
            tuple: (TP, TN, FP, FN) où :
                - TP : Vrais Positifs (True Positives)
                - TN : Vrais Négatifs (True Negatives)
                - FP : Faux Positifs (False Positives)
                - FN : Faux Négatifs (False Negatives)
        """
        TP = np.sum((self.y_true == 1) & (self.y_pred == 1))
        TN = np.sum((self.y_true == 0) & (self.y_pred == 0))
        FP = np.sum((self.y_true == 0) & (self.y_pred == 1))
        FN = np.sum((self.y_true == 1) & (self.y_pred == 0))
        
        return TP, TN, FP, FN
    
    def accuracy(self):
        """
        Calcule l'exactitude (Accuracy) : proportion de prédictions correctes.
        Formule : (TP + TN) / (TP + TN + FP + FN)

        Returns:
            float: Score entre 0.0 et 1.0.
        """
        num = self.TP + self.TN
        den = self.TP + self.TN + self.FP + self.FN
        if den != 0:
            return num/den
        else:
            return 0.0
        
    def precision(self):
        """
        Calcule la précision (Precision) : pertinence des prédictions positives.
        Formule : TP / (TP + FP)

        Returns:
            float: Score entre 0.0 et 1.0.
        """
        den = self.TP + self.FP
        if den != 0:
            return self.TP/den
        else:
            return 0.0
        
    def recall(self):
        """
        Calcule le rappel (Recall) : capacité à trouver tous les positifs.
        Formule : TP / (TP + FN)

        Returns:
            float: Score entre 0.0 et 1.0.
        """
        den = self.TP + self.FN
        if den != 0:
            return self.TP / den
        else:
            return 0.0
        
    def F1_score(self):
        """
        Calcule le F1-Score : moyenne harmonique entre précision et rappel.
        Utile quand les classes sont déséquilibrées.
        Formule : 2 * (Precision * Recall) / (Precision + Recall)

        Returns:
            float: Score entre 0.0 et 1.0.
        """
        P = self.precision()
        R = self.recall()
        den = P + R
        if den != 0:
            return (2*P*R) / den
        else:
            return 0.0
        
    def get_confusion_matrix(self):
        """
        Retourne la matrice de confusion sous forme de tableau NumPy 2x2.
        Format : [[TN, FP]
                  [FN, TP]]
                  
        La diagonale (TN, TP) c'est quand l'IA a raison, on veut des gros chiffres ici
        La diagonale (FP, FN) c'est la confusion, on veut des zéros ici
        
        Returns:
            np.ndarray: Matrice 2x2.
        """
        return np.array([[self.TN, self.FP], [self.FN, self.TP]])
    
    def print_report(self):
        """
        Affiche un rapport complet formaté dans la console contenant :
        - Les métriques principales (Accuracy, Precision, Recall, F1).
        - La matrice de confusion textuelle.
        """
        acc = self.accuracy()
        prec = self.precision()
        rec = self.recall()
        f1 = self.F1_score()

        print("\n" + "="*40)
        print(f"{'MÉTRIQUE':<20} | {'VALEUR':<10}")
        print("-" * 40)
        print(f"{'Accuracy':<20} | {acc:.2%}") 
        print(f"{'Precision':<20} | {prec:.2%}")
        print(f"{'Recall (Rappel)':<20} | {rec:.2%}")
        print(f"{'F1 Score':<20} | {f1:.2%}")
        print("-" * 40)
        
        print("\nMATRICE DE CONFUSION :")
        print(f"{'':<15} {'Prédit: 0':<12} {'Prédit: 1':<12}")
        print(f"{'Réel: 0':<15} {self.TN:<12} {self.FP:<12}")
        print(f"{'Réel: 1':<15} {self.FN:<12} {self.TP:<12}")
        print("="*40 + "\n")