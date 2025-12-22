import numpy as np

class Metrics: 
    def __init__(self, y_true, y_pred):
        """
        y_true : tableau des vraies valeurs (0 ou 1)
        y_pred : tableua des prédictions (0 ou 1)
        """
        self.y_true = np.array(y_true)
        self.y_pred = np.array(y_pred)
        
        self.TP, self.TN, self.FP, self.FN = self.calculate_confusion_matrix()
        
    def calculate_confusion_matrix(self):
        TP = np.sum((self.y_true == 1) & (self.y_pred == 1))
        TN = np.sum((self.y_true == 0) & (self.y_pred == 0))
        FP = np.sum((self.y_true == 0) & (self.y_pred == 1))
        FN = np.sum((self.y_true == 1) & (self.y_pred == 0))
        
        return TP, TN, FP, FN
    
    def accuracy(self):
        num = self.TP + self.TN
        den = self.TP + self.TN + self.FP + self.FN
        if den != 0:
            return num/den
        else:
            return 0.0
        
    def precision(self):
        den = self.TP + self.FP
        if den != 0:
            return self.TP/den
        else:
            return 0.0
        
    def recall(self):
        den = self.TP + self.FN
        if den != 0:
            return self.TP / den
        else:
            return 0.0
        
    def F1_score(self):
        P = self.precision()
        R = self.recall()
        den = P + R
        if den != 0:
            return (2*P*R) / den
        else:
            return 0.0
        
    def get_confusion_matrix(self):
        """
        Format : [[TN, FP]
                  [FN, TP]]
        La diagonale (TN, TP) c'est quand l'IA a raison, on veut des gros chiffres ici
        La diagonale (FP, FN) c'est la confusion, on veut des zéros ici
        """
        return np.array([[self.TN, self.FP], [self.FN, self.TP]])
    
    def print_report(self):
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