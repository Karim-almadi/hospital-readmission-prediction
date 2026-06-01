import numpy as np
import pandas as pd
class logistic_regression:
    def __init__(self,lr=1e-3,steps=1000):
        self.lr=lr
        self.steps=steps
        self.pos_weight=1
        self.neg_weight=1

    def sigmoid(self, x):
        return 1/(1 + np.exp(-x))

    def binary_cross_entropy(self, y_true, y_pred):
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    def predict_proba(self, X):
        z= np.dot(X, self.w) + self.b
        return self.sigmoid(z)

    def gradient_descent(self, X, y_true, y_pred):
        weights=np.where(y_true==1,self.pos_weight,self.neg_weight)
        m = len(y_true)
        dw = (1/m) * np.dot(X.T, weights * (y_pred - y_true))
        db = (1/m) * np.sum(weights * (y_pred - y_true))
        self.w -= self.lr * dw
        self.b -= self.lr * db
        return self.w, self.b

    def fit(self, X, y_true, balanced=True):
        if balanced:
            pos=np.sum(y_true)
            neg=len(y_true)-pos
            self.pos_weight=len(y_true)/(2*pos)
            self.neg_weight=len(y_true)/(2*neg)
        else:
            self.pos_weight=1
            self.neg_weight=1
        
        n = X.shape[1]
        self.w = np.zeros((n,))
        self.b = 0
        for _ in range(self.steps):
            y_pred = self.predict_proba(X)
            self.w, self.b = self.gradient_descent(X, y_true, y_pred)
            if _ % 100 == 0:
                loss = self.binary_cross_entropy(y_true, y_pred)
                print(f'Step {_}, Loss: {loss:.4f}')
        return self.w, self.b
    
    def predict(self, X):
        y_pred = self.predict_proba(X)
        return (y_pred >= 0.5).astype(int)
    

def map_icd9(code):
    if pd.isna(code):
        return 'Other'
    if code[0]=='V' or code[0]=='E':
        return 'Other'
    try:
        num_code=float(code)
        if (num_code>=390 and num_code<460) or num_code==785:
            return 'Circulatory'
        elif (num_code>=460 and num_code<520) or num_code==786:
            return 'Respiratory'
        elif (num_code>=520 and num_code<580) or num_code==787:
            return 'Digestive'
        elif num_code>=250 and num_code<251:
            return 'Diabetes'
        elif num_code>=800 and num_code<1000:
            return 'Injury'
        elif num_code>=710 and num_code<740:
            return 'Musculoskeletal'
        elif (num_code>=580 and num_code<630) or num_code==788:
            return 'Genitourinary'
        elif num_code>=140 and num_code<240:
            return 'Neoplasms' 
        else:
            return 'Other'
    except:
        return 'Other'