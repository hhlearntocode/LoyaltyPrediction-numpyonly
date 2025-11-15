import numpy as np

class LogisticRegression:
    
    def __init__(self, learning_rate=0.01, n_iterations=1000, regularization=None, lambda_reg=0.01):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.regularization = regularization
        self.lambda_reg = lambda_reg
        self.weights = None
        self.bias = None
        self.losses = []
        
    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def compute_loss(self, y_true, y_pred):
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        log_pred = np.log(y_pred)
        log_one_minus_pred = np.log(1 - y_pred)
        loss_components = np.einsum('i,i->', y_true, log_pred) + np.einsum('i,i->', 1 - y_true, log_one_minus_pred)
        loss = -loss_components / len(y_true)
        if self.regularization == 'l2':
            weight_norm_sq = np.einsum('i,i->', self.weights, self.weights)
            loss += self.lambda_reg * weight_norm_sq / (2 * len(y_true))
        elif self.regularization == 'l1':
            weight_abs_sum = np.einsum('i->', np.abs(self.weights))
            loss += self.lambda_reg * weight_abs_sum / len(y_true)
        return loss
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        for i in range(self.n_iterations):
            linear_model = np.einsum('ij,j->i', X, self.weights) + self.bias
            y_pred = self.sigmoid(linear_model)
            
            error = y_pred - y
            dw = np.einsum('ij,i->j', X, error) / n_samples
            db = np.einsum('i->', error) / n_samples
            
            if self.regularization == 'l2':
                dw_reg = np.einsum('j,j->j', np.full(n_features, self.lambda_reg / n_samples), self.weights)
                dw = dw + dw_reg
            elif self.regularization == 'l1':
                dw_reg = np.einsum('j,j->j', np.full(n_features, self.lambda_reg / n_samples), np.sign(self.weights))
                dw = dw + dw_reg
            
            self.weights = self.weights - self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            if i % 100 == 0:
                loss = self.compute_loss(y, y_pred)
                self.losses.append(loss)
    
    def predict_proba(self, X):
        linear_model = np.einsum('ij,j->i', X, self.weights) + self.bias
        return self.sigmoid(linear_model)
    
    def predict(self, X, threshold=0.5):
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)

def accuracy_score(y_true, y_pred):
    return np.mean(y_true == y_pred)

def precision_score(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return tp / (tp + fp) if (tp + fp) > 0 else 0

def recall_score(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return tp / (tp + fn) if (tp + fn) > 0 else 0

def f1_score(y_true, y_pred):
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    return 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0

def confusion_matrix(y_true, y_pred):
    classes = np.array([0, 1])
    n_classes = len(classes)
    y_true_int = y_true.astype(int)
    y_pred_int = y_pred.astype(int)
    
    true_mask = y_true_int[:, None] == classes[None, :]
    pred_mask = y_pred_int[:, None] == classes[None, :]
    
    true_indices = np.argmax(true_mask, axis=1)
    pred_indices = np.argmax(pred_mask, axis=1)
    
    flat_indices = true_indices * n_classes + pred_indices
    cm_flat = np.bincount(flat_indices, minlength=n_classes * n_classes)
    cm = cm_flat.reshape(n_classes, n_classes)
    
    return cm

def roc_curve(y_true, y_scores):
    thresholds = np.sort(np.unique(y_scores))[::-1]
    y_pred_matrix = (y_scores[:, None] >= thresholds[None, :]).astype(int)
    
    y_true_expanded = y_true[:, None]
    tp = np.sum((y_true_expanded == 1) & (y_pred_matrix == 1), axis=0)
    fp = np.sum((y_true_expanded == 0) & (y_pred_matrix == 1), axis=0)
    tn = np.sum((y_true_expanded == 0) & (y_pred_matrix == 0), axis=0)
    fn = np.sum((y_true_expanded == 1) & (y_pred_matrix == 0), axis=0)
    
    tpr = np.where((tp + fn) > 0, tp / (tp + fn), 0)
    fpr = np.where((fp + tn) > 0, fp / (fp + tn), 0)
    
    return fpr, tpr

def auc_score(fpr, tpr):
    return np.trapz(tpr, fpr)

def cross_validation(X, y, model_class, k_folds=5, **model_params):
    n_samples = X.shape[0]
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    fold_size = n_samples // k_folds
    
    fold_indices = np.array_split(indices, k_folds)
    scores = np.zeros(k_folds)
    
    for i in range(k_folds):
        test_indices = fold_indices[i]
        train_indices = np.concatenate([fold_indices[j] for j in range(k_folds) if j != i])
        
        X_train, X_test = X[train_indices], X[test_indices]
        y_train, y_test = y[train_indices], y[test_indices]
        
        model = model_class(**model_params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        scores[i] = accuracy_score(y_test, y_pred)
    
    return scores, np.mean(scores), np.std(scores)

def chi_square_test(contingency_table):
    observed = contingency_table.astype(float)
    row_sums = np.einsum('ij->i', observed)
    col_sums = np.einsum('ij->j', observed)
    grand_total = np.einsum('ij->', observed)
    
    if grand_total == 0:
        return 0.0, 1.0, 0
    
    expected = np.einsum('i,j->ij', row_sums, col_sums) / grand_total
    epsilon = 1e-10
    expected_safe = np.where(expected > 0, expected, epsilon)
    
    chi2 = np.einsum('ij,ij->', (observed - expected) ** 2, 1.0 / expected_safe)
    
    rows, cols = observed.shape
    df = (rows - 1) * (cols - 1)
    
    if df == 0:
        return chi2, 1.0, df
    
    z = np.sqrt(chi2)
    p_value = 2 * (1 - 0.5 * (1 + np.sign(z) * (1 - np.exp(-2 * z * z / np.pi))))
    
    if df == 1:
        if chi2 < 0.001:
            p_value = 1.0
        elif chi2 < 3.84:
            p_value = 1 - chi2 / 10
        elif chi2 < 6.63:
            p_value = 0.01 + (6.63 - chi2) / (6.63 - 3.84) * 0.04
        else:
            p_value = max(0.001, np.exp(-chi2 / 2))
    
    return chi2, p_value, df

