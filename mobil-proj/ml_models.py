"""
Machine-learning models implemented from scratch (pure Python).
  • Logistic Regression  (batch gradient descent)
  • Decision Tree         (Gini impurity, depth-limited)
  • Random Forest         (bootstrap + random feature subsets)
  • Evaluation helpers    (metrics, ROC, AUC)
"""

import math
import random


# ────────────────────────────────────────────────────────────────────
#  Logistic Regression
# ────────────────────────────────────────────────────────────────────

class LogisticRegression:
    """Binary classifier trained via batch gradient descent."""

    def __init__(self, learning_rate=0.1, n_iterations=300):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    # ── helpers ──────────────────────────────────────────────────────
    @staticmethod
    def _sigmoid(z):
        """Numerically stable sigmoid."""
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        ez = math.exp(z)
        return ez / (1.0 + ez)

    @staticmethod
    def _dot(w, x):
        return sum(wi * xi for wi, xi in zip(w, x))

    # ── training ─────────────────────────────────────────────────────
    def fit(self, X, y, progress_callback=None):
        """
        Train on X (list of feature vectors) and y (list of 0/1).
        progress_callback(step, total, loss) is called each epoch.
        """
        n = len(X)
        d = len(X[0])
        self.weights = [0.0] * d
        self.bias = 0.0
        self.loss_history = []

        for epoch in range(self.n_iterations):
            dw = [0.0] * d
            db = 0.0
            total_loss = 0.0

            for i in range(n):
                z = self._dot(self.weights, X[i]) + self.bias
                p = self._sigmoid(z)

                # binary cross-entropy
                pc = max(1e-15, min(1.0 - 1e-15, p))
                total_loss += -(y[i] * math.log(pc) + (1 - y[i]) * math.log(1 - pc))

                err = p - y[i]
                for j in range(d):
                    dw[j] += err * X[i][j]
                db += err

            # batch update
            for j in range(d):
                self.weights[j] -= self.learning_rate * dw[j] / n
            self.bias -= self.learning_rate * db / n

            avg_loss = total_loss / n
            self.loss_history.append(avg_loss)

            if progress_callback:
                progress_callback(epoch + 1, self.n_iterations, avg_loss)

    # ── inference ────────────────────────────────────────────────────
    def predict_proba(self, X):
        """Probability of class 1 for every row."""
        return [self._sigmoid(self._dot(self.weights, x) + self.bias) for x in X]

    def predict(self, X, threshold=0.5):
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]

    def predict_single(self, x):
        """Return (label, probability) for one sample."""
        p = self._sigmoid(self._dot(self.weights, x) + self.bias)
        return (1 if p >= 0.5 else 0), p


# ────────────────────────────────────────────────────────────────────
#  Decision Tree  (Gini, depth-limited, optional random features)
# ────────────────────────────────────────────────────────────────────

class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "value")

    def __init__(self, feature=None, threshold=None,
                 left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value           # leaf probability

    @property
    def is_leaf(self):
        return self.value is not None


class DecisionTree:
    def __init__(self, max_depth=8, min_samples_split=5, max_features=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.root = None

    # ── Gini impurity ────────────────────────────────────────────────
    @staticmethod
    def _gini(y):
        n = len(y)
        if n == 0:
            return 0.0
        p = sum(y) / n
        return 1.0 - p * p - (1.0 - p) * (1.0 - p)

    # ── best split search ────────────────────────────────────────────
    def _best_split(self, X, y):
        n = len(X)
        d = len(X[0])
        feats = (random.sample(range(d), min(self.max_features, d))
                 if self.max_features else list(range(d)))

        parent_gini = self._gini(y)
        best_gain, best_feat, best_thr = -1.0, None, None

        for f in feats:
            col = sorted(set(X[i][f] for i in range(n)))
            # subsample thresholds for speed
            if len(col) > 25:
                step = max(1, len(col) // 25)
                col = col[::step]
            for k in range(len(col) - 1):
                thr = (col[k] + col[k + 1]) / 2.0
                ly, ry = [], []
                for i in range(n):
                    (ly if X[i][f] <= thr else ry).append(y[i])
                if len(ly) < 2 or len(ry) < 2:
                    continue
                gain = parent_gini - (len(ly) * self._gini(ly) +
                                      len(ry) * self._gini(ry)) / n
                if gain > best_gain:
                    best_gain, best_feat, best_thr = gain, f, thr

        return best_feat, best_thr, best_gain

    # ── recursive build ──────────────────────────────────────────────
    def _build(self, X, y, depth):
        pos = sum(y)
        n = len(y)

        if (depth >= self.max_depth or n < self.min_samples_split
                or pos == 0 or pos == n):
            return _Node(value=pos / n if n else 0.0)

        feat, thr, gain = self._best_split(X, y)
        if feat is None or gain <= 0:
            return _Node(value=pos / n)

        lX, ly, rX, ry = [], [], [], []
        for i in range(n):
            if X[i][feat] <= thr:
                lX.append(X[i]); ly.append(y[i])
            else:
                rX.append(X[i]); ry.append(y[i])

        return _Node(feature=feat, threshold=thr,
                     left=self._build(lX, ly, depth + 1),
                     right=self._build(rX, ry, depth + 1))

    # ── public API ───────────────────────────────────────────────────
    def fit(self, X, y):
        self.root = self._build(X, y, 0)

    def _predict_one(self, x, node):
        if node.is_leaf:
            return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_one(x, node.left)
        return self._predict_one(x, node.right)

    def predict_proba(self, X):
        return [self._predict_one(x, self.root) for x in X]

    def predict(self, X, threshold=0.5):
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]


# ────────────────────────────────────────────────────────────────────
#  Random Forest
# ────────────────────────────────────────────────────────────────────

class RandomForest:
    def __init__(self, n_trees=20, max_depth=8, min_samples_split=5):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.trees = []
        self.feature_importances = None

    @staticmethod
    def _bootstrap(X, y, rng):
        n = len(X)
        idx = [rng.randint(0, n - 1) for _ in range(n)]
        return [X[i] for i in idx], [y[i] for i in idx]

    def fit(self, X, y, progress_callback=None, seed=42):
        rng = random.Random(seed)
        d = len(X[0])
        max_f = max(1, int(math.sqrt(d)))
        self.trees = []

        for t in range(self.n_trees):
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=max_f,
            )
            bX, by = self._bootstrap(X, y, rng)
            tree.fit(bX, by)
            self.trees.append(tree)
            if progress_callback:
                progress_callback(t + 1, self.n_trees)

        self._compute_importances(X, y, rng)

    # ── permutation-based feature importances ────────────────────────
    def _compute_importances(self, X, y, rng):
        d = len(X[0])
        base = self._accuracy(X, y)
        imp = []
        for j in range(d):
            Xp = [row[:] for row in X]
            vals = [Xp[i][j] for i in range(len(X))]
            rng.shuffle(vals)
            for i in range(len(X)):
                Xp[i][j] = vals[i]
            imp.append(max(0.0, base - self._accuracy(Xp, y)))
        total = sum(imp) or 1.0
        self.feature_importances = [v / total for v in imp]

    def _accuracy(self, X, y):
        preds = self.predict(X)
        return sum(p == t for p, t in zip(preds, y)) / len(y)

    # ── inference ────────────────────────────────────────────────────
    def predict_proba(self, X):
        all_p = [tree.predict_proba(X) for tree in self.trees]
        return [sum(all_p[t][i] for t in range(len(self.trees))) / len(self.trees)
                for i in range(len(X))]

    def predict(self, X, threshold=0.5):
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]

    def predict_single(self, x):
        probs = [tree._predict_one(x, tree.root) for tree in self.trees]
        avg = sum(probs) / len(probs)
        return (1 if avg >= 0.5 else 0), avg


# ────────────────────────────────────────────────────────────────────
#  Evaluation helpers
# ────────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred):
    tp = sum(t == 1 and p == 1 for t, p in zip(y_true, y_pred))
    tn = sum(t == 0 and p == 0 for t, p in zip(y_true, y_pred))
    fp = sum(t == 0 and p == 1 for t, p in zip(y_true, y_pred))
    fn = sum(t == 1 and p == 0 for t, p in zip(y_true, y_pred))

    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)

    return dict(accuracy=acc, precision=prec, recall=rec, f1=f1,
                tp=tp, tn=tn, fp=fp, fn=fn)


def compute_roc_curve(y_true, y_probs, n_points=200):
    """Return (fpr_list, tpr_list)."""
    total_pos = sum(y_true)
    total_neg = len(y_true) - total_pos
    fpr, tpr = [], []
    for i in range(n_points + 1):
        thr = i / n_points
        tp = sum(1 for t, p in zip(y_true, y_probs) if t == 1 and p >= thr)
        fp_ = sum(1 for t, p in zip(y_true, y_probs) if t == 0 and p >= thr)
        tpr.append(tp / max(total_pos, 1))
        fpr.append(fp_ / max(total_neg, 1))
    return fpr, tpr


def compute_auc(fpr, tpr):
    """Trapezoidal AUC."""
    pts = sorted(zip(fpr, tpr))
    area = 0.0
    for i in range(1, len(pts)):
        area += (pts[i][0] - pts[i - 1][0]) * (pts[i][1] + pts[i - 1][1]) / 2
    return abs(area)
