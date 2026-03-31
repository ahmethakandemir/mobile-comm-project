"""
QThread worker that trains both models off the main / UI thread and
reports progress via Qt signals.
"""

from PyQt5.QtCore import QThread, pyqtSignal

from ml_models import (
    LogisticRegression,
    RandomForest,
    compute_metrics,
    compute_roc_curve,
    compute_auc,
)


class TrainingWorker(QThread):
    """
    Signals
    -------
    progress_updated(int, str)   – (0-100 percentage, status message)
    training_complete(dict)      – full results payload
    error_occurred(str)          – description on failure
    """

    progress_updated = pyqtSignal(int, str)
    training_complete = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        train_X, train_y,
        test_X, test_y,
        train_X_norm, test_X_norm,
        parent=None,
    ):
        super().__init__(parent)
        self.train_X = train_X
        self.train_y = train_y
        self.test_X = test_X
        self.test_y = test_y
        self.train_X_norm = train_X_norm
        self.test_X_norm = test_X_norm

    # ─────────────────────────────────────────────────────────────────
    def run(self):
        try:
            # ── Phase 1 : Logistic Regression  (0 → 50 %) ───────────
            self.progress_updated.emit(0, "Training Logistic Regression …")
            lr = LogisticRegression(learning_rate=0.1, n_iterations=300)

            def _lr_cb(step, total, loss):
                pct = int(step / total * 50)
                self.progress_updated.emit(
                    pct, f"LR epoch {step}/{total}  loss {loss:.4f}")

            lr.fit(self.train_X_norm, self.train_y, progress_callback=_lr_cb)

            # ── Phase 2 : Random Forest        (50 → 90 %) ──────────
            self.progress_updated.emit(50, "Training Random Forest …")
            rf = RandomForest(n_trees=20, max_depth=8, min_samples_split=5)

            def _rf_cb(step, total):
                pct = 50 + int(step / total * 40)
                self.progress_updated.emit(pct, f"RF tree {step}/{total}")

            rf.fit(self.train_X, self.train_y, progress_callback=_rf_cb)

            # ── Phase 3 : Evaluation           (90 → 100 %) ─────────
            self.progress_updated.emit(90, "Evaluating models …")

            lr_test_preds = lr.predict(self.test_X_norm)
            lr_test_probs = lr.predict_proba(self.test_X_norm)
            rf_test_preds = rf.predict(self.test_X)
            rf_test_probs = rf.predict_proba(self.test_X)

            lr_met = compute_metrics(self.test_y, lr_test_preds)
            rf_met = compute_metrics(self.test_y, rf_test_preds)

            lr_fpr, lr_tpr = compute_roc_curve(self.test_y, lr_test_probs)
            rf_fpr, rf_tpr = compute_roc_curve(self.test_y, rf_test_probs)
            lr_auc = compute_auc(lr_fpr, lr_tpr)
            rf_auc = compute_auc(rf_fpr, rf_tpr)

            # LR "importance" ≈ |weight| (normalised)
            raw = [abs(w) for w in lr.weights]
            s = sum(raw) or 1.0
            lr_imp = [v / s for v in raw]

            results = dict(
                lr_model=lr,
                rf_model=rf,
                lr_metrics=lr_met,
                rf_metrics=rf_met,
                lr_test_probs=lr_test_probs,
                rf_test_probs=rf_test_probs,
                lr_loss_history=lr.loss_history,
                lr_fpr=lr_fpr, lr_tpr=lr_tpr, lr_auc=lr_auc,
                rf_fpr=rf_fpr, rf_tpr=rf_tpr, rf_auc=rf_auc,
                lr_importances=lr_imp,
                rf_importances=rf.feature_importances,
                test_y=self.test_y,
                lr_test_preds=lr_test_preds,
                rf_test_preds=rf_test_preds,
                test_X=self.test_X,
            )

            self.progress_updated.emit(100, "✓ Training complete")
            self.training_complete.emit(results)

        except Exception as exc:           # noqa: BLE001
            self.error_occurred.emit(str(exc))
