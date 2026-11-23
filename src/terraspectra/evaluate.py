from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

def report(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {"precision": p, "recall": r, "f1": f, "confusion_matrix": confusion_matrix(y_true, y_pred).tolist()}
