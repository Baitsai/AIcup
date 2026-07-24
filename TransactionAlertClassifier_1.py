# -*- coding: utf-8 -*-
"""
2025玉山人工智慧挑戰賽範例程式碼
"""
import os
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score
from catboost import CatBoostClassifier

def LoadCSV(dir_path):
    """
    讀取挑戰賽提供的3個資料集：交易資料、警示帳戶註記、待預測帳戶清單
    Args:
        dir_path (str): 資料夾，請把上述3個檔案放在同一個資料夾
    
    Returns:
        df_txn: 交易資料 DataFrame
        df_alert: 警示帳戶註記 DataFrame
        df_test: 待預測帳戶清單 DataFrame
    """
    df_txn = pd.read_csv(os.path.join(dir_path, 'acct_transaction.csv'))
    df_alert = pd.read_csv(os.path.join(dir_path, 'acct_alert.csv'))
    df_test = pd.read_csv(os.path.join(dir_path, 'acct_predict.csv'))
    
    print("(Finish) Load Dataset.")
    return df_txn, df_alert, df_test

def _safe_is_esun_series(df, acct_col, type_col):
    """
    將帳戶+型別轉成 (acct, is_esun)；型別可能是 0/1、True/False、或字串，這裡做穩健轉換。
    """
    s = df[[acct_col, type_col]].drop_duplicates().copy()
    col = s[type_col]

    if col.dtype == "O":  # 字串/混合
        col_norm = col.astype(str).str.lower().str.strip()
        is_esun = col_norm.isin({"1", "true", "yes", "esun"})
    else:
        # 視非零為 True
        is_esun = col.astype("float").fillna(0.0) != 0.0

    out = s.rename(columns={acct_col: "acct"})
    out["is_esun"] = is_esun.astype("int8")
    return out[["acct", "is_esun"]]

def PreProcessing(df):
    df = df.copy()

    # ------- 安全解析小時：若沒有時間欄，或解析失敗，就全設為白天 -------
    time_col = None
    for cand in ["txn_time", "tx_time", "time", "txn_dt", "txn_datetime"]:
        if cand in df.columns:
            time_col = cand
            break

    if time_col is not None:
        # 先嘗試兩種常見格式，再退回自動解析
        ts = pd.to_datetime(df[time_col], format="%H:%M:%S", errors="coerce")
        if ts.isna().all():
            ts = pd.to_datetime(df[time_col], errors="coerce")
        df["txn_hour"] = ts.dt.hour
        df["is_night"] = df["txn_hour"].between(0, 5).astype(int)
    else:
        df["is_night"] = 0  # 沒有時間欄，視為無夜間交易

    # ------- 夜間比例（出金 / 入金） -------
    night_ratio_from = (
        df.groupby("from_acct")["is_night"].mean().rename("night_txn_ratio_out")
    )
    night_ratio_to = (
        df.groupby("to_acct")["is_night"].mean().rename("night_txn_ratio_in")
    )

    # ------- 出金/入金彙總 -------
    g_from = df.groupby("from_acct").agg(
        out_txn_cnt=("txn_amt", "size"),
        out_sum_amt=("txn_amt", "sum"),
        out_max_amt=("txn_amt", "max"),
        out_min_amt=("txn_amt", "min"),
        out_avg_amt=("txn_amt", "mean"),
        out_std_amt=("txn_amt", "std"),
        out_median_amt=("txn_amt", "median"),
        out_deg=("to_acct", pd.Series.nunique),
    )
    g_from.index.name = "acct"

    g_to = df.groupby("to_acct").agg(
        in_txn_cnt=("txn_amt", "size"),
        in_sum_amt=("txn_amt", "sum"),
        in_max_amt=("txn_amt", "max"),
        in_min_amt=("txn_amt", "min"),
        in_avg_amt=("txn_amt", "mean"),
        in_std_amt=("txn_amt", "std"),
        in_median_amt=("txn_amt", "median"),
        in_deg=("from_acct", pd.Series.nunique),
    )
    g_to.index.name = "acct"

    # 防呆（有些版本 std/median 可能掉欄）
    for c in ["out_std_amt", "out_median_amt"]:
        if c not in g_from.columns: g_from[c] = 0.0
    for c in ["in_std_amt", "in_median_amt"]:
        if c not in g_to.columns: g_to[c] = 0.0

    # ------- 合併並把夜間比例 join 回來 -------
    feat = g_from.join(g_to, how="outer")
    feat = feat.join(night_ratio_from, how="left")
    feat = feat.join(night_ratio_to, how="left")
    feat = feat.fillna(0.0).reset_index()

    # （關鍵）確保欄位一定存在，避免 KeyError
    for c in ["night_txn_ratio_out", "night_txn_ratio_in"]:
        if c not in feat.columns:
            feat[c] = 0.0

    # ------- is_esun -------
    df_from = df[["from_acct", "from_acct_type"]].rename(
        columns={"from_acct": "acct", "from_acct_type": "is_esun"}
    )
    df_to = df[["to_acct", "to_acct_type"]].rename(
        columns={"to_acct": "acct", "to_acct_type": "is_esun"}
    )
    df_acc = pd.concat([df_from, df_to], ignore_index=True)
    df_acc = df_acc.groupby("acct", as_index=False)["is_esun"].max()
    feat = feat.merge(df_acc, on="acct", how="left")
    feat["is_esun"] = feat["is_esun"].fillna(0).astype("int8")

    # ------- 衍生特徵 -------
    feat["net_amt"]  = feat["out_sum_amt"] - feat["in_sum_amt"]
    feat["io_ratio"] = feat["out_sum_amt"] / (feat["in_sum_amt"] + 1e-9)
    feat["total_txn_cnt"] = feat["out_txn_cnt"] + feat["in_txn_cnt"]
    feat["total_deg"]     = feat["out_deg"] + feat["in_deg"]

    # 綜合夜間比例（加權平均），避免 0/0
    denom = feat["out_txn_cnt"] + feat["in_txn_cnt"]
    feat["night_txn_ratio"] = np.where(
        denom > 0,
        (feat["night_txn_ratio_out"] * feat["out_txn_cnt"]
         + feat["night_txn_ratio_in"] * feat["in_txn_cnt"]) / denom,
        0.0
    )

    # 清理 NaN/inf
    feat = feat.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    print("(Finish) PreProcessing")
    return feat

def TrainTestSplit(df, df_alert, df_test):
    """
    切分訓練集及測試集，並為訓練集的帳戶標上警示label (0為非警示、1為警示)
    訓練集：只用 ESUN 戶，且排除 df_test 裡面要預測的帳戶（避免洩漏）。

    標籤 y_train：acct 是否出現在 df_alert（1=警示，0=非警示）。

    測試集：df_test 裡的帳戶在 df_feat 的特徵列。
    備註:
        1. 測試集為待預測帳戶清單，你需要預測它們
        2. 此切分僅為範例，較標準的做法是基於訓練集再且分成train和validation，請有興趣的參賽者自行切分
        3. 由於待預測帳戶清單僅為玉山戶，所以我們在此範例僅使用玉山帳戶做訓練
    """  
    X_train = df[(~df['acct'].isin(df_test['acct'])) & (df['is_esun']==1)].drop(columns=['is_esun']).copy()
    y_train = X_train['acct'].isin(df_alert['acct']).astype(int)
    X_test = df[df['acct'].isin(df_test['acct'])].drop(columns=['is_esun']).copy()
    
    print("(Finish) Train-Test-Split")
    return X_train, X_test, y_train

def _best_threshold_for_f1(y_true, proba):
    """
    在 [0.05, 0.95] 搜尋最佳機率閾值以最大化 F1。
    """
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        pred = (proba >= t).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1

def CVEvaluate(X_train, y_train, random_state=42):
    """
    5-fold 分層交叉驗證，回報 F1
    """
    features = [c for c in X_train.columns if c != "acct"]
    X = X_train[features].values
    y = y_train.to_numpy()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    f1s = []

    for tr_idx, va_idx in skf.split(X, y):
        clf = CatBoostClassifier(
            iterations=1000,
            learning_rate=0.05,
            depth=6,
            eval_metric='F1',
            class_weights=[1, 10],  # 根據比例調整
            random_seed=42,
            verbose=100
        )
        clf.fit(X[tr_idx], y[tr_idx])
        pred = clf.predict(X[va_idx])
        f1s.append(f1_score(y[va_idx], pred))

    print(f"(CV) 5-fold F1: {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
    return float(np.mean(f1s))

from sklearn.metrics import precision_recall_curve

def TuneBestThresholdCV(X_train, y_train, random_state=42):
    """
    5-fold CV：每折用 validation 機率曲線找最佳 F1 對應的 threshold；
    回傳各折 threshold 的「中位數」作為最終 threshold。
    """
    features = [c for c in X_train.columns if c != "acct"]
    X = X_train[features].values
    y = y_train.to_numpy()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    best_ts, fold_f1s = [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        # 動態計算類別權重
        pos = int(np.sum(y[tr_idx])); neg = int(len(tr_idx) - pos)
        w_pos = (neg / max(pos, 1)) if pos > 0 else 1.0

        clf = CatBoostClassifier(
            iterations=1000,
            learning_rate=0.05,
            depth=6,
            loss_function="Logloss",
            eval_metric="F1",
            class_weights=[1.0, w_pos],
            random_seed=random_state,
            verbose=False,
            thread_count=-1,
        )
        clf.fit(X[tr_idx], y[tr_idx])

        proba = clf.predict_proba(X[va_idx])[:, 1]
        p, r, th = precision_recall_curve(y[va_idx], proba)
        f1 = (2 * p * r) / (p + r + 1e-9)
        best_idx = int(np.nanargmax(f1))
        best_t = th[max(best_idx - 1, 0)] if best_idx == len(th) else th[best_idx]  # 與 sklearn定義對齊

        best_ts.append(float(best_t))
        fold_f1s.append(float(np.nanmax(f1)))

        print(f"Fold {fold}: best_t={best_t:.3f}, F1={np.nanmax(f1):.4f}")

    t_final = float(np.median(best_ts))
    print(f"(CV) 5-fold F1: {np.mean(fold_f1s):.4f} ± {np.std(fold_f1s):.4f}")
    print(f"(CV) best_threshold (median over folds): {t_final:.3f}")
    return t_final

def Modeling(X_train, y_train, X_test, best_threshold, random_state=42):
    features = [c for c in X_train.columns if c != "acct"]

    pos = int(np.sum(y_train))
    neg = int(len(y_train) - pos)
    w_pos = (neg / max(pos, 1)) if pos > 0 else 1.0

    clf = CatBoostClassifier(
        iterations=1000,
        learning_rate=0.05,
        depth=6,
        loss_function="Logloss",
        eval_metric="F1",
        class_weights=[1.0, w_pos],
        random_seed=random_state,
        verbose=False,
        thread_count=-1,
    )
    clf.fit(X_train[features].values, y_train)

    test_proba = clf.predict_proba(X_test[features].values)[:, 1]
    y_pred = (test_proba >= best_threshold).astype(int)
    print(f"(Finish) Modeling with CatBoost, threshold={best_threshold:.3f}")
    return y_pred

def OutputCSV(path, df_test, X_test, y_pred):
    """
    根據測試資料集及預測結果，產出預測結果之CSV，該CSV可直接上傳於TBrain    
    """
    df_pred = pd.DataFrame({
        'acct': X_test['acct'].values,
        'label': y_pred
    })
    
    df_out = df_test[['acct']].merge(df_pred, on='acct', how='left')
    df_out.to_csv(path, index=False)    
    
    print("(Finish) Output saved to {path}")

if __name__ == "__main__":
    dir_path = "/home/master_113/nq6131017/aicup"
    df_txn, df_alert, df_test = LoadCSV(dir_path)
    df_feat = PreProcessing(df_txn)
    X_train, X_test, y_train = TrainTestSplit(df_feat, df_alert, df_test)

    best_t = TuneBestThresholdCV(X_train, y_train, random_state=42)
    y_pred = Modeling(X_train, y_train, X_test, best_t, random_state=42)
    OutputCSV("result.csv", df_test, X_test, y_pred)
    