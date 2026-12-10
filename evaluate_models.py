import sys, os, time, json, tarfile, subprocess, urllib.request, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedShuffleSplit, GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from transformers.CombinedAtributesAdder import CombinedAttributesAdder

D = os.path.join(ROOT, "datasets", "housing"); os.makedirs(D, exist_ok=True)
if not os.path.exists(f"{D}/housing.csv"):
    URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.tgz"
    try:
        urllib.request.urlretrieve(URL, f"{D}/h.tgz")
    except Exception:  # e.g. missing SSL certs on macOS python.org builds
        subprocess.run(["curl", "-sSL", "-o", f"{D}/h.tgz", URL], check=True)
    tarfile.open(f"{D}/h.tgz").extractall(D, filter="tar")
housing = pd.read_csv(f"{D}/housing.csv")

housing["income_cat"] = pd.cut(housing["median_income"], bins=[0.,1.5,3.,4.5,6.,np.inf], labels=[1,2,3,4,5])
tr_i, te_i = next(StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(housing, housing["income_cat"]))
train, test = housing.loc[tr_i].drop("income_cat", axis=1), housing.loc[te_i].drop("income_cat", axis=1)
X, y = train.drop("median_house_value", axis=1), train["median_house_value"]
Xt, yt = test.drop("median_house_value", axis=1), test["median_house_value"]
num = list(X.drop("ocean_proximity", axis=1))
num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("attribs_adder", CombinedAttributesAdder()), ("std_scaler", StandardScaler())])
prep = ColumnTransformer([("num", num_pipe, num), ("cat", OneHotEncoder(), ["ocean_proximity"])])
Xp = prep.fit_transform(X); Xtp = prep.transform(Xt)
print("train", Xp.shape, "test", Xtp.shape, flush=True)

def report(name, model, fit=True, best=None, t=None):
    p = model.predict(Xtp)
    rmse = float(np.sqrt(mean_squared_error(yt, p)))
    se = (p - yt) ** 2
    ci = np.sqrt(stats.t.interval(0.95, len(se)-1, loc=se.mean(), scale=stats.sem(se)))
    cv = np.sqrt(-cross_val_score(model, Xp, y, scoring="neg_mean_squared_error", cv=10, n_jobs=-1)) if fit else None
    r = dict(model=name, train_rmse=float(np.sqrt(mean_squared_error(y, model.predict(Xp)))),
             cv_rmse_mean=None if cv is None else float(cv.mean()), cv_rmse_std=None if cv is None else float(cv.std()),
             test_rmse=rmse, test_mae=float(mean_absolute_error(yt, p)), test_r2=float(r2_score(yt, p)),
             ci_low=float(ci[0]), ci_high=float(ci[1]), fit_seconds=t, best_params=best)
    print(json.dumps(r), flush=True); return r

res = []
def run(name, est, search=None):
    t = time.time()
    if search is None:
        est.fit(Xp, y); m, best = est, None
    else:
        est.fit(Xp, y); m, best = est.best_estimator_, est.best_params_
    t = time.time() - t
    res.append(report(name, m, best=best, t=t))

run("Linear Regression", LinearRegression())
run("Decision Tree", DecisionTreeRegressor(random_state=42))
run("Random Forest (GridSearch)", GridSearchCV(RandomForestRegressor(random_state=42), [
    {'n_estimators':[3,10,30],'max_features':[2,4,6,8]},
    {'bootstrap':[False],'n_estimators':[3,10],'max_features':[2,3,4]}], cv=5, scoring='neg_mean_squared_error', n_jobs=-1), search=True)
run("SVR (RandomizedSearch)", RandomizedSearchCV(SVR(), [
    {'kernel':['linear'],'C':[10,100,1000]},
    {'kernel':['rbf'],'C':[1,10,100],'gamma':[0.01,0.001]}], cv=5, scoring='neg_mean_squared_error', random_state=42, n_jobs=-1), search=True)

import joblib
try:
    rf = joblib.load(os.path.join(ROOT, "random_forest_model.joblib"))
    p = rf.predict(Xtp); print("saved RF joblib test rmse:", float(np.sqrt(mean_squared_error(yt, p))), rf.get_params()['n_estimators'], rf.get_params()['max_features'])
except Exception as e: print("joblib err", e)
json.dump(res, open(os.path.join(ROOT, "results.json"),"w"), indent=1)
