import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, roc_curve, auc


# TRAIN DATA
np.random.seed(42)
n = 500

train = pd.DataFrame({
    "id_client": range(1, n + 1),
    "age": np.random.randint(21, 65, n),
    "income": np.random.randint(8000, 60000, n),
    "credit_score": np.random.randint(0, 751, n),
    "loan_amount": np.random.randint(5000, 40000, n)
})

train["debt_ratio"] = train["loan_amount"] / train["income"]

approved = []
for i in range(n):
    score = train.loc[i, "credit_score"]
    debt = train.loc[i, "debt_ratio"]

    if score > 500 and debt < 0.4:
        decision = 1
    elif score > 400 and debt < 0.3:
        decision = 1
    elif score < 250 or debt > 0.6:
        decision = 0
    else:
        decision = np.random.choice([0, 1], p=[0.6, 0.4])

    approved.append(decision)

train["approved"] = approved
train = train.drop(columns=["debt_ratio"])


# ПІДГОТОВКА ДАНИХ
features = ["age", "income", "credit_score", "loan_amount"]

train[features] = train[features].astype(float)

X = train[features]
y = train["approved"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# нормалізація
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 3. МОДЕЛІ

# Нейронна мережа
nn = MLPClassifier(hidden_layer_sizes=(10,5), max_iter=1000)
nn.fit(X_train_scaled, y_train)
nn_pred = nn.predict(X_test_scaled)
nn_prob = nn.predict_proba(X_test_scaled)[:,1]

# Лінійна регресія
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
lr_prob = lr.predict(X_test_scaled)
lr_pred = (lr_prob > 0.5).astype(int)

# Дерево рішень
dt = DecisionTreeClassifier(max_depth=4)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
dt_prob = dt.predict_proba(X_test)[:,1]

# print("NN accuracy:", accuracy_score(y_test, nn_pred))
# print("LR accuracy:", accuracy_score(y_test, lr_pred))
# print("DT accuracy:", accuracy_score(y_test, dt_pred))

models = ["NN", "LR", "DT"]
accuracies = [
    accuracy_score(y_test, nn_pred),
    accuracy_score(y_test, lr_pred),
    accuracy_score(y_test, dt_pred)
]

plt.figure()

plt.bar(models, accuracies)
plt.xlabel("Моделі")
plt.ylabel("Accuracy")
plt.title("Порівняння точності моделей")
plt.ylim(0, 1)

# підпис значень над стовпцями
for i, v in enumerate(accuracies):
    plt.text(i, v + 0.01, f"{v:.2f}", ha='center')

plt.grid(axis='y')


# ROC-КРИВІ
fpr_nn, tpr_nn, _ = roc_curve(y_test, nn_prob)
fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_prob)
fpr_dt, tpr_dt, _ = roc_curve(y_test, dt_prob)

plt.figure()

plt.plot(fpr_nn, tpr_nn, label=f"NN (AUC={auc(fpr_nn,tpr_nn):.2f})")
plt.plot(fpr_lr, tpr_lr, label=f"LR (AUC={auc(fpr_lr,tpr_lr):.2f})")
plt.plot(fpr_dt, tpr_dt, label=f"DT (AUC={auc(fpr_dt,tpr_dt):.2f})")

plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC-криві моделей")
plt.legend()
plt.grid()

# TEST
test = pd.read_csv("Lab6.csv")
test[features] = test[features].astype(float)

X_real = test[features]
X_real_scaled = scaler.transform(X_real)


# ПРОГНОЗ
test["NN"] = nn.predict(X_real_scaled)
test["LR"] = (lr.predict(X_real_scaled) > 0.5).astype(int)
test["DT"] = dt.predict(X_real)

#test.to_csv("Lab6_result.csv", index=False)


# IF-THEN ВІЗУАЛІЗАЦІЯ
income_range = np.linspace(test["income"].min(), test["income"].max(), 50)

sample = X_real.iloc[0].copy().astype(float)

nn_out, lr_out, dt_out = [], [], []

for val in income_range:
    sample["income"] = val
    sample_df = pd.DataFrame([sample])

    nn_out.append(nn.predict(scaler.transform(sample_df))[0])
    lr_out.append(int(lr.predict(scaler.transform(sample_df))[0] > 0.5))
    dt_out.append(dt.predict(sample_df)[0])

plt.figure()
plt.plot(income_range, nn_out, label="NN")
plt.plot(income_range, lr_out, label="LR")
plt.plot(income_range, dt_out, label="DT")

plt.xlabel("Income")
plt.ylabel("Decision (0/1)")
plt.title("IF-THEN аналіз (вплив доходу)")
plt.legend()
plt.grid()
plt.show()