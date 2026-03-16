import redis
import pickle
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

iris = load_iris()
X, y = iris.data, iris.target

# Light
model_light = LogisticRegression(max_iter=200)
model_light.fit(X, y)

# Heavy
model_heavy = RandomForestClassifier(n_estimators=50)
model_heavy.fit(X, y)

# Redis
r = redis.Redis(host='127.0.0.1', port=6379)

r.set('iris_light', pickle.dumps(model_light))
r.set('iris_heavy', pickle.dumps(model_heavy))

print("Iris models trained and stored in Redis!")