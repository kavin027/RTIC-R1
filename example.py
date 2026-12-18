"""Runnable example with artificial coordinates. No model download."""
from rtic import RTIC

registry = {
    "delivery_dispute": [[1,0,0],[0,1,0],[0,0,1],[1,0,1]],
    "order_delay": [[-1,0,0],[0,-1,0],[0,0,-1]]
}
model = RTIC(registry)
query = [1,2,3]
decision = model.classify(query)
print(decision)
print("Winner, certified against fixed-pair completion, margin:", model.certificate(query))
for method, scores in model.compare(query).items():
    print(method, min(scores, key=scores.get))
model.add("new_intent", [query])
assert model.classify(query).label == "new_intent"
print("After registration:", model.classify(query).label)
