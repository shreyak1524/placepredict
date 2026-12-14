import hashlib
import json
import pandas as pd
import plotly.express as px
import streamlit as st
from utils.analytics import NAVY, TEAL, chart, require
from utils.prediction import load_model
from utils.preprocessing import METRICS, MODEL

require(MODEL, METRICS)
m = json.loads(METRICS.read_text())
model = load_model()
st.title("Model insights")
if m["model_sha256"] != hashlib.sha256(MODEL.read_bytes()).hexdigest():
    st.error("These metrics belong to a different model file. Run: python scripts/evaluate.py")
    st.stop()

st.markdown("""**Algorithm: Logistic Regression.** It adds up the nine features, each multiplied by a learned
weight, plus an intercept. The sigmoid function turns that total into a probability between 0 and 1, and
0.5 or higher for class 1 means Placed.

**Why StandardScaler.** The features use different ranges (0 to 4 internships, 0 to 100 skill scores).
Scaling puts them on a comparable footing, which helps the solver and regularisation treat them evenly.
It is stored inside the saved pipeline, so inputs are scaled once.

**Workflow.** Clean the spreadsheet, fill blanks with medians, drop exact duplicates, engineer four scores,
split 80/20 (random state 42), fit the scaler and classifier, save with Joblib. A prediction applies the same
score formulas and passes nine features to the saved pipeline.""")

st.subheader(f"Held-out test results ({m['test_size']} students)")
for box, key in zip(st.columns(4), ["Accuracy", "Precision", "Recall", "F1-score"]):
    box.metric(key, f"{m['test'][key]:.1%}", border=True)
st.caption(f"Precision, recall and F1 refer to the Placed class. Always guessing the most common outcome "
           f"in this test set would score {m['baseline_accuracy']:.1%}. With so few students, one "
           f"prediction changes accuracy by about {1 / m['test_size']:.0%}.")

a, b = st.columns(2)
with a:
    names = ["Not Placed", "Placed"]
    chart(px.imshow(m["confusion_matrix"], x=names, y=names, text_auto=True,
                    color_continuous_scale=["#EEF4F7", TEAL], title="Confusion matrix",
                    labels=dict(x="Predicted", y="Actual", color="Students"))
          .update_coloraxes(showscale=False))
with b:
    folds = pd.DataFrame({"Fold": [f"Fold {i}" for i in range(1, 6)], "Accuracy": m["cv_scores"]})
    chart(px.bar(folds, x="Fold", y="Accuracy", range_y=[0, 1.1], text_auto=".0%",
                 color_discrete_sequence=[NAVY], title=f"5-fold cross-validation (mean {m['cv_mean']:.1%})")
          .update_layout(yaxis_tickformat=".0%"))

r = m["repeat_check"]
st.warning(f"**Repeated students affect these scores.** {r['test_rows_with_twin']} of the {m['test_size']} test "
           f"rows belong to a student who also appears in the training data. In an extra check that keeps each "
           f"student in a single fold, mean cross-validation accuracy is {r['grouped_cv_mean']:.1%}. This check "
           f"is not part of the original method and does not change the saved model.")

coef = pd.DataFrame({"Feature": [f.replace("_", " ") for f in model.feature_names_in_],
                     "Coefficient": model[-1].coef_[0]}).sort_values("Coefficient")
coef["Direction"] = ["Towards Placed" if c > 0 else "Towards Not Placed" for c in coef.Coefficient]
chart(px.bar(coef, x="Coefficient", y="Feature", color="Direction", orientation="h",
             color_discrete_map={"Towards Placed": TEAL, "Towards Not Placed": "#A9B7C6"},
             title="Coefficients of the saved model (standardised features)")
      .update_yaxes(categoryorder="array", categoryarray=coef.Feature), 400)
st.caption("Coefficients describe how this model weighs its inputs. They are not evidence of cause.")
