import streamlit as st
import pandas as pd

from io import BytesIO

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

#Page layout and title

st.set_page_config(
    page_title="Diabetes Detection System",
    page_icon="🩺",
    layout="centered"
)

# ============================================================
# Store all predictions during the current app session
# ============================================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []


# ============================================================
# Tajuk
# ============================================================

st.title("🩺 Diabetes Detection System")

st.write(
    "Enter the patient's information, select a machine "
    "learning model, and click Predict."
)

st.divider()


# ============================================================
#Loading dataset
# ============================================================

@st.cache_data
def load_data():

    df = pd.read_csv("diabetes.csv")

    return df


df = load_data()


# ============================================================
#Semua features yang ada masukkan di sini
# ============================================================

features = [
    "Pregnancies",
    "PlasmaGlucose",
    "DiastolicBloodPressure",
    "TricepsThickness",
    "SerumInsulin",
    "BMI",
    "DiabetesPedigree",
    "Age"
]

X = df[features]

y = df["Diabetic"]


# ============================================================
#train dan test split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ============================================================
#standar scalar
# ============================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)


# ============================================================
#models
# ============================================================

models = {

    "Decision Tree":
        DecisionTreeClassifier(
            random_state=42
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),

    "KNN":
        KNeighborsClassifier(
            n_neighbors=5
        ),

    "Logistic Regression":
        LogisticRegression(
            random_state=42,
            max_iter=1000
        )
}


# ============================================================
# train model KNN dan LR guna data berskala,DT dan RF guna data asal
# ============================================================

for name, model in models.items():

    if name in [
        "KNN",
        "Logistic Regression"
    ]:

        model.fit(
            X_train_scaled,
            y_train
        )

    else:

        model.fit(
            X_train,
            y_train
        )


# ============================================================
# Pilih model
# ============================================================

st.subheader("🤖 Select Machine Learning Model")

selected_model_name = st.selectbox(
    "Choose a model:",
    [
        "Decision Tree",
        "Random Forest",
        "KNN",
        "Logistic Regression"
    ]
)

selected_model = models[selected_model_name]


st.divider()


# ============================================================
# Info pesakit
# ============================================================

st.subheader("👤 Patient Information")

st.write(
    "Enter the patient's information below:"
)


col1, col2 = st.columns(2)


# ============================================================
# Col1
# ============================================================

with col1:

    pregnancies = st.number_input(
        "Pregnancies",
        min_value=0,
        max_value=20,
        value=2,
        step=1
    )


    plasma_glucose = st.number_input(
        "Plasma Glucose",
        min_value=0.0,
        max_value=300.0,
        value=140.0,
        step=1.0
    )


    diastolic_bp = st.number_input(
        "Diastolic Blood Pressure",
        min_value=0.0,
        max_value=200.0,
        value=80.0,
        step=1.0
    )


    triceps_thickness = st.number_input(
        "Triceps Thickness",
        min_value=0.0,
        max_value=100.0,
        value=30.0,
        step=1.0
    )


# ============================================================
# Col2
# ============================================================

with col2:

    serum_insulin = st.number_input(
        "Serum Insulin",
        min_value=0.0,
        max_value=1000.0,
        value=100.0,
        step=1.0
    )


    bmi = st.number_input(
        "BMI",
        min_value=0.0,
        max_value=100.0,
        value=32.5,
        step=0.1
    )


    diabetes_pedigree = st.number_input(
        "Diabetes Pedigree",
        min_value=0.0,
        max_value=3.0,
        value=0.5,
        step=0.01
    )


    age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=45,
        step=1
    )


# ============================================================
# DF pesakit baru
# ============================================================

new_patient = pd.DataFrame({

    "Pregnancies": [pregnancies],

    "PlasmaGlucose": [plasma_glucose],

    "DiastolicBloodPressure": [diastolic_bp],

    "TricepsThickness": [triceps_thickness],

    "SerumInsulin": [serum_insulin],

    "BMI": [bmi],

    "DiabetesPedigree": [diabetes_pedigree],

    "Age": [age]

})


# ============================================================
# butang predict
# ============================================================

st.divider()

predict_button = st.button(
    "🔍 Predict Diabetes",
    type="primary",
    use_container_width=True
)


# ============================================================
# prediction
# ============================================================

if predict_button:

    # --------------------------------------------------------
    # KNN dan LR
    # --------------------------------------------------------

    if selected_model_name in [
        "KNN",
        "Logistic Regression"
    ]:

        new_patient_scaled = scaler.transform(
            new_patient
        )

        prediction = selected_model.predict(
            new_patient_scaled
        )

        probability = selected_model.predict_proba(
            new_patient_scaled
        )


    # --------------------------------------------------------
    # DT AND FR
    # --------------------------------------------------------

    else:

        prediction = selected_model.predict(
            new_patient
        )

        probability = selected_model.predict_proba(
            new_patient
        )


    # ========================================================
    # Tukar status ke label
    # ========================================================

    if prediction[0] == 1:

        status = "Diabetic"

    else:

        status = "Non-Diabetic"


    # ========================================================
    # kira proba
    # ========================================================

    predicted_probability = (
        probability[0][prediction[0]] * 100
    )


    # ========================================================
    # output result
    # ========================================================

    st.divider()

    st.subheader("📊 Prediction Result")


    st.write(
        f"**Selected Model:** {selected_model_name}"
    )


    if status == "Diabetic":

        st.error(
            "Prediction: Diabetic"
        )

    else:

        st.success(
            "Prediction: Non-Diabetic"
        )


    st.metric(
        "Prediction Probability",
        f"{predicted_probability:.2f}%"
    )


    st.progress(
        int(predicted_probability)
    )


    # ========================================================
    # save prediction
    # ========================================================

    patient_number = (
        len(st.session_state.prediction_history) + 1
    )


    result = {

        "Patient":
            patient_number,

        "Pregnancies":
            pregnancies,

        "PlasmaGlucose":
            plasma_glucose,

        "DiastolicBloodPressure":
            diastolic_bp,

        "TricepsThickness":
            triceps_thickness,

        "SerumInsulin":
            serum_insulin,

        "BMI":
            bmi,

        "DiabetesPedigree":
            diabetes_pedigree,

        "Age":
            age,

        "Model":
            selected_model_name,

        "Prediction":
            status,

        "Probability":
            predicted_probability

    }


    st.session_state.prediction_history.append(
        result
    )


    # ========================================================
    # sejarah prediction 
    # ========================================================

    from io import BytesIO

st.subheader("📋 Prediction History")

history_df = pd.DataFrame(
    st.session_state.prediction_history
)

st.dataframe(
    history_df,
    use_container_width=True
)


# ========================================================
# Export Excel
# ========================================================

excel_buffer = BytesIO()

with pd.ExcelWriter(
    excel_buffer,
    engine="openpyxl"
) as writer:

    if not history_df.empty:
        history_df.to_excel(
            writer,
            sheet_name="Prediction History",
            index=False
        )
    else:
        pd.DataFrame({
            "Message": ["No prediction history available."]
        }).to_excel(
            writer,
            sheet_name="Prediction History",
            index=False
        )

excel_buffer.seek(0)

st.download_button(
    label="📥 Download Prediction History",
    data=excel_buffer,
    file_name="diabetes_prediction_history.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)