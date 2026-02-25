import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
import joblib

# Load dataset
df = pd.read_csv("data/Drone_Delivery.csv")

# Drop nulls
df = df.dropna()

# Features & Target
X = df[[
    "drone_type",
    "distance_km",
    "payload_kg",
    "drone_speed",
    "weather_condition",
    "battery_efficiency"
]]
y = df["ETA_actual"]

# Preprocessing
categorical = ["drone_type", "weather_condition"]
numerical = ["distance_km", "payload_kg", "drone_speed", "battery_efficiency"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
    ]
)

# Model
model = XGBRegressor(n_estimators=200, learning_rate=0.05)

pipeline = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("model", model)
])

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline.fit(X_train, y_train)

# Evaluation
preds = pipeline.predict(X_test)
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))

print("MAE:", mae)
print("RMSE:", rmse)

# Save model
joblib.dump(pipeline, "models/eta_model.pkl")
import joblib
import pandas as pd

model = joblib.load("models/eta_model.pkl")

def predict_eta(input_data: dict):
    df = pd.DataFrame([input_data])
    prediction = model.predict(df)
    return float(prediction[0])
from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Train
model.train(
    data="data/drone_dataset.yaml",
    epochs=50,
    imgsz=640,
    batch=16
)

# Save model
model.export(format="pt")
from ultralytics import YOLO
import cv2

model = YOLO("models/best.pt")

def detect_drone(image_path):
    results = model(image_path)
    result = results[0]

    detections = []

    for box in result.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls]

        detections.append({
            "class": label,
            "confidence": conf
        })

    return detections
import boto3
import os

s3 = boto3.client(
    "s3",
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY"),
    aws_secret_access_key=os.getenv("AWS_SECRET_KEY"),
    region_name="ap-south-1"
)

def upload_file(file_path, bucket, key):
    s3.upload_file(file_path, bucket, key)
    return f"https://{bucket}.s3.amazonaws.com/{key}"
import psycopg2
import os

def get_connection():
    return psycopg2.connect(
        host=os.getenv("RDS_HOST"),
        database=os.getenv("RDS_DB"),
        user=os.getenv("RDS_USER"),
        password=os.getenv("RDS_PASSWORD")
    )

def fetch_query(query):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(query)
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows
def route_query(user_input: str):
    user_input = user_input.lower()

    if "report" in user_input:
        return "report_agent"
    elif "email" in user_input:
        return "email_agent"
    else:
        return "data_agent"
    from aws.rds_utils import fetch_query

def handle_query(user_input):
    query = "SELECT * FROM deliveries LIMIT 5;"
    results = fetch_query(query)
    return str(results)
from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet
import datetime

def generate_report(data):
    filename = f"reports/report_{datetime.datetime.now().timestamp()}.pdf"
    doc = SimpleDocTemplate(filename)
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph("Drone Delivery Report", styles["Heading1"]))
    elements.append(Paragraph(str(data), styles["Normal"]))

    doc.build(elements)
    return filename
import streamlit as st

st.set_page_config(page_title="Aero AI", layout="wide")

st.title("Aero AI - Drone Delivery System")

st.write("Select a page from the sidebar.")
import streamlit as st
from eta_prediction.predict_eta import predict_eta

st.title("Drone ETA Prediction")

distance = st.number_input("Distance (km)")
payload = st.number_input("Payload (kg)")
speed = st.number_input("Drone Speed")
battery = st.number_input("Battery Efficiency")
drone_type = st.selectbox("Drone Type", ["multi-rotor", "fixed-wing"])
weather = st.selectbox("Weather", ["clear", "rain", "windy"])

if st.button("Predict ETA"):
    input_data = {
        "drone_type": drone_type,
        "distance_km": distance,
        "payload_kg": payload,
        "drone_speed": speed,
        "weather_condition": weather,
        "battery_efficiency": battery
    }

    eta = predict_eta(input_data)
    st.success(f"Predicted ETA: {eta:.2f} minutes")
import streamlit as st
from drone_detection.detect import detect_drone
import tempfile

st.title("Drone Detection")

uploaded_file = st.file_uploader("Upload Drone Image")

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(uploaded_file.read())
        results = detect_drone(tmp.name)

    st.write("Detections:")
    st.json(results)
import streamlit as st
from chatbot.router import route_query
from chatbot.data_agent import handle_query

st.title("Aero AI Chatbot")

user_input = st.text_input("Ask a question")

if st.button("Send"):
    agent = route_query(user_input)

    if agent == "data_agent":
        response = handle_query(user_input)
    else:
        response = "Agent not fully implemented yet."

    st.write(response)
from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.schema import HumanMessage
from aws.rds_utils import fetch_query
import os

llm = ChatOpenAI(
    temperature=0,
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

schema_description = """
Table: deliveries
Columns:
- order_id
- drone_id
- drone_type
- distance_km
- payload_kg
- weather_condition
- battery_efficiency
- ETA_actual
- ETA_predicted
- status
"""

prompt_template = PromptTemplate(
    input_variables=["schema", "question"],
    template="""
You are a PostgreSQL expert.

{schema}

Convert this natural language question into SQL query.
Only output SQL.

Question: {question}
"""
)

def generate_sql(question):
    prompt = prompt_template.format(schema=schema_description, question=question)
    response = llm([HumanMessage(content=prompt)])
    return response.content.strip()

def execute_nl_query(question):
    sql_query = generate_sql(question)
    results = fetch_query(sql_query)
    return {
        "sql": sql_query,
        "results": results
    }
