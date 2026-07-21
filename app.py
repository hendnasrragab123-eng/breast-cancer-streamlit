import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Breast Cancer Diagnostic App", layout="wide")
st.title("🎗️ Breast Cancer Diagnostic App")
st.write("تطبيق تفاعلي للتنبؤ بنوع الورم (حميد / خبيث) باستخدام نموذج Random Forest.")

@st.cache_data
def load_data():
    df = pd.read_csv("breast-cancer 1.csv")
    if 'id' in df.columns:
        df = df.drop(columns=['id'])
    df['target'] = df['diagnosis'].map({'M': 1, 'B': 0})
    df = df.drop(columns=['diagnosis'])
    return df

df = load_data()

st.sidebar.header("⚙️ إعدادات النموذج")

if st.sidebar.checkbox("عرض البيانات الخام"):
    st.subheader("📋 معاينة البيانات")
    st.dataframe(df.head())

X = df.drop(columns=['target'])
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

n_estimators = st.sidebar.slider("عدد الأشجار (n_estimators)", 10, 200, 100, step=10)
max_depth = st.sidebar.slider("العمق الأقصى للأشجار (max_depth)", 1, 20, 5)

model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

st.success(f"🎯 دقة النموذج (Model Accuracy): **{acc * 100:.2f}%**")

st.markdown("---")
st.subheader("🔮 إدخال البيانات للتنبؤ")

col1, col2, col3 = st.columns(3)

with col1:
    mean_radius = st.number_input("Radius Mean", float(df['radius_mean'].min()), float(df['radius_mean'].max()), float(df['radius_mean'].mean()))
    mean_texture = st.number_input("Texture Mean", float(df['texture_mean'].min()), float(df['texture_mean'].max()), float(df['texture_mean'].mean()))

with col2:
    mean_perimeter = st.number_input("Perimeter Mean", float(df['perimeter_mean'].min()), float(df['perimeter_mean'].max()), float(df['perimeter_mean'].mean()))
    mean_area = st.number_input("Area Mean", float(df['area_mean'].min()), float(df['area_mean'].max()), float(df['area_mean'].mean()))

with col3:
    mean_smoothness = st.number_input("Smoothness Mean", float(df['smoothness_mean'].min()), float(df['smoothness_mean'].max()), float(df['smoothness_mean'].mean()))

input_data = X.mean().to_dict()
input_data['radius_mean'] = mean_radius
input_data['texture_mean'] = mean_texture
input_data['perimeter_mean'] = mean_perimeter
input_data['area_mean'] = mean_area
input_data['smoothness_mean'] = mean_smoothness

input_df = pd.DataFrame([input_data])

if st.button("توقع النتيجة"):
    prediction = model.predict(input_df)[0]
    if prediction == 1:
        st.error("⚠️ النتيجة المتوقعة: **Malignant (خبيث)**")
    else:
        st.success("✅ النتيجة المتوقعة: **Benign (حميد)**")

st.markdown("---")
st.subheader("📊 Confusion Matrix")
fig, ax = plt.subplots(figsize=(5, 3))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Benign (0)', 'Malignant (1)'], 
            yticklabels=['Benign (0)', 'Malignant (1)'])
plt.ylabel('الحقيقي')
plt.xlabel('المتوقع')
st.pyplot(fig)