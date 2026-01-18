import streamlit as st
import pandas as pd
import sqlite3
import os
from datetime import datetime, timedelta
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier

# --- 1. ADVANCED UI STYLING (Sidebar Focus) ---
st.set_page_config(page_title="AI Project Guardian", layout="wide")

st.markdown("""
    <style>
    /* Main Background */
    .stApp { 
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); 
        color: white; 
    }
    
    /* Sidebar Styling - Glassmorphism */
    [data-testid="stSidebar"] {
        background: rgba(255, 255, 255, 0.05) !important;
        backdrop-filter: blur(15px);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Sidebar Text & Titles */
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] label {
        color: #00dbde !important;
        font-weight: bold;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* Input Fields in Sidebar */
    [data-testid="stSidebar"] .stTextInput input, [data-testid="stSidebar"] .stSelectbox div {
        background-color: rgba(255, 255, 255, 0.1) !important;
        color: white !important;
        border-radius: 8px !important;
        border: 1px solid rgba(0, 219, 222, 0.3) !important;
    }

    /* Metrics & Cards Styling */
    .stMetric { 
        background: rgba(255, 255, 255, 0.07); 
        backdrop-filter: blur(10px); 
        border-radius: 15px; 
        padding: 20px; 
        border-left: 5px solid #fc00ff;
    }

    /* Professional Button */
    .stButton>button { 
        background: linear-gradient(45deg, #00dbde, #fc00ff); 
        color: white; 
        border: none; 
        border-radius: 10px; 
        width: 100%; 
        font-weight: bold;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    
    h1, h2, h3, p { color: white !important; }
    </style>
    """, unsafe_allow_html=True)

# --- 2. DATABASE & AI ENGINE (Same Logic) ---
def init_db():
    conn = sqlite3.connect('enterprise_final.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS tasks 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, plot_name TEXT, 
                  emp_email TEXT, status TEXT, deadline TEXT, complexity INTEGER,
                  assignment_date TEXT, submission_time TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS users 
                 (email TEXT PRIMARY KEY, is_locked INTEGER, score REAL, streak INTEGER DEFAULT 0)''')
    conn.commit()
    conn.close()

init_db()

@st.cache_resource
def train_ai():
    X = np.array([[2, 10, 100], [9, 2, 40], [5, 5, 80], [8, 3, 90], [3, 1, 40], [7, 7, 70]])
    y = np.array([1, 0, 1, 0, 0, 1])
    mlp = MLPClassifier(hidden_layer_sizes=(10,5), max_iter=2000, random_state=42).fit(X, y)
    rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)
    return mlp, rf

mlp, rf = train_ai()

# --- 3. UPDATED SIDEBAR ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2103/2103633.png", width=80)
st.sidebar.markdown("## 🛡️ Secure Access")
user_role = st.sidebar.selectbox("Access Level", ["Select", "Project Manager", "Employee"])
entered_pass = st.sidebar.text_input("Master Key", type="password")

PM_PASS, EMP_PASS = "admin123", "emp123"

# --- MAIN LOGIC ---
if (entered_pass == PM_PASS and user_role == "Project Manager") or (entered_pass == EMP_PASS and user_role == "Employee"):
    
    if user_role == "Project Manager":
        st.title("🏗️ PM Intel Command")
        tab1, tab2 = st.tabs(["🚀 New Deployment", "📊 Global Intelligence"])
        
        with tab1:
            with st.form("task_form", clear_on_submit=True):
                st.subheader("Assign Strategic Task")
                col_a, col_b = st.columns(2)
                p_name = col_a.text_input("Plot ID")
                e_email = col_b.text_input("Staff Email")
                comp = st.slider("Complexity Level", 1, 10, 5)
                days = st.number_input("Timeline (Days)", 1, 30, 5)
                
                if st.form_submit_button("Execute & Predict"):
                    if not p_name or not e_email:
                        st.error("Validation Error: Fields cannot be empty.")
                    else:
                        nn_p = mlp.predict_proba([[comp, days, 80]])[0][1]
                        rf_p = rf.predict_proba([[comp, days, 80]])[0][1]
                        
                        st.markdown("### ⚖️ AI Model Comparison")
                        c1, c2 = st.columns(2)
                        c1.metric("Deep Learning (MLP)", f"{nn_p*100:.1f}%")
                        c2.metric("Ensemble Logic (RF)", f"{rf_p*100:.1f}%")
                        
                        conn = sqlite3.connect('enterprise_final.db')
                        assign_dt = datetime.now().strftime("%Y-%m-%d")
                        deadline = (datetime.now() + timedelta(days=days)).strftime("%Y-%m-%d")
                        conn.execute("INSERT INTO tasks (plot_name, emp_email, status, deadline, complexity, assignment_date) VALUES (?,?,?,?,?,?)",
                                     (p_name, e_email, "Pending", deadline, comp, assign_dt))
                        conn.commit()
                        conn.close()
                        st.success(f"Task '{p_name}' successfully deployed to {e_email}")

        with tab2:
            st.subheader("Global Operations Log")
            conn = sqlite3.connect('enterprise_final.db')
            query = "SELECT t.emp_email, t.plot_name, u.streak, t.assignment_date, t.submission_time, t.status FROM tasks t LEFT JOIN users u ON t.emp_email = u.email"
            df = pd.read_sql_query(query, conn)
            st.dataframe(df, use_container_width=True)

    else:
        st.title("👷 Staff Terminal")
        emp_mail = st.sidebar.text_input("Confirm Identity (Email)")
        if emp_mail:
            conn = sqlite3.connect('enterprise_final.db')
            u_data = conn.execute("SELECT score, streak FROM users WHERE email=?", (emp_mail,)).fetchone()
            u_score, u_streak = (u_data[0], u_data[1]) if u_data else (100.0, 0)
            
            c1, c2, c3 = st.columns(3)
            c1.metric("Efficiency", f"{u_score:.1f}%")
            c2.metric("Hot Streak", f"🔥 {u_streak}")
            c3.metric("Rank", "Elite" if u_score > 80 else "Standard")

            tasks = pd.read_sql_query(f"SELECT * FROM tasks WHERE emp_email='{emp_mail}' AND status='Pending'", conn)
            for _, row in tasks.iterrows():
                with st.expander(f"📍 Location: {row['plot_name']}"):
                    st.write(f"Assigned: {row['assignment_date']}")
                    if st.button("Confirm Completion", key=row['id']):
                        now = datetime.now().strftime("%Y-%m-%d %H:%M")
                        conn.execute("UPDATE tasks SET status='Completed', submission_time=? WHERE id=?", (now, row['id']))
                        conn.execute("INSERT OR REPLACE INTO users (email, is_locked, score, streak) VALUES (?,?,?,?)", 
                                     (emp_mail, 0, min(100, u_score+5), u_streak+1))
                        conn.commit()
                        st.balloons()
                        st.rerun()
            conn.close()
else:
    st.info("👋 System Locked. Please authenticate via sidebar.")