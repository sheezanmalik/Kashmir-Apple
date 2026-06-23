import streamlit as str_loader
import pandas as pd
import numpy as np
import os
import pickle
import sqlite3
import datetime
import json

# Set up presentation layout
str_loader.set_page_config(
    page_title="Smart Kashmir Apple Price Prediction & Market Intelligence System", 
    page_icon="🍏", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS Injector for modern corporate styling & Glassmorphic variables
str_loader.markdown("""
    <style>
        :root {
            --primary-dark: #1B5E20;
            --apple-red: #D32F2F;
            --light-bg: #E8F5E9;
            --white: #FFFFFF;
            --dark-gray: #263238;
        }
        
        /* Main page canvas adjustments */
        .block-container {
            padding-top: 1.5rem !important;
            padding-bottom: 2rem !important;
        }
        
        /* Premium Dashboard Card styling */
        .glass-card {
            background: rgba(38, 50, 56, 0.95);
            color: #FFFFFF !important;
            border: 1px solid rgba(255, 255, 255, 0.) !important;
            border-radius: 16px !important;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.02) !important;
            padding: 1.5rem !important;
            margin-bottom: 1rem;
            transition: all 0.3s ease;
        }
        
        .glass-card h5, .glass-card h4 {
            color: #FFFFFF !important;
        }
        
        /* KPI Metrics Cards styling with gradients */
        .kpi-gradient {
            background: linear-gradient(135deg, #1B5E20 0%, #4CAF50 100%);
            color: white !important;
            border-radius: 16px;
            padding: 1.5rem;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        }
        .kpi-gradient-red {
            background: linear-gradient(135deg, #D32F2F 0%, #FF5252 100%);
            color: white !important;
            border-radius: 16px;
            padding: 1.5rem;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        }
        .kpi-gradient-dark {
            background: linear-gradient(135deg, #263238 0%, #455A64 100%);
            color: white !important;
            border-radius: 16px;
            padding: 1.5rem;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        }
        
        /* Custom sidebar menu items spacing */
        .css-17o0zha .css-1v3no71 {
            padding: 10px !important;
        }
    </style>
    
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.2/css/all.min.css">
""", unsafe_allow_html=True)

# Database Setup
DB_PATH = "database/market_history.db"
os.makedirs("database", exist_ok=True)

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS market_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_date TEXT,
            district TEXT,
            variety TEXT,
            current_rate REAL,
            predicted_rate REAL,
            quantity_peti INTEGER,
            calculated_revenue REAL
        )
    ''')
    conn.commit()
    conn.close()

def save_prediction(district, variety, current_rate, predicted_rate, peti_count, revenue):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO market_predictions (prediction_date, district, variety, current_rate, predicted_rate, quantity_peti, calculated_revenue)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), district, variety, current_rate, predicted_rate, peti_count, revenue))
    conn.commit()
    conn.close()

init_db()
CSV_PATH = "dataset.csv"

# Graceful dataset safety checking configuration
if not os.path.exists(CSV_PATH) or not os.path.exists("models/random_forest_model.pkl"):
    str_loader.error("Core engine components missing. Please run 'python model.py' to generate artifacts first.")
    str_loader.stop()

# Load runtime engine memory logs
df = pd.read_csv(CSV_PATH)
with open("models/features.pkl", "rb") as f:
    saved_features = pickle.load(f)
with open("models/random_forest_model.pkl", "rb") as f:
    loaded_rf_model = pickle.load(f)

# --- SIDEBAR INTERFACE ---
# --- SIDEBAR INTERFACE ---
str_loader.sidebar.markdown("""
    <div style='text-align: center; padding: 20px 10px; background: rgba(255,255,255,0.03); border-radius: 12px; margin-bottom: 15px;'>
        <div style='font-size: 4rem; color: #E53935; line-height: 1; margin-bottom: 12px; filter: drop-shadow(0px 4px 8px rgba(229,57,53,0.3));'>
            <i class='fa-solid fa-apple-whole'></i>
        </div>
        <h3 style='background: linear-gradient(135deg, #FFD54F 0%, #FF8F00 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 800; margin: 5px 0 2px 0; font-size: 1.45rem; text-transform: uppercase; letter-spacing: 0.5px;'>
            Kashmir Apple 
        </h3>
        <p style='color: #B0BEC5; font-size: 0.85rem; margin-bottom: 0px; font-weight: 500; letter-spacing: 0.5px;'>Market Intelligence Hub</p>
    </div>
    <hr style='border-color: rgba(255,255,255,0.15); margin-top: 5px; margin-bottom: 20px;'/>
""", unsafe_allow_html=True)

app_mode = str_loader.sidebar.radio(
    "Navigation Menu", 
    ["📊 Executive Dashboard", "🔮 Price Predictor Engine", "💰 Revenue Matrix Calculator", "📈 Trend Analytics", "💡 Market Insights"]
)

# Global variables across dashboard layouts
highest_district = df.groupby('District')['Current Rate per Kg'].mean().idxmax()
highest_val = df.groupby('District')['Current Rate per Kg'].mean().max()
lowest_district = df.groupby('District')['Current Rate per Kg'].mean().idxmin()
lowest_val = df.groupby('District')['Current Rate per Kg'].mean().min()
best_variety = df.groupby('Apple Variety')['Current Rate per Kg'].mean().idxmax()

# 1. EXECUTIVE DASHBOARD MODULE
if app_mode == "📊 Executive Dashboard":
    str_loader.markdown("""
        <div style='background-color: white; padding: 20px; border-radius: 12px; margin-bottom: 25px; border-left: 5px solid #1B5E20; box-shadow: 0 2px 4px rgba(0,0,0,0.02);'>
            <h2 style='margin: 0; font-weight: 700; color: #263238;'>Smart Kashmir Apple Dashboard</h2>
            <p style='margin: 5px 0 0 0; color: #546E7A; font-size: 0.95rem;'>Commercial Machine Learning Platform for Price Predictions, Revenue Valuation, and Horticulture Analysis.</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Structural KPI Cards Block Layout
    kpi_col1, kpi_col2, kpi_col3, kpi_col4 = str_loader.columns(4)
    with kpi_col1:
        str_loader.markdown(f"""
            <div class='kpi-gradient'>
                <div style='font-size: 0.85rem; text-uppercase; opacity: 0.8; font-weight: 600;'>TOTAL MONITORED LOGS</div>
                <div style='font-size: 1.8rem; font-weight: 700; margin: 5px 0;'>{len(df):,}</div>
                <div style='font-size: 0.75rem; opacity: 0.9;'><i class='fa-solid fa-database'></i> Database CSV Records</div>
            </div>
        """, unsafe_allow_html=True)
    with kpi_col2:
        str_loader.markdown(f"""
            <div class='kpi-gradient-red'>
                <div style='font-size: 0.85rem; text-uppercase; opacity: 0.8; font-weight: 600;'>AVG MARKET PRICE</div>
                <div style='font-size: 1.8rem; font-weight: 700; margin: 5px 0;'>₹ {df['Current Rate per Kg'].mean():.2f}</div>
                <div style='font-size: 0.75rem; opacity: 0.9;'><i class='fa-solid fa-tag'></i> Per Kilogram Wholesale</div>
            </div>
        """, unsafe_allow_html=True)
    with kpi_col3:
        str_loader.markdown(f"""
            <div class='kpi-gradient-dark'>
                <div style='font-size: 0.85rem; text-uppercase; opacity: 0.8; font-weight: 600;'>PREMIUM TRADING HUB</div>
                <div style='font-size: 1.8rem; font-weight: 700; margin: 5px 0;'>{highest_district}</div>
                <div style='font-size: 0.75rem; opacity: 0.9;'><i class='fa-solid fa-location-dot'></i> Avg ₹ {highest_val:.2f}/Kg</div>
            </div>
        """, unsafe_allow_html=True)
    with kpi_col4:
        str_loader.markdown(f"""
            <div class='kpi-gradient' style='background: linear-gradient(135deg, #FF8F00 0%, #FFC107 100%);'>
                <div style='font-size: 0.85rem; text-uppercase; opacity: 0.8; font-weight: 600;'>PREMIUM VARIETY</div>
                <div style='font-size: 1.4rem; font-weight: 700; margin: 11px 0;'>{best_variety}</div>
                <div style='font-size: 0.75rem; opacity: 0.9;'><i class='fa-solid fa-star'></i> Maximum Market Value</div>
            </div>
        """, unsafe_allow_html=True)
        
    str_loader.markdown("<br/>", unsafe_allow_html=True)
    
    # Modern Split-Pane View Component Map
    left_pane, right_pane = str_loader.columns([3, 2])
    with left_pane:
        str_loader.markdown("<div class='glass-card'><h5><i class='fa-solid fa-list-check' style='color:#1B5E20;'></i> Active Data Registry Sample</h5>", unsafe_allow_html=True)
        str_loader.dataframe(df.head(7), use_container_width=True)
        str_loader.markdown("</div>", unsafe_allow_html=True)
        
    with right_pane:
        str_loader.markdown("<div class='glass-card'><h5><i class='fa-solid fa-robot' style='color:#D32F2F;'></i> System Core Architecture Metrics</h5>", unsafe_allow_html=True)
        str_loader.markdown("""
            <table style='width:100%; font-size:0.9rem; line-height:2.2;'>
                <tr style='border-bottom: 1px solid #ECEFF1;'><td><b>Model Backend:</b></td><td style='text-align:right;'><span class='badge' style='background-color:#E8F5E9; color:#1B5E20;'>Random Forest Regressor</span></td></tr>
                <tr style='border-bottom: 1px solid #ECEFF1;'><td><b>Prediction Pipeline Target:</b></td><td style='text-align:right;'>Future Price (₹/Kg)</td></tr>
                <tr style='border-bottom: 1px solid #ECEFF1;'><td><b>Engine Base Weights:</b></td><td style='text-align:right;'>1 Peti = 18 Kilograms</td></tr>
                <tr style='border-bottom: 1px solid #ECEFF1;'><td><b>Database Management:</b></td><td style='text-align:right;'><span class='badge' style='background-color:#F5F5F5; color:#212121;'>SQLite v3 Engine</span></td></tr>
            </table>
        """, unsafe_allow_html=True)
        str_loader.markdown("</div>", unsafe_allow_html=True)

# 2. PRICE PREDICTOR ENGINE
elif app_mode == "🔮 Price Predictor Engine":
    # Custom styled premium section title
    str_loader.markdown("""
        <h3 style='color: #2ECC71; font-weight: 700; font-size: 1.8rem; margin-bottom: 20px; display: flex; align-items: center; gap: 10px;'>
            <span>🔮</span> Price Prediction 
        </h3>
    """, unsafe_allow_html=True)
    
    with str_loader.form("prediction_form"):
        col1, col2 = str_loader.columns(2)
        with col1:
            selected_district = str_loader.selectbox("Select Target District Mandi:", ['Shopian', 'Sopore', 'Pulwama', 'Baramulla', 'Srinagar'])
            selected_variety = str_loader.selectbox("Select Apple Variety Family:", ['Red Delicious', 'Golden Delicious', 'Ambri', 'Gala'])
            input_rate = str_loader.number_input("Current Spot Market Price (per Kg in ₹):", min_value=10, max_value=350, value=75, step=1)
        
        with col2:
            input_month = str_loader.slider("Target Projection Month:", min_value=1, max_value=12, value=10)
            input_petis = str_loader.number_input("Current Available Inventory Quantity (Peti count):", min_value=1, max_value=10000, value=100, step=50)
            selected_demand = str_loader.selectbox("Estimated Market Demand Level:", ['Low', 'Medium', 'High'])
            
        submit = str_loader.form_submit_button("⚡ Execute Price Forecast Pipeline")

    if submit:
        # Construct exact model tracking row format architectures
        input_data = pd.DataFrame([{
            'Quantity in Peti': input_petis, 'Current Rate per Kg': input_rate,
            'Month': input_month, 'Year': 2026, 'District': selected_district,
            'Apple Variety': selected_variety, 'Demand Level': selected_demand
        }])
        
        encoded_input = pd.get_dummies(input_data, columns=['District', 'Apple Variety', 'Demand Level'], dtype=int)
        full_input_row = pd.DataFrame(0, index=[0], columns=saved_features)
        for col in encoded_input.columns:
            if col in full_input_row.columns:
                full_input_row.loc[0, col] = encoded_input.loc[0, col]
                
        predicted_price_kg = float(loaded_rf_model.predict(full_input_row)[0])
        price_spread = predicted_price_kg - input_rate
        calculated_revenue = input_petis * 18 * predicted_price_kg
        
        save_prediction(selected_district, selected_variety, input_rate, predicted_price_kg, input_petis, calculated_revenue)
        
        # UI Presentation Dashboard Frame Response Elements Injector Layout
        str_loader.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        str_loader.markdown("<h4>🎯 Optimization Model Prediction Output Results</h4>", unsafe_allow_html=True)
        m_col1, m_col2, m_col3 = str_loader.columns(3)
        m_col1.metric(label="Predicted Target Rate", value=f"₹ {predicted_price_kg:.2f} / Kg")
        m_col2.metric(label="Expected Price Shift Margin", value=f"₹ {price_spread:.2f}", delta=f"{price_spread:.2f} Deviation Value")
        m_col3.metric(label="Projected Batch Gross Value", value=f"₹ {calculated_revenue:,.2f}")
        
        # AI Status Advisory Engine Response Block Map
        if price_spread >= 0:
            str_loader.success("💡 **AI Recommendation Strategy:** Market velocity is currently expanding. Consider storing inventory inside localized **Cold Storages** to secure an optimal market return window.")
        else:
            str_loader.warning("⚠️ **AI Recommendation Strategy:** Pricing trends indicate upcoming supply compression risks. Immediate liquidation or direct contract trading options are advised.")
        str_loader.markdown("</div>", unsafe_allow_html=True)

# 3. REVENUE MATRIX CALCULATOR
elif app_mode == "💰 Revenue Matrix Calculator":
    str_loader.subheader("💰 Financial Revenue Matrix Calculator")
    
    with str_loader.form("revenue_form"):
        c1, c2 = str_loader.columns(2)
        with c1:
            peti_input = str_loader.number_input("Enter Total Number of Petis (Boxes):", min_value=1, value=250, step=10)
        with c2:
            rate_input = str_loader.number_input("Enter Target Price Rate per Kg (₹):", min_value=1, value=90, step=5)
        calc_btn = str_loader.form_submit_button("📊 Compute Crop Valuation")
        
    total_kilograms = peti_input * 18
    gross_payout = total_kilograms * rate_input
    
    str_loader.markdown(f"""
        <div class='row g-3'>
            <div class='col-md-6'>
                <div class='glass-card' style='border-left: 5px solid #1B5E20 !important;'>
                    <h6 style='color:#546E7A; margin-bottom:5px;'>Standardized Normalized Net Weight</h6>
                    <h3 style='color:#1B5E20; font-weight:700;'>{total_kilograms:,} Kgs</h3>
                    <small class='text-muted'>Standard Factor Reference Metrics: 1 Peti Box = 18 Kilograms</small>
                </div>
            </div>
            <div class='col-md-6'>
                <div class='glass-card' style='border-left: 5px solid #D32F2F !important;'>
                    <h6 style='color:#546E7A; margin-bottom:5px;'>Total Projected Gross Batch Valuation</h6>
                    <h3 style='color:#D32F2F; font-weight:700;'>₹ {gross_payout:,.2f}</h3>
                    <small class='text-muted'>Calculated directly on crop volume parameters</small>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

# 4. TREND ANALYTICS (MODERN CHART.JS CHART INJECTIONS)
elif app_mode == "📈 Trend Analytics":
    str_loader.subheader("📈 Seasonality Analysis Dashboards & Trends Analytics")
    
    monthly_prices = df.groupby('Month')['Current Rate per Kg'].mean().round(2).tolist()
    months_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    district_labels = df.groupby('District')['Current Rate per Kg'].mean().sort_values().index.tolist()
    district_values = df.groupby('District')['Current Rate per Kg'].mean().sort_values().round(2).tolist()
    
    # Injection frame to load native ChartJS objects directly onto the client interface browser
    chart_html = f"""
    <div style="display: flex; flex-wrap: wrap; gap: 20px;">
        <div class="glass-card" style="flex: 2; min-width: 300px; background:white; padding:15px; border-radius:12px;">
            <h5 style="margin-top:0;">Seasonal Price Variance Trend (₹/Kg Average)</h5>
            <canvas id="canvasTrend" height="140"></canvas>
        </div>
        <div class="glass-card" style="flex: 1; min-width: 250px; background:white; padding:15px; border-radius:12px;">
            <h5 style="margin-top:0;">District Pricing Arbitrage Comparison</h5>
            <canvas id="canvasDistrict" height="280"></canvas>
        </div>
    </div>
    
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <script>
        const ctxTrend = document.getElementById('canvasTrend').getContext('2d');
        new Chart(ctxTrend, {{
            type: 'line',
            data: {{
                labels: {json.dumps(months_labels)},
                datasets: [{{
                    label: 'Avg Rate per Kg (₹)',
                    data: {json.dumps(monthly_prices)},
                    borderColor: '#1B5E20',
                    backgroundColor: 'rgba(27, 94, 32, 0.05)',
                    borderWidth: 3,
                    fill: true,
                    tension: 0.3
                }}]
            }},
            options: {{ responsive: true }}
        }});
        
        const ctxDist = document.getElementById('canvasDistrict').getContext('2d');
        new Chart(ctxDist, {{
            type: 'bar',
            data: {{
                labels: {json.dumps(district_labels)},
                datasets: [{{
                    label: 'Wholesale Avg (₹/Kg)',
                    data: {json.dumps(district_values)},
                    backgroundColor: ['#263238', '#455A64', '#D32F2F', '#4CAF50', '#1B5E20']
                }}]
            }},
            options: {{ responsive: true, indexAxis: 'y' }}
        }});
    </script>
    """
    str_loader.components.v1.html(chart_html, height=390, scrolling=False)

# 5. MARKET INSIGHTS
elif app_mode == "💡 Market Insights":
    str_loader.subheader("💡 Strategic Market Insights Center")
    
    col1, col2, col3 = str_loader.columns(3)
    with col1:
        str_loader.markdown(f"<div class='glass-card' style='text-align:center;'><h6>Premium Mandi Hub</h6><h4>{highest_district}</h4><span style='color:#1B5E20;font-weight:600;'>₹ {highest_val:.2f}/Kg Avg</span></div>", unsafe_allow_html=True)
    with col2:
        str_loader.markdown(f"<div class='glass-card' style='text-align:center;'><h6>Low-Cap Mandi Hub</h6><h4>{lowest_district}</h4><span style='color:#D32F2F;font-weight:600;'>₹ {lowest_val:.2f}/Kg Avg</span></div>", unsafe_allow_html=True)
    with col3:
        str_loader.markdown(f"<div class='glass-card' style='text-align:center;'><h6>Premium Apple Family</h6><h4>{best_variety}</h4><span style='color:#FF8F00;font-weight:600;'>Maximum Trade Yield</span></div>", unsafe_allow_html=True)
        
    str_loader.markdown("<br/>", unsafe_allow_html=True)
    
    # Historical SQLite run tracking traces repository visualization matrix
    str_loader.markdown("<h5><i class='fa-solid fa-clock-rotate-left'></i> Recent Prediction Execution Logs (SQLite Storage Trace)</h5>", unsafe_allow_html=True)
    try:
        conn = sqlite3.connect(DB_PATH)
        log_df = pd.read_sql_query("SELECT prediction_date as 'Timestamp', district as 'District', variety as 'Variety', current_rate as 'Current (₹)', predicted_rate as 'Predicted (₹)', quantity_peti as 'Petis', calculated_revenue as 'Revenue (₹)' FROM market_predictions ORDER BY id DESC LIMIT 5", conn)
        conn.close()
        if not log_df.empty:
            str_loader.dataframe(log_df, use_container_width=True)
        else:
            str_loader.info("No prediction database storage records logged inside SQLite repository yet.")
    except Exception as e:
        str_loader.error(f"Could not load tracking matrix logs from repository: {e}")