import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
from datetime import datetime


MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

# --- Path Resolver for Local and HF Spaces ---
def resolve_model_path(model_name="best_model.pkl"):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    path_same_dir = os.path.join(script_dir, model_name)
    path_parent_models = os.path.join(os.path.dirname(script_dir), "models", model_name)
    path_relative_models = os.path.join("models", model_name)

    if os.path.exists(path_same_dir):
        return path_same_dir
    elif os.path.exists(path_parent_models):
        return path_parent_models
    elif os.path.exists(path_relative_models):
        return path_relative_models
    else:
        return os.path.join(MODEL_DIR, model_name)
    return None

def apply_feature_engineering(df):
    df['date'] = pd.to_datetime(df['date'])
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    df['dayofweek'] = df['date'].dt.dayofweek
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    return df

def main():
    st.set_page_config(page_title="Kaggle Merch Sales Predictor", layout="centered")


    # ── KagglePro: Competition Banner
    st.html(
        """<div style="background:linear-gradient(90deg,#0f3460,#16213e);border-left:4px solid #4fc3f7;color:#e0e0e0;padding:0.4rem 1rem;border-radius:4px;margin-bottom:0.6rem;font-size:0.85rem;">
        🏆 <a href="https://www.kaggle.com/competitions/tabular-playground-series-sep-2022" target="_blank" style="color:#4fc3f7;text-decoration:none;">Kaggle Merchandise Sales Forecasting</a>
        &nbsp;|&nbsp; 📊 Time Series Regression
        &nbsp;|&nbsp; Metric: <b>SMAPE</b>
        </div>"""
    )

    st.title("Kaggle Merchandise Sales Forecasting")

    # ── KagglePro: About Expander

    with st.expander("ℹ️ About this Competition"):

        st.markdown(

            """

            **Competition:** [Kaggle Merchandise Sales Forecasting](https://www.kaggle.com/competitions/tabular-playground-series-sep-2022)  \n

            **Type:** Time Series Regression &nbsp;|&nbsp; **Metric:** SMAPE  \n


            Kaggle mağazası için ürün kategorileri bazında satış tahminleri gerçekleştiriyoruz.


            > *Submission bu uygulama üzerinden değil; `outputs/` klasöründeki CSV dosyasıyla yapılmaktadır.*

            """

        )

    
    # --- Load Model & Show Status on Main Page ---
    model_path = resolve_model_path()
    if model_path:
        st.success(f"Model Loaded Successfully: {os.path.basename(model_path)}")
        try:
            model = joblib.load(model_path)
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return
    else:
        st.error("Model file (best_model.pkl) not found!")
        return

    st.markdown("---")

    # --- Entry Method Selection ---
    tab1, tab2 = st.tabs(["Single Entry", "Batch Entry (CSV)"])

    # --- Single Entry Tab ---
    with tab1:
        st.subheader("Manual Prediction Entry")
        col1, col2 = st.columns(2)
        
        with col1:
            date_input = st.date_input("Select Date", datetime.now())
            country_input = st.selectbox("Country", ["Argentina", "Canada", "Estonia", "Japan", "Spain"])
        
        with col2:
            store_input = st.selectbox("Store", ["Kaggle Learn", "Kaggle Store", "Kaggleama"])
            product_input = st.selectbox("Product", [
                "Kaggle Advanced Techniques", 
                "Kaggle Getting Started", 
                "Kaggle Recipe Book", 
                "Kaggle for Kids: One Smart Goose", 
                "Kaggle T-Shirt"
            ])

        if st.button("Make Single Prediction"):
            single_data = pd.DataFrame({
                'date': [pd.to_datetime(date_input)],
                'country': [country_input],
                'store': [store_input],
                'product': [product_input]
            })
            
            single_data = apply_feature_engineering(single_data)
            X_input = single_data.drop(columns=['date'])
            
            prediction = model.predict(X_input)[0]
            st.metric(label="Predicted Units Sold", value=f"{max(0, int(prediction))}")

    # --- Batch Entry Tab ---
    with tab2:
        st.subheader("Batch Prediction via CSV")
        uploaded_file = st.file_uploader("Upload Test CSV File", type=["csv"])

        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.write("Data Preview:")
                st.dataframe(df.head())
                
                if st.button("Calculate Batch Predictions"):
                    with st.spinner("Calculating..."):
                        df_processed = apply_feature_engineering(df.copy())
                        
                        cols_to_drop = ['id', 'date']
                        X_batch = df_processed.drop(columns=[c for c in cols_to_drop if c in df_processed.columns])
                        
                        batch_preds = model.predict(X_batch)
                        df['num_sold'] = np.maximum(batch_preds, 0)
                        
                        st.write("### Results:")
                        st.dataframe(df[['id', 'date', 'country', 'store', 'product', 'num_sold']].head(20))
                        
                        # Charts
                        fig = px.bar(df.groupby('country')['num_sold'].sum().reset_index(), 
                                     x='country', y='num_sold', title="Total Sales Prediction by Country")
                        st.plotly_chart(fig)

                        # Download
                        csv = df[['id', 'num_sold']].to_csv(index=False).encode('utf-8')
                        st.download_button("Download submission.csv", csv, "submission.csv", "text/csv")
                        
            except Exception as e:
                st.error(f"Error: {e}")

if __name__ == "__main__":
    main()

# ── KagglePro: Footer
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:gray;font-size:0.75rem;padding:0.3rem;'>"
    "📁 <code>18_MerchandiseSales_TS</code> &nbsp;|&nbsp; "
    "<a href='https://www.kaggle.com/competitions/tabular-playground-series-sep-2022' target='_blank' style='color:#4fc3f7;'>"
    "Kaggle Competition</a> &nbsp;|&nbsp; "
    "Metric: SMAPE"
    "</div>",
    unsafe_allow_html=True,
)
