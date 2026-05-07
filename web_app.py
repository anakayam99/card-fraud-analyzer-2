import streamlit as st
import urllib.request
import json
import pandas as pd
import time

st.set_page_config(page_title="Card Post-Review Analyzer", layout="wide")
st.title("💳 Card Activity Post-Review Summarizer")
st.write("Drag and drop a transaction CSV below to generate a highly accurate summary report.")

API_KEY = st.sidebar.text_input("Enter your Gemini API Key:", type="password")
uploaded_file = st.file_uploader("Drop your CSV file here", type=["csv"])

# --- Helper Function to Auto-Retry if Google's servers blink ---
def call_api_with_retry(req, max_retries=3):
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req) as response:
                return json.loads(response.read().decode('utf-8'))
        except urllib.error.HTTPError as e:
            if e.code in [503, 500, 429]: # Service Unavailable, Server Error, or Too Many Requests
                if attempt < max_retries - 1:
                    time.sleep(2) # Wait 2 seconds and try again
                    continue
            raise e # If it's a different error or we ran out of retries, crash normally.
        except Exception as e:
            raise e
            
if uploaded_file is not None:
    if not API_KEY:
        st.warning("👈 Please enter your Gemini API Key in the sidebar first.")
    else:
        st.success("CSV Uploaded! Extracting anomalies mathematically...")
        
        # 1. Read the Data
        df = pd.read_csv(uploaded_file)
        
        # 2. DYNAMIC COLUMN STANDARDIZATION
        col_mapping = {
            'created_at_utc': 'datetime',
            'created_at_sgt': 'datetime',
            'transaction_success': 'auth_result',
            'auth_trxs': 'auth_result',
            'acquirer_country': 'country',
            'acquirer_currency': 'currency'
        }
        for old_col, new_col in col_mapping.items():
            if old_col in df.columns and new_col not in df.columns:
                df.rename(columns={old_col: new_col}, inplace=True)

        if 'datetime' in df.columns:
            df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
            df = df.sort_values(by='datetime').reset_index(drop=True)

        # 3. PRIVACY FILTER
        confidential_columns = [
            'id', 'rrn', 'visa_transaction_id', 'auth_code', 
            'visa_merchant_number', 'card_number_id', 'terminal_id', 
            'contract_id', 'pos_data_code', 'card_token', 'platform_partner_name'
        ]
        df_safe = df.drop(columns=[col for col in confidential_columns if col in df.columns])

        # 4. ALGORITHMIC ANOMALY DETECTION
        total_txns = len(df)
        total_amount = df['amount'].sum() if 'amount' in df.columns else 0
        failed_txns = len(df[df['auth_result'] == 'FAIL']) if 'auth_result' in df.columns else 0
        
        countries = df['country'].unique().tolist() if 'country' in df.columns else []
        currencies = df['currency'].unique().tolist() if 'currency' in df.columns else []
        top_merchants = df['merchant_name'].value_counts().head(3).to_dict() if 'merchant_name' in df.columns else {}
        top_mccs = df['mcc_description'].value_counts().head(3).to_dict() if 'mcc_description' in df.columns else {}

        max_daily_txns = 0
        max_date = "Unknown"
        if 'datetime' in df.columns:
            df['date_only'] = df['datetime'].dt.date
            daily_counts = df.groupby('date_only').size()
            if not daily_counts.empty:
                max_daily_txns = daily_counts.max()
                max_date = daily_counts.idxmax()

        card_testing_count = 0
        if 'auth_result' in df.columns:
            for i in range(len(df) - 1):
                if df.loc[i, 'auth_result'] == 'FAIL' and df.loc[i+1, 'auth_result'] == 'SUCCESS':
                    card_testing_count += 1

        # 5. Formulate the Prompt
        prompt = f"""
        You are an expert Fraud Investigator for a Singapore-based Card Issuer. 
        You are conducting a POST-REVIEW of a card's activity. 

        I have algorithmically processed the card's history. Here are the HARD FACTS:
        
        --- DETECTED ANOMALIES & BEHAVIOR ---
        - Total Transactions: {total_txns}
        - Total Volume: {total_amount:.2f}
        - Failed Transactions: {failed_txns} ({(failed_txns/total_txns*100 if total_txns > 0 else 0):.1f}% failure rate)
        - Card Testing Indicators: {card_testing_count} instances detected where a FAILED authorization was followed by a SUCCESSFUL one.
        - Velocity Spike: The highest volume was on {max_date} with {max_daily_txns} transactions in a single day.
        - Foreign Activity: Used in countries: {countries}.
        - Currency Mismatches: Billed in currencies: {currencies}.
        
        --- MERCHANT CONCENTRATION ---
        - Top Merchants: {top_merchants}
        - Top Categories (MCCs): {top_mccs}

        Based strictly on these extracted facts, write a highly critical, professional Fraud Post-Review Report.
        
        Structure the report exactly like this:
        1. EXECUTIVE SUMMARY (Brief overview of the risk level).
        2. BEHAVIORAL & VELOCITY ANALYSIS (Discuss transaction frequency and specific date spikes).
        3. GEOGRAPHIC & CURRENCY RISKS (Discuss implications of an SG card used in listed countries/currencies).
        4. FRAUD TYPOLOGY DETECTED (Explicitly address failures, card testing instances, and if MCCs indicate digital goods farming or scripting).
        5. FINAL VERDICT (Is this likely a compromised card/fraud ring vs normal consumer behavior? Explain why.)
        """

        # 6. Auto-Detect Model and Request Generation
        model_name = ""
        try:
            list_url = f"https://generativelanguage.googleapis.com/v1beta/models?key={API_KEY}"
            req_list = urllib.request.Request(list_url)
            models_data = call_api_with_retry(req_list) # Uses retry logic!
            
            valid_models = [m['name'] for m in models_data.get('models', []) if 'generateContent' in m.get('supportedGenerationMethods', [])]
            for name in valid_models:
                if "gemini" in name and "vision" not in name and "preview" not in name and "experimental" not in name:
                    model_name = name
                    if "flash" in name: break
            if not model_name:
                for name in valid_models:
                    if "deep-research" not in name:
                        model_name = name; break
        except Exception as e:
            st.error(f"Error checking models: {e}")
            
        if not model_name:
            st.error("Error: Could not find a suitable model.")
        else:
            url = f"https://generativelanguage.googleapis.com/v1beta/{model_name}:generateContent?key={API_KEY}"
            data = {"contents": [{"parts": [{"text": prompt}]}]}
            headers = {'Content-Type': 'application/json'}
            req = urllib.request.Request(url, data=json.dumps(data).encode('utf-8'), headers=headers)

            try:
                with st.spinner(f'Writing deep analysis report... Please wait.'):
                    result = call_api_with_retry(req) # Uses retry logic!
                    report_text = result['candidates'][0]['content']['parts'][0]['text']
                    
                    st.markdown("---")
                    st.markdown(report_text)
                    
                    st.download_button(label="Download Report as .txt", data=report_text, file_name="Card_Review_Report.txt", mime="text/plain")
            except urllib.error.HTTPError as e:
                st.error(f"API Error: HTTP {e.code} - {e.reason}")
                if hasattr(e, 'read'):
                    st.error(e.read().decode('utf-8'))
            except Exception as e:
                st.error(f"Error: {e}")
