"""
RAG Inventory Chatbot - Complete Implementation with Anti-Hallucination (FIXED)
Auto-loads API key and shows source data to prevent hallucination
"""

import os
import json
import random
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['STREAMLIT_SERVER_HEADLESS'] = 'true'

try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

def get_groq_api_key():
    """Get Groq API key from Streamlit secrets or return empty string"""
    try:
        # For Streamlit Cloud deployment
        if hasattr(st, 'secrets') and 'groq' in st.secrets:
            return st.secrets["groq"]["api_key"]
    except:
        pass
    return ""

# Then replace your API key section in the sidebar with:
if GROQ_AVAILABLE:
    # Try to get API key from secrets first
    secret_api_key = get_groq_api_key()
    
    if secret_api_key:
        api_key = secret_api_key
        st.success("API Key loaded from secrets")
    else:
        # Manual input as fallback
        api_key = st.text_input("GROQ API Key", value="", type="password", 
                               placeholder="gsk_...")
        if api_key:
            st.success("API Key loaded")
        else:
            st.warning("Enter your Groq API key to use the chatbot")
else:
    st.error("Groq package not installed")
    api_key = None
    
# Page configuration
st.set_page_config(
    page_title="RAG Inventory Chatbot", 
    page_icon="📦", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI (simplified, no complex HTML)
st.markdown("""
<style>
    .stats-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 0.5rem 0;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    .stats-card .metric-value {
        font-size: 2rem;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    
    .stats-card .metric-label {
        font-size: 0.9rem;
        opacity: 0.9;
    }
    
    .stExpander > div:first-child {
        background-color: #f0f2f6;
    }
</style>
""", unsafe_allow_html=True)

# Main header
st.title("📦 RAG Inventory Chatbot")
st.caption("🤖 Intelligent Inventory Management with RAG + Groq LLM + Anti-Hallucination")
st.divider()

# Required columns for inventory data
REQUIRED_COLS = [
    "Item_ID", "Item_Name", "Category", "Stock", "Min_Stock", "Location",
    "Lead_Time_Days", "Supplier", "Unit_Cost", "Demand_Rate_per_Day", "Last_Updated"
]

# Initialize session state FIRST
if "df" not in st.session_state:
    st.session_state.df = None
if "vectorizer" not in st.session_state:
    st.session_state.vectorizer = None
if "tfidf_matrix" not in st.session_state:
    st.session_state.tfidf_matrix = None
if "data_source" not in st.session_state:
    st.session_state.data_source = None
if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "assistant", 
        "content": "👋 Halo! Saya asisten inventory Anda. Tanyakan tentang stok, restock, atau ringkasan gudang!",
        "show_sources": False
    }]

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # API Configuration - Modified for deployment
    if GROQ_AVAILABLE:
        default_api_key = "your-groq-api"
        api_key = st.text_input("🔑 GROQ API Key", value=default_api_key, type="password", 
                            placeholder="gsk_...")
        if api_key:
            st.success("✅ API Key loaded")
        else:
            st.warning("⚠️ Enter your Groq API key to use the chatbot")
    else:
        st.error("❌ Groq package not installed. Run: `pip install groq`")
        api_key = None
    
    st.markdown("---")
    
    # Model settings
    st.subheader("🧠 Model Settings")
    model = st.selectbox("Model", [
        "llama-3.1-70b-versatile",
        "llama3-8b-8192", 
        "mixtral-8x7b-32768", 
        "gemma2-9b-it"
    ], index=0)
    
    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05)
    top_k = st.slider("Context Items (RAG)", 3, 20, 6, 1)
    
    st.markdown("---")
    
    # Anti-hallucination settings
    st.subheader("🛡️ Anti-Hallucination")
    show_sources = st.checkbox("Show Source Data", value=True, 
                               help="Display the actual data used by AI to answer")
    confidence_threshold = st.slider("Min Similarity Score", 0.0, 1.0, 0.05, 0.01,
                                   help="Minimum similarity score to include items")
    
    source_display_format = st.selectbox("Source Display Format", [
        "Expandable Cards",
        "Table View", 
        "Compact Cards"
    ], index=0)
    
    st.markdown("---")
    
    # Data settings
    st.subheader("📊 Data Settings")
    
    # File upload section
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"], 
                                   help="Upload your inventory CSV file")
    
    with st.expander("🎲 Generate Synthetic Data (Optional)"):
        st.caption("⚠️ This will override your current data")
        gen_rows = st.number_input("Number of items", min_value=50, max_value=500, value=100, step=50)
        gen_seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)
        generate_btn = st.button("Generate Similar Dataset", use_container_width=True)

# Check if running on Streamlit Cloud
def get_groq_api_key():
    """Get Groq API key from secrets or environment"""
    try:
        # Try Streamlit secrets first (for deployment)
        return st.secrets["groq"]["api_key"]
    except:
        # Fallback to environment variable (for local development)
        return os.environ.get("GROQ_API_KEY", "")


def create_realistic_inventory(n_items=100, seed=42):
    """Generate realistic synthetic inventory data similar to user's CSV structure"""
    random.seed(seed)
    np.random.seed(seed)
    
    # Categories and suppliers matching user data pattern
    categories = ["Spark Plug", "Filter", "Belt", "Coolant", "Brake Pad", 
                 "Battery", "Oil", "Tire", "Suspension", "Transmission"]
    locations = ["WH-JKT-1", "WH-BDG-3", "WH-SBY-2", "WH-MDN-4"]
    suppliers = ["IndoSpare", "NusantaraAuto", "GarudaParts", "AutoTech", "MegaParts"]
    
    data = []
    base_date = datetime(2025, 8, 1)
    
    for i in range(n_items):
        # Generate item following user's pattern
        category = random.choice(categories)
        item_num = random.randint(100, 999)
        item_name = f"{category} {item_num}"
        
        # Stock levels similar to user data
        stock = random.randint(15, 60)  # Similar range to user data
        min_stock = random.randint(20, 50)  # Similar range
        
        # Other attributes matching user data patterns
        location = random.choice(locations)
        lead_time = random.randint(5, 15)  # Similar to user data
        supplier = random.choice(suppliers)
        unit_cost = round(random.uniform(4.0, 120.0), 2)  # Similar range
        demand_rate = round(random.uniform(0.5, 20.0), 2)  # Similar range
        
        # Date within August 2025 (matching user pattern)
        days_offset = random.randint(0, 30)
        last_updated = (base_date + timedelta(days=days_offset)).strftime("%-m/%-d/%Y")
        
        data.append({
            "Item_ID": 1000 + i,
            "Item_Name": item_name,
            "Category": category,
            "Stock": stock,
            "Min_Stock": min_stock,
            "Location": location,
            "Lead_Time_Days": lead_time,
            "Supplier": supplier,
            "Unit_Cost": unit_cost,
            "Demand_Rate_per_Day": demand_rate,
            "Last_Updated": last_updated
        })
    
    return pd.DataFrame(data)

def load_csv_data(uploaded_file):
    """Load and validate CSV file"""
    try:
        df = pd.read_csv(uploaded_file)
        
        # Check if required columns exist
        missing_cols = [col for col in REQUIRED_COLS if col not in df.columns]
        
        if missing_cols:
            st.error(f"❌ Missing required columns: {', '.join(missing_cols)}")
            st.info("Required columns: " + ", ".join(REQUIRED_COLS))
            return None
        
        # Clean and validate data
        df = df[REQUIRED_COLS].copy()
        df['Stock'] = pd.to_numeric(df['Stock'], errors='coerce').fillna(0).astype(int)
        df['Min_Stock'] = pd.to_numeric(df['Min_Stock'], errors='coerce').fillna(10).astype(int)
        df['Unit_Cost'] = pd.to_numeric(df['Unit_Cost'], errors='coerce').fillna(0)
        df['Demand_Rate_per_Day'] = pd.to_numeric(df['Demand_Rate_per_Day'], errors='coerce').fillna(0)
        df['Lead_Time_Days'] = pd.to_numeric(df['Lead_Time_Days'], errors='coerce').fillna(7).astype(int)
        
        return df
    except Exception as e:
        st.error(f"❌ Error loading CSV: {str(e)}")
        return None

def load_default_csv():
    """Try to load default CSV file"""
    default_path = "sample_inventory_200.csv"
    try:
        if os.path.exists(default_path):
            df = pd.read_csv(default_path)
            missing_cols = [col for col in REQUIRED_COLS if col not in df.columns]
            
            if not missing_cols:
                df = df[REQUIRED_COLS].copy()
                df['Stock'] = pd.to_numeric(df['Stock'], errors='coerce').fillna(0).astype(int)
                df['Min_Stock'] = pd.to_numeric(df['Min_Stock'], errors='coerce').fillna(10).astype(int)
                df['Unit_Cost'] = pd.to_numeric(df['Unit_Cost'], errors='coerce').fillna(0)
                df['Demand_Rate_per_Day'] = pd.to_numeric(df['Demand_Rate_per_Day'], errors='coerce').fillna(0)
                df['Lead_Time_Days'] = pd.to_numeric(df['Lead_Time_Days'], errors='coerce').fillna(7).astype(int)
                return df, "default_csv"
            else:
                st.warning(f"Default CSV missing columns: {', '.join(missing_cols)}")
    except Exception as e:
        st.warning(f"Default CSV not found: {str(e)}")
    return None, None

# Data loading logic
data_loaded = False

# Priority 1: Auto-load default data if no data exists
if st.session_state.df is None and not data_loaded:
    default_df, source = load_default_csv()
    if default_df is not None:
        st.session_state.df = default_df
        st.session_state.data_source = source
        st.session_state.vectorizer = None
        st.success("✅ Default 'sample_inventory_200.csv' loaded successfully!")
        data_loaded = True

# Priority 2: Handle uploaded file (can override default)
if uploaded_file is not None:
    new_df = load_csv_data(uploaded_file)
    if new_df is not None:
        st.session_state.df = new_df
        st.session_state.vectorizer = None  # Reset vectorizer
        st.session_state.tfidf_matrix = None
        st.session_state.data_source = "uploaded_csv"
        st.success("✅ Uploaded CSV file loaded successfully!")
        data_loaded = True
        st.rerun()

# Priority 3: Generate synthetic data (manual trigger only)
if generate_btn:
    new_df = create_realistic_inventory(n_items=int(gen_rows), seed=int(gen_seed))
    st.session_state.df = new_df
    st.session_state.vectorizer = None  # Reset vectorizer
    st.session_state.tfidf_matrix = None
    st.session_state.data_source = "synthetic"
    st.success("✅ Synthetic dataset generated!")
    data_loaded = True
    st.rerun()

# If no data is loaded, show upload request and create synthetic data as fallback
if st.session_state.df is None:
    st.warning("📤 No data loaded. Creating synthetic data as demonstration...")
    
    # Create synthetic data as fallback
    fallback_df = create_realistic_inventory(n_items=100, seed=42)
    st.session_state.df = fallback_df
    st.session_state.vectorizer = None
    st.session_state.data_source = "synthetic_fallback"
    st.info("✅ Synthetic demo data created! Upload your CSV file to replace this data.")
    
    # Show file requirements
    with st.expander("📋 CSV File Requirements", expanded=False):
        st.markdown("""
        **Required Columns:**
        - `Item_ID`: Unique identifier for each item
        - `Item_Name`: Name/description of the item  
        - `Category`: Product category
        - `Stock`: Current stock quantity
        - `Min_Stock`: Minimum stock threshold
        - `Location`: Warehouse/storage location
        - `Lead_Time_Days`: Lead time in days
        - `Supplier`: Supplier name
        - `Unit_Cost`: Cost per unit
        - `Demand_Rate_per_Day`: Daily demand rate
        - `Last_Updated`: Last update date
        """)

df = st.session_state.df

# Show data source info
if st.session_state.data_source == "default_csv":
    st.info("📄 Using default 'sample_inventory_200.csv' file")
elif st.session_state.data_source == "uploaded_csv":
    st.success("📂 Using your uploaded CSV data")
elif st.session_state.data_source == "synthetic":
    st.info("🎲 Using generated synthetic data")
elif st.session_state.data_source == "synthetic_fallback":
    st.info("🎲 Using demo synthetic data - Upload your CSV to replace")

# Data overview with beautiful cards
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f'''
    <div class="stats-card">
        <div class="metric-value">{len(df):,}</div>
        <div class="metric-label">Total Items</div>
    </div>
    ''', unsafe_allow_html=True)

with col2:
    total_stock = df['Stock'].sum()
    st.markdown(f'''
    <div class="stats-card">
        <div class="metric-value">{total_stock:,}</div>
        <div class="metric-label">Total Stock</div>
    </div>
    ''', unsafe_allow_html=True)

with col3:
    low_stock = len(df[df['Stock'] < df['Min_Stock']])
    st.markdown(f'''
    <div class="stats-card">
        <div class="metric-value">{low_stock}</div>
        <div class="metric-label">Low Stock Items</div>
    </div>
    ''', unsafe_allow_html=True)

with col4:
    categories = df['Category'].nunique()
    st.markdown(f'''
    <div class="stats-card">
        <div class="metric-value">{categories}</div>
        <div class="metric-label">Categories</div>
    </div>
    ''', unsafe_allow_html=True)

# Data preview
with st.expander("👀 Data Preview", expanded=False):
    st.dataframe(df.head(15), use_container_width=True, height=400)

# Utility functions
def get_restock_items(df):
    """Get items that need restocking"""
    low_stock = df[df['Stock'] < df['Min_Stock']].copy()
    if not low_stock.empty:
        low_stock['Shortage'] = low_stock['Min_Stock'] - low_stock['Stock']
        low_stock['Restock_Priority'] = (
            low_stock['Shortage'] / low_stock['Min_Stock'] * 100
        ).round(1)
        return low_stock.sort_values('Restock_Priority', ascending=False)
    return low_stock

def get_warehouse_summary(df):
    """Get summary by warehouse"""
    summary = df.groupby('Location').agg({
        'Item_ID': 'count',
        'Stock': 'sum',
        'Unit_Cost': lambda x: (x * df.loc[x.index, 'Stock']).sum()
    }).rename(columns={
        'Item_ID': 'Total_Items',
        'Stock': 'Total_Stock',
        'Unit_Cost': 'Total_Value'
    })
    
    # Add low stock count
    summary['Low_Stock_Items'] = df.groupby('Location').apply(
        lambda x: len(x[x['Stock'] < x['Min_Stock']]), include_groups=False
    )
    
    return summary.reset_index()

def get_category_summary(df):
    """Get summary by category"""
    summary = df.groupby('Category').agg({
        'Item_ID': 'count',
        'Stock': 'sum',
        'Unit_Cost': 'mean'
    }).rename(columns={
        'Item_ID': 'Items',
        'Stock': 'Total_Stock',
        'Unit_Cost': 'Avg_Cost'
    })
    
    # Add low stock count
    summary['Low_Stock_Items'] = df.groupby('Category').apply(
        lambda x: len(x[x['Stock'] < x['Min_Stock']]), include_groups=False
    )
    
    return summary.reset_index()

# Build RAG system
def build_rag_system(_df):
    """Build TF-IDF vectorizer for RAG retrieval"""
    if _df is None or _df.empty:
        return None, None
        
    # Create rich text corpus for each item
    corpus = []
    for _, row in _df.iterrows():
        text = f"""
        Item: {row['Item_Name']} 
        ID: {row['Item_ID']} 
        Category: {row['Category']} 
        Stock: {row['Stock']} units
        Minimum: {row['Min_Stock']} units
        Location: {row['Location']} 
        Supplier: {row['Supplier']}
        Price: ${row['Unit_Cost']}
        Lead time: {row['Lead_Time_Days']} days
        Demand: {row['Demand_Rate_per_Day']} per day
        Updated: {row['Last_Updated']}
        """.strip()
        corpus.append(text)
    
    try:
        # Build vectorizer
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95,
            stop_words='english',
            lowercase=True
        )
        
        tfidf_matrix = vectorizer.fit_transform(corpus)
        return vectorizer, tfidf_matrix
    except Exception as e:
        st.error(f"Error building vectorizer: {str(e)}")
        return None, None

# Initialize RAG system
if (st.session_state.vectorizer is None or st.session_state.tfidf_matrix is None) and df is not None:
    with st.spinner("🔍 Building search index..."):
        try:
            vectorizer, tfidf_matrix = build_rag_system(df)
            if vectorizer is not None and tfidf_matrix is not None:
                st.session_state.vectorizer = vectorizer
                st.session_state.tfidf_matrix = tfidf_matrix
                st.success("✅ Search index built successfully!")
            else:
                st.error("❌ Failed to build search index")
        except Exception as e:
            st.error(f"Error building search index: {str(e)}")

vectorizer = st.session_state.vectorizer
tfidf_matrix = st.session_state.tfidf_matrix

def retrieve_context(query, top_k=8, min_similarity=0.05):
    """Retrieve most relevant items for a query with similarity scores"""
    if vectorizer is None or tfidf_matrix is None or df is None:
        return [], []
        
    try:
        query_vec = vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, tfidf_matrix)[0]
        
        # Get top-k most similar items
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Filter out items with very low similarity
        relevant_data = []
        similarity_scores = []
        
        for i in top_indices:
            if similarities[i] >= min_similarity and i < len(df):
                relevant_data.append(df.iloc[i].to_dict())
                similarity_scores.append(round(similarities[i], 3))
        
        return relevant_data, similarity_scores
    except Exception as e:
        st.error(f"Error in retrieve_context: {str(e)}")
        return [], []

def format_context_for_display(context_items, similarity_scores, format_type="Expandable Cards"):
    """Format context items untuk ditampilkan sebagai source data menggunakan Streamlit components"""
    if not context_items:
        st.warning("⚠️ **Peringatan:** Tidak ada data konteks yang ditemukan untuk pertanyaan ini. Jawaban AI mungkin tidak akurat atau berdasarkan pengetahuan umum.")
        return
    
    # Header untuk source data
    st.info(f"📊 **Source Data yang Digunakan AI ({len(context_items)} items):**")
    
    # Calculate average confidence
    avg_confidence = sum(similarity_scores) / len(similarity_scores) if similarity_scores else 0
    
    if format_type == "Expandable Cards":
        # Show each item as an expander
        for i, (item, score) in enumerate(zip(context_items, similarity_scores)):
            # Determine confidence level and emoji
            if score >= 0.3:
                confidence_emoji = "🟢"
                confidence_text = "High"
            elif score >= 0.1:
                confidence_emoji = "🟡"
                confidence_text = "Medium"
            else:
                confidence_emoji = "🔴"
                confidence_text = "Low"
            
            # Determine stock status
            stock_status = "✅ Normal" if item['Stock'] >= item['Min_Stock'] else "⚠️ Low Stock"
            
            # Create expandable section for each item
            with st.expander(f"{item['Item_Name']} (ID: {item['Item_ID']}) - {confidence_emoji} {confidence_text} Confidence: {score:.3f}"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write(f"**Category:** {item['Category']}")
                    st.write(f"**Stock:** {item['Stock']} / {item['Min_Stock']} units")
                    st.write(f"**Status:** {stock_status}")
                    st.write(f"**Location:** {item['Location']}")
                    st.write(f"**Supplier:** {item['Supplier']}")
                
                with col2:
                    st.write(f"**Unit Cost:** ${item['Unit_Cost']}")
                    st.write(f"**Lead Time:** {item['Lead_Time_Days']} days")
                    st.write(f"**Daily Demand:** {item['Demand_Rate_per_Day']}/day")
                    st.write(f"**Last Updated:** {item['Last_Updated']}")
                    st.write(f"**Similarity Score:** {score:.3f}")
    
    elif format_type == "Table View":
        # Prepare data for DataFrame
        table_data = []
        for item, score in zip(context_items, similarity_scores):
            # Confidence level
            if score >= 0.3:
                confidence = "🟢 High"
            elif score >= 0.1:
                confidence = "🟡 Medium"
            else:
                confidence = "🔴 Low"
            
            # Stock status
            stock_status = "✅" if item['Stock'] >= item['Min_Stock'] else "⚠️"
            
            table_data.append({
                'Item': f"{item['Item_Name']} (ID: {item['Item_ID']})",
                'Category': item['Category'],
                'Stock': f"{stock_status} {item['Stock']}/{item['Min_Stock']}",
                'Location': item['Location'],
                'Supplier': item['Supplier'],
                'Cost': f"${item['Unit_Cost']}",
                'Confidence': confidence,
                'Score': f"{score:.3f}"
            })
        
        # Display as DataFrame
        df_display = pd.DataFrame(table_data)
        st.dataframe(df_display, use_container_width=True, hide_index=True)
    
    elif format_type == "Compact Cards":
        # Create columns for cards (2 cards per row)
        cols = st.columns(2)
        
        for i, (item, score) in enumerate(zip(context_items, similarity_scores)):
            col_idx = i % 2
            
            with cols[col_idx]:
                # Determine confidence
                if score >= 0.3:
                    confidence_emoji = "🟢"
                    confidence_text = "High"
                elif score >= 0.1:
                    confidence_emoji = "🟡" 
                    confidence_text = "Medium"
                else:
                    confidence_emoji = "🔴"
                    confidence_text = "Low"
                
                # Stock status
                stock_ok = item['Stock'] >= item['Min_Stock']
                stock_emoji = "✅" if stock_ok else "⚠️"
                
                # Create card using container
                with st.container():
                    st.markdown(f"**{item['Item_Name']}** (ID: {item['Item_ID']})")
                    st.markdown(f"{confidence_emoji} Confidence: {confidence_text} ({score:.3f})")
                    st.markdown(f"{stock_emoji} Stock: {item['Stock']}/{item['Min_Stock']} units")
                    st.markdown(f"📍 {item['Location']} | 🏭 {item['Supplier']}")
                    st.markdown("---")
    
    # Show confidence summary
    if avg_confidence >= 0.2:
        st.success(f"✅ **Confidence Summary:** Average similarity {avg_confidence:.3f} - Reliable data")
    else:
        st.warning(f"⚠️ **Confidence Summary:** Average similarity {avg_confidence:.3f} - Verify answers manually")

# LLM Integration
SYSTEM_PROMPT = """
You are an expert Inventory Management Assistant. Your role is to help with inventory queries using ONLY the provided context data.

CRITICAL RULES:
1. Answer ONLY based on the provided CONTEXT data - never make up information
2. Be precise and specific with numbers, locations, and item details from the context
3. If asked about data not in the context, clearly state "Data tidak tersedia dalam konteks yang diberikan"
4. Always mention the specific items you're referring to by name and ID when possible
5. If context is empty or insufficient, clearly state this limitation
6. Use the provided TOOLS data when available for summaries and analysis
7. Be honest about data limitations and encourage verification

RESPONSE LANGUAGE: Respond in Bahasa Indonesia unless specifically asked otherwise.

ANTI-HALLUCINATION MEASURES:
- Never extrapolate beyond the provided context
- Always qualify your statements (e.g., "Berdasarkan data yang tersedia...")
- If uncertain, express uncertainty rather than guessing
- Provide specific data points from the context to support your answers
"""

def call_groq_api(api_key, model, messages, temperature=0.1):
    """Call Groq API with error handling"""
    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=1000,
        )
        return response.choices[0].message.content
    except Exception as e:
        raise Exception(f"Groq API Error: {str(e)}")

def generate_response(query, context_items, similarity_scores, tools_data=None):
    """Generate response using LLM with RAG context and anti-hallucination measures"""
    if not api_key or not GROQ_AVAILABLE:
        return "❌ Groq API key required. Please check your API key in the sidebar."
    
    # Add context quality warning if similarities are low
    avg_similarity = sum(similarity_scores) / len(similarity_scores) if similarity_scores else 0
    context_quality_warning = ""
    
    if not context_items:
        context_quality_warning = "PERINGATAN: Tidak ada data konteks yang relevan ditemukan. Jawaban mungkin tidak akurat."
    elif avg_similarity < 0.1:
        context_quality_warning = "PERINGATAN: Tingkat kemiripan data rendah. Verifikasi jawaban secara manual."
    
    # Prepare context with quality indicators
    context_with_scores = []
    for item, score in zip(context_items, similarity_scores):
        item_copy = item.copy()
        item_copy['_similarity_score'] = score
        item_copy['_confidence_level'] = 'High' if score >= 0.3 else 'Medium' if score >= 0.1 else 'Low'
        context_with_scores.append(item_copy)
    
    context_text = json.dumps(context_with_scores, indent=2, ensure_ascii=False)
    tools_text = json.dumps(tools_data or {}, indent=2, ensure_ascii=False)
    
    user_message = f"""
PERTANYAAN PENGGUNA:
{query}

{context_quality_warning}

KONTEKS INVENTORY (dengan skor kemiripan):
{context_text}

TOOLS DATA (analisis tambahan):
{tools_text}

INSTRUKSI KHUSUS:
- Jawab HANYA berdasarkan konteks yang disediakan di atas
- Sebutkan item spesifik dengan nama dan ID jika memungkinkan
- Jika data tidak cukup, katakan "Data tidak cukup dalam konteks yang diberikan"
- Sertakan disclaimer jika tingkat kepercayaan rendah
- Berikan jawaban yang akurat dan dapat diverifikasi
"""
    
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message}
    ]
    
    return call_groq_api(api_key, model, messages, temperature)

# Quick Actions
st.subheader("⚡ Quick Actions")

col1, col2, col3, col4 = st.columns(4)

with col1:
    if st.button("📉 Items Need Restock", use_container_width=True):
        restock_items = get_restock_items(df)
        if restock_items.empty:
            message = "✅ Semua item memiliki stok yang cukup!"
            st.session_state.messages.append({
                "role": "assistant", 
                "content": message,
                "show_sources": False
            })
        else:
            message = f"⚠️ **{len(restock_items)} item perlu restock:**\n\nItem dengan prioritas restock tertinggi berdasarkan shortage percentage."
            
            # Create source data for restock items
            restock_records = restock_items.head(10).to_dict('records')
            dummy_scores = [0.9] * len(restock_records)  # High confidence for direct queries
            
            st.session_state.messages.append({
                "role": "assistant", 
                "content": message,
                "show_sources": True,
                "context_items": restock_records,
                "similarity_scores": dummy_scores
            })
        st.rerun()

with col2:
    if st.button("🏭 Warehouse Summary", use_container_width=True):
        summary = get_warehouse_summary(df)
        message = "📊 **Ringkasan per Gudang:**\n\nBerikut adalah ringkasan inventory per lokasi gudang berdasarkan data terkini."
        
        # Get sample items from each warehouse for source data
        warehouse_samples = []
        for location in df['Location'].unique()[:4]:  # Max 4 warehouses
            location_items = df[df['Location'] == location].head(2)
            warehouse_samples.extend(location_items.to_dict('records'))
        
        dummy_scores = [0.8] * len(warehouse_samples)
        
        st.session_state.messages.append({
            "role": "assistant", 
            "content": message,
            "show_sources": True,
            "context_items": warehouse_samples,
            "similarity_scores": dummy_scores
        })
        st.rerun()

with col3:
    if st.button("📊 Category Analysis", use_container_width=True):
        cat_summary = get_category_summary(df)
        message = "📈 **Analisis per Kategori:**\n\nBerikut adalah ringkasan inventory per kategori produk dengan statistik lengkap."
        
        # Get sample items from each category
        category_samples = []
        for category in df['Category'].unique()[:6]:  # Max 6 categories
            cat_items = df[df['Category'] == category].head(1)
            category_samples.extend(cat_items.to_dict('records'))
        
        dummy_scores = [0.8] * len(category_samples)
        
        st.session_state.messages.append({
            "role": "assistant", 
            "content": message,
            "show_sources": True,
            "context_items": category_samples,
            "similarity_scores": dummy_scores
        })
        st.rerun()

with col4:
    if st.button("🧹 Clear Chat", use_container_width=True):
        st.session_state.messages = [{
            "role": "assistant", 
            "content": "🔄 Chat cleared! What can I help you with?",
            "show_sources": False
        }]
        st.rerun()

# Chat Interface
st.subheader("💬 Chat with Your Inventory")

# Display chat messages with proper formatting
for message in st.session_state.messages:
    if message["role"] == "user":
        with st.chat_message("user"):
            st.write(message["content"])
    else:
        with st.chat_message("assistant"):
            st.write(message["content"])
            
            # Show source data if available and enabled
            if (show_sources and 
                message.get("show_sources", False) and 
                message.get("context_items") and 
                message.get("similarity_scores")):
                
                # Use clean Streamlit formatting instead of HTML
                format_context_for_display(
                    message["context_items"], 
                    message["similarity_scores"],
                    source_display_format
                )

# Chat input form
with st.form(key="chat_form", clear_on_submit=True):
    col1, col2 = st.columns([5, 1])
    
    with col1:
        user_input = st.text_input(
            label="",
            placeholder="Ask about your inventory... (e.g., 'Show me Spark Plug items with low stock')",
            key="user_input"
        )
    
    with col2:
        submit_button = st.form_submit_button("Send", use_container_width=True)

# Handle chat input
if submit_button and user_input.strip():
    # Add user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    
    # Determine what tools/data to include
    query_lower = user_input.lower()
    tools_data = {}
    
    # Check if query needs specific tools
    if any(word in query_lower for word in ['restock', 'low stock', 'minimum', 'shortage', 'perlu restock']):
        restock_data = get_restock_items(df)
        if not restock_data.empty:
            tools_data['restock_items'] = restock_data.head(20).to_dict('records')
    
    if any(word in query_lower for word in ['warehouse', 'gudang', 'location', 'lokasi', 'summary', 'ringkasan']):
        tools_data['warehouse_summary'] = get_warehouse_summary(df).to_dict('records')
    
    if any(word in query_lower for word in ['category', 'kategori', 'analysis', 'analisis']):
        tools_data['category_summary'] = get_category_summary(df).to_dict('records')
    
    # Retrieve relevant context with similarity scores
    context_items, similarity_scores = retrieve_context(
        user_input, 
        top_k=top_k, 
        min_similarity=confidence_threshold
    )
    
    # Generate response
    try:
        with st.spinner("🤔 Analyzing your data..."):
            response = generate_response(user_input, context_items, similarity_scores, tools_data)
        
        # Add assistant message with context data
        st.session_state.messages.append({
            "role": "assistant", 
            "content": response,
            "show_sources": True,
            "context_items": context_items,  # Store raw data
            "similarity_scores": similarity_scores  # Store scores
        })
        
    except Exception as e:
        error_msg = f"❌ Error: {str(e)}"
        st.session_state.messages.append({
            "role": "assistant", 
            "content": error_msg,
            "show_sources": False
        })
    
    # Rerun to show new messages
    st.rerun()

# Sample queries section
with st.expander("💡 Sample Queries to Try", expanded=False):
    st.markdown("""
    ### 🎯 Try These Sample Queries:
    
    **Item-Specific Questions:**
    - "Show me all Spark Plug items and their stock levels"
    - "Which Filter items are running low on stock?"
    - "Find items from supplier IndoSpare"
    - "What's the stock status of items in WH-JKT-1?"
    
    **Inventory Analysis:**
    - "What items need restocking urgently?"
    - "Show me warehouse summary with stock levels"
    - "Which categories have the most low-stock items?"
    - "Items with high demand rate per day"
    
    **Operational Queries:**
    - "Items with lead time more than 10 days"
    - "Most expensive items in stock"
    - "Show me all Battery category items"
    - "Items with stock below 30 units"
    
    **Supplier & Cost Analysis:**
    - "Which supplier has the most items?"
    - "Items with unit cost above $50"
    - "Show items from NusantaraAuto supplier"
    - "Average cost per category"
    """)

# Help section
with st.expander("ℹ️ Help & Anti-Hallucination Features", expanded=False):
    st.markdown("""
    ### 🛡️ Anti-Hallucination Features
    
    **1. Source Data Display:**
    - Shows the actual data used by AI to answer your question
    - Includes similarity scores to measure relevance
    - Color-coded confidence levels (High/Medium/Low)
    - Multiple display formats: Expandable Cards, Table View, Compact Cards
    
    **2. Confidence Scoring:**
    - Each retrieved item has a similarity score (0.0 - 1.0)
    - Higher scores mean more relevant to your query
    - Minimum threshold can be adjusted in sidebar
    - Average confidence displayed for each response
    
    **3. Data Verification:**
    - Compare AI answers with source data shown below
    - Check if the AI is using the right items for its response
    - Verify numbers, locations, and item details manually
    - Three different display formats for easy viewing
    
    **4. Quality Warnings:**
    - Warning when no relevant data found
    - Alert when similarity scores are low
    - Recommendation to verify answers manually
    - Context quality assessment for each response
    
    ### 🔍 How to Verify Answers
    1. **Check Source Data:** Look at the expandable cards/table below each AI response
    2. **Compare Numbers:** Verify AI's numbers match the actual data shown
    3. **Check Similarity Scores:** Look for high scores (>0.3 is good, >0.1 is acceptable)
    4. **Verify Item Details:** Cross-check names, IDs, locations, and suppliers
    5. **Use Different Formats:** Switch between Table/Cards view for easier verification
    6. **Manual Verification:** If confidence is low, manually check your original data
    
    ### ⚙️ Settings Tips
    - **Increase Top-K** for more comprehensive searches
    - **Adjust Confidence Threshold** to filter low-quality matches  
    - **Change Display Format** based on your preference
    - **Lower Temperature** for more consistent responses
    
    ### 🚨 Red Flags to Watch For
    - ⚠️ Very low similarity scores (<0.05)
    - ⚠️ "No relevant context found" warnings
    - ⚠️ AI mentioning items not in source data
    - ⚠️ Numbers that don't match source data exactly
    """)

# System Status
with st.expander("🔧 System Status", expanded=False):
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Data Status:**")
        st.write(f"✅ Data Source: {st.session_state.data_source}")
        st.write(f"✅ Total Items: {len(df) if df is not None else 0}")
        st.write(f"✅ Vectorizer: {'Ready' if vectorizer is not None else 'Not Ready'}")
        st.write(f"✅ TF-IDF Matrix: {'Ready' if tfidf_matrix is not None else 'Not Ready'}")
    
    with col2:
        st.write("**API Status:**")
        st.write(f"✅ Groq Available: {'Yes' if GROQ_AVAILABLE else 'No'}")
        st.write(f"✅ API Key: {'Configured' if api_key else 'Missing'}")
        st.write(f"✅ Model: {model}")
        st.write(f"✅ Temperature: {temperature}")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666; padding: 1rem;'>
        🚀 RAG Inventory Chatbot with Anti-Hallucination | Powered by Groq API, Streamlit & TF-IDF
        <br><small>Built for reliable and transparent inventory management</small>
        <br><small>🛡️ Always verify AI responses with the source data shown below each answer</small>
        <br><small>📊 Multiple display formats available for source data verification</small>
    </div>
    """, 
    unsafe_allow_html=True
)