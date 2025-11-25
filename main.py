import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings
import traceback as tb
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(
    page_title="Chemical Compound Classifier",
    page_icon="🧪",
    layout="wide"
)

# Title
st.title("🧪 Chemical Compound Classifier")

# Model weights path
MODEL_WEIGHTS_PATH = 'chains_ensemble.pkl'

# Dataset's label columns
LABEL_COLS = [
    'biocide_y', 'emollient_y', 'construction and building materials_y', 'dye_y',
    'furniture and furnishings_y', 'laboratory supplies_y', 'batteries_y', 'fungicide_y',
    'cons. electronics, mech. appliances, and machinery_y', 'home maintenance_y',
    'hydrotrope_y', 'dehydrating agent_y', 'pet care_y', 'landscape/yard_y',
    'electronics/small appliances_y', 'surfactant_y', 'herbicide_y', 'skin care_y',
    'Fragrance/Flavor_y', 'colorant_y', 'pH control_y', 'viscosity_y', 'antistatic_y',
    'buffer_y', 'chelator_y', 'uv_y', 'deodorant_y', 'opacifier_y', 'pesticide_y',
    'unknown_y', 'additive_y', 'solubilizer_y', 'antimicrobial_y', 'foaming_y',
    'film forming_y', 'reducing_y', 'Pest/Degradate_y', 'Structural/Binder_y',
    'Therapeutic/Pharmaceutical_y', 'Solvents/Vehicles_y', 'oxidants and oxidant stabilizers_y',
    'Consumer Goods_y', 'processing aids_y', 'Impurity/By-product_y',
    'Surface Treatment/Finishes_y', 'Art/Office/Toys_y', 'Manufacturing Components_y',
    'antioxidant_y', 'cleaning_y', 'hair care_y', 'humectant_y', 'personal care_y',
    'emulsifier_y', 'Surface/hysical Modifiers_y', 'oral care_y', 'preservative_y'
]

##=========================================

# Load weights
@st.cache_resource
def load_model():
    try:
        chains = joblib.load(MODEL_WEIGHTS_PATH)
        return chains
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

def predict_compound(chains, input_data):
    """
    Make predictions using the ensemble of classifier chains.
    Extracts TRUE probabilities from each estimator in the chain.
    """
    try:
        # Ensure input is 2D array
        if isinstance(input_data, pd.Series):
            input_data = input_data.values
        if len(input_data.shape) == 1:
            input_data = input_data.reshape(1, -1)
        
        # Get proba
        probs_list = []
        for chain in chains:
            X_aug = input_data.copy()
            chain_probs = []
            
            for estimator in chain.estimators_:
                proba = estimator.predict_proba(X_aug)
                
                if proba.shape[1] == 2:  # Binary
                    p_positive = proba[:, 1]
                else:
                    # Single class
                    p_positive = proba[:, 0]
                
                chain_probs.append(p_positive[0])
                
                prediction = estimator.predict(X_aug)
                X_aug = np.column_stack([X_aug, prediction])
            
            probs_list.append(np.array(chain_probs))
        
        # Average proba
        avg_probs = np.mean(np.array(probs_list), axis=0)

        return avg_probs
    
    except Exception as e:
        st.error(f"Error during prediction: {str(e)}")
        st.error(tb.format_exc())
        return None

def main():
    # Load model
    chains = load_model()
    
    if chains is None:
        st.error("Failed to load model. Please check if 'chains_ensemble.pkl' exists.")
        return
    
    st.success("✅ Model loaded")
    
    ## Sidebar ========================= 
    # Slider: conf
    st.sidebar.header("Prediction Settings")
    threshold = st.sidebar.slider(
        "Confidence Threshold (%)",
        min_value=0.0,
        max_value=100.0,
        value=10.0,
        step=1.0,
        help="Minimum confidence required to predict a category. Model is conservative - typical predictions are 0-5%."
    ) / 100.0
    
    show_top_n = st.sidebar.number_input(
        "Always show top N predictions",
        min_value=1,
        max_value=20,
        value=1,
        step=1,
        help="Show this many top predictions even if below threshold"
    )
    
    st.sidebar.info(f"Showing categories with confidence ≥ {threshold:.2%}")
    
    st.markdown("Warning: Other features thats not visible here will be set to default values 0.")
    
    ## Main ========================= 

    col1, col2, col3 = st.columns(3)
    
    with col1:
        cid = st.number_input("CID", value=66133, step=1)
        mol_weight = st.number_input("Molecular Weight", value=227.77, step=0.01)
        h_donor = st.number_input("H-Bond Donor Count", value=0, step=1)
        h_acceptor = st.number_input("H-Bond Acceptor Count", value=1, step=1)
    
    with col2:
        rotatable = st.number_input("Rotatable Bond Count", value=5, step=1)
        tpsa = st.number_input("Topological Polar Surface Area", value=0.0, step=0.1)
        formal_charge = st.number_input("Formal Charge", value=0, step=1)
        complexity = st.number_input("Complexity", value=135.0, step=0.1)
    
    with col3:
        melting_point = st.number_input("Melting Point (°C)", value=25.0, step=0.1)
        elem_o = st.number_input("Oxygen Count", value=1, step=1)
        elem_n = st.number_input("Nitrogen Count", value=0, step=1)
        elem_s = st.number_input("Sulfur Count", value=0, step=1)
    
    if st.button("🔮 Predict Categories"):
        input_data = np.zeros(1076)
        
        input_data[0] = mol_weight
        input_data[1] = h_donor
        input_data[2] = h_acceptor
        input_data[3] = rotatable
        input_data[4] = tpsa
        input_data[5] = formal_charge
        input_data[6] = complexity
        input_data[17] = melting_point  
        input_data[44] = elem_o  
        input_data[45] = elem_n 
        input_data[46] = elem_s 
        
        # Make prediction
        probs = predict_compound(chains, input_data)
        
        if probs is not None:
            st.subheader("📊 Prediction Results")
            
            predictions = (probs >= threshold).astype(int)
            # Filter (> conf)
            positive_cats = [(LABEL_COLS[i].replace('_y', ''), float(probs[i])) 
                           for i in range(len(LABEL_COLS)) if predictions[i] == 1]
            
            # Top N
            top_indices = np.argsort(probs)[::-1]
            all_cats = [(LABEL_COLS[i].replace('_y', ''), float(probs[i])) for i in top_indices]
            
            if positive_cats:
                st.success(f"Found {len(positive_cats)} categories with confidence ≥ {threshold:.2%}")
                
                # df for display
                results_df = pd.DataFrame(positive_cats, columns=['Category', 'Confidence'])
                results_df['Confidence_Pct'] = results_df['Confidence'].apply(lambda x: f"{x:.2%}")
                results_df = results_df.sort_values('Confidence', ascending=False)
                
                st.dataframe(results_df[['Category', 'Confidence_Pct']], use_container_width=True)
            elif show_top_n > 0:
                st.info(f"No categories met threshold of {threshold:.2%}. Showing top {show_top_n} prediction(s):")
            else:
                st.warning(f"No categories predicted with confidence ≥ {threshold:.2%}")
            
            # Fallback: show top N
            if show_top_n > 0:
                st.subheader(f"Top {int(show_top_n)} Prediction(s):")
                display_cats = all_cats[:int(show_top_n)]
                
                for cat, prob in display_cats:
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.write(f"**{cat}**")
                    with col2:
                        st.write(f"{prob:.2%}")
                    st.progress(min(float(prob), 1.0))

if __name__ == "__main__":
    main()
