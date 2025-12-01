import json
import os
import re
import warnings
import joblib
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings('ignore')

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False


# ============================================================================
# Config 
# ============================================================================

class AppConfig:
    """Application configuration constants."""
    
    MODEL_PATH = './weights/xgboost_compound_eda_model.joblib'
    DATA_PATH = './data/compound_data_clean.csv'
    SAMPLE_DIR = './sample'
    
    # Raw input fields that need preprocessing
    RAW_INPUT_FIELDS = [
        'SMILES',
        'Molecular Formula',
        'Melting Point',
        'Co-Occurrence Panel',
        'Substances by Category',
        'Signal',
        'Hazard Classes and Categories',
        'The Australian Inventory of Industrial Chemicals',
        'Household & Commercial/Institutional Products',
    ]
    
    # Numeric fields that pass through directly
    NUMERIC_FIELDS = [
        'Molecular Weight',
        'Hydrogen Bond Donor Count',
        'Hydrogen Bond Acceptor Count',
        'Rotatable Bond Count',
        'Exact Mass',
        'Monoisotopic Mass',
        'Topological Polar Surface Area',
        'Heavy Atom Count',
        'Formal Charge',
        'Complexity',
        'Isotope Atom Count',
        'Defined Atom Stereocenter Count',
        'Undefined Atom Stereocenter Count',
        'Defined Bond Stereocenter Count',
        'Undefined Bond Stereocenter Count',
        'Covalently-Bonded Unit Count',
        'Same Parent, Connectivity Count',
        'Same Parent, Exact Count',
        'Mixtures, Components, and Neutralized Forms Count',
        'Same Count',
        'Same Connectivity Count',
        'All Count',
        'Mixture Count',
    ]
    
    # Co-Occurrence Panel categories
    COP_CATEGORIES = [
        'ChemicalDiseaseNeighbor',
        'ChemicalGeneSymbolNeighbor', 
        'ChemicalNeighbor',
        'ChemicalOrganismNeighbor',
        'PatentChemicalChemical',
        'PatentChemicalDisease',
        'PatentChemicalGene',
        'PatentChemicalOrganism',
    ]
    
    # Substances by Category categories
    SRC_CATEGORIES = [
        'Chemical Vendors',
        'Curation Efforts',
        'Governmental Organizations',
    ]
    
    # Elements to extract from Molecular Formula
    ELEMENTS = ['H', 'C', 'O', 'N', 'S', 'Cl', 'F', 'Na', 'P', 'Si']
    
    # 130 Label columns
    LABEL_COLUMNS = [
        'biocide_y', 'emollient_y', 'masking_y', 'construction and building materials_y',
        'personal care_y', 'dye_y', 'humectant_y', 'furniture and furnishings_y',
        'raw materials_y', 'laboratory supplies_y', 'batteries_y', 'fungicide_y',
        'impurity_y', 'manufactured formulations_y',
        'cons. electronics, mech. appliances, and machinery_y', 'residual_y',
        'binder_y', 'home maintenance_y', 'hydrotrope_y', 'dehydrating agent_y',
        'binding_y', "toys and children's products_y", 'catalyst_y',
        'corrosion inhibitor_y', 'astringent_y', 'pet care_y', 'filler_y',
        'other direct contact consumer goods_y', 'cosmetic biocide_y',
        'hair waving or straightening_y', 'other vehicles/mass transit_y',
        'denaturant_y', 'antiplaque_y', 'builder_y', 'vehicle_y',
        'active ingredient_y', 'nail conditioning_y', 'abrasive_y',
        'food contact items_y', 'soothing_y', 'non-functional constituent_y',
        'contaminant_y', 'tile body_y', 'depilatory_y', 'resin_y', 'hardener_y',
        'wear and polish layer on surface_y', 'monomer_y', 'curing agent_y',
        'tonic_y', 'oxidising_y', 'absorbent_y', 'anticorrosive_y',
        'antiseborrhoeic_y', 'antidandruff_y', 'lubricating agent_y', 'refatting_y',
        'antiperspirant_y', 'sports equipment_y', 'solvent or vehicle_y',
        'tranquilizers and depressants_y', 'narcotic analgesics_y',
        'anabolic steroids_y', 'synthetic cannabinoids_y', 'lubricant_y', 'acid_y',
        'finish_y', 'other indirect contact consumer goods_y', 'keratolytic_y',
        'phenylethylamines_y', 'diluent_y', 'chemical component_y', 'glaze_y',
        'brightener_y', 'degradate_y', 'exfoliant_y',
        'oxidants and oxidant stabilizers_y', 'alloy component_y',
        'runner and connector_y', 'aggregate_y', 'analgesic_y', 'reagent_y',
        'process by-product_y', 'landscape/yard_y', 'moisturising_y',
        'component of finish._y', 'electronics/small appliances_y',
        'arts and crafts/office supplies_y', 'specialty occupational products_y',
        'antioxidant_y', 'plasticizer_y', 'surfactant_y', 'herbicide_y',
        'preservative_y', 'skin care_y', 'hair care_y', 'Fragrance/Flavor_y',
        'cleaning_y', 'colorant_y', 'pH control_y', 'viscosity_y', 'thickener_y',
        'solvent_y', 'emulsifier_y', 'antistatic_y', 'buffer_y', 'chelator_y',
        'processing aids_y', 'uv_y', 'oral care_y', 'deodorant_y', 'opacifier_y',
        'Pest/Degradate_y', 'pesticide_y', 'flame retardant_y', 'stabilizer_y',
        'unknown_y', 'additive_y', 'solubilizer_y', 'antimicrobial_y',
        'anticaking_y', 'defoamer_y', 'foaming_y', 'film forming_y', 'adhesive_y',
        'propellant_y', 'cosmetics_y', 'reducing_y', 'bulking_y', 'sunscreen_y'
    ]


# ============================================================================
# Preprocessing Functions (ref from data-preprocessing.ipynb)
# ============================================================================

class FeaturePreprocessor:
    """raw to model input format"""
    
    def __init__(self):
        self.feature_cols = None
    
    def set_feature_columns(self, feature_cols):
        self.feature_cols = feature_cols
    
    ##* Process stuff: copy exactly from `data-preprocessing.ipynb` so go to that notebook and find out
    # --- SMILES ---
    def smiles_to_morgan(self, smiles, radius=2, n_bits=1024):
        if not RDKIT_AVAILABLE:
            return np.zeros(n_bits)
        
        if not smiles or pd.isna(smiles):
            return np.zeros(n_bits)
        
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return np.zeros(n_bits)
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
            return np.array(fp)
        except:
            return np.zeros(n_bits)
    
    # --- Molecular Formula ---
    def parse_molecular_formula(self, formula):
        result = {f'elem_{e}': 0 for e in AppConfig.ELEMENTS}
        result['total_atoms'] = 0
        
        if not formula or pd.isna(formula):
            return result
        
        try:
            parts = re.findall(r'([A-Z][a-z]?)(\d*)', str(formula))
            for elem, count in parts:
                count = int(count) if count else 1
                col_name = f'elem_{elem}'
                if col_name in result:
                    result[col_name] = count
                result['total_atoms'] += count
        except:
            pass
        
        return result
    
    # --- Co-Occurrence Panel ---
    def encode_co_occurrence_panel(self, value):
        result = {f'CoP_{cat}': 0 for cat in AppConfig.COP_CATEGORIES}
        
        if value and not pd.isna(value) and value != '':
            for cat in AppConfig.COP_CATEGORIES:
                if cat in str(value):
                    result[f'CoP_{cat}'] = 1
        
        return result
    
    # --- Substances by Category ---
    def encode_substances_category(self, value):
        result = {f'Src_{cat}': 0 for cat in AppConfig.SRC_CATEGORIES}
        
        if value and not pd.isna(value) and value != '':
            for cat in AppConfig.SRC_CATEGORIES:
                if cat in str(value):
                    result[f'Src_{cat}'] = 1
        
        return result
    
    # --- Signal Code ---
    def encode_signal(self, value):
        if not value or pd.isna(value) or value == '':
            return 0
        
        value = str(value).lower()
        if 'danger' in value:
            return 2
        elif 'warning' in value:
            return 1
        return 0
    
    # --- AICIS ---
    def encode_aicis(self, value):
        if value and not pd.isna(value) and value != '':
            return 1
        return 0
    
    # --- Hazard Classes ---
    def simplify_hazard(self, h):
        if not h or pd.isna(h) or not isinstance(h, str):
            return "other"
        
        h = h.lower()
        
        if re.search(r'skin', h):
            return "skin"
        if re.search(r'eye', h):
            return "eye"
        if re.search(r'acute tox|acute toxic|acute toxicity', h):
            return "acute_toxicity"
        if re.search(r'aquatic|water', h):
            return "aquatic"
        if re.search(r'resp|inhal|aspirat|stot se|stot|stot re', h):
            return "respiratory"
        if re.search(r'carc|muta|repr|terat|lact', h):
            return "carcinogenic"
        if re.search(r'flam|self heat|pyro|expl|pyr', h):
            return "flammable"
        if re.search(r'oxid|ox', h):
            return "oxidizing"
        if re.search(r'corr', h):
            return "corrosive"
        
        return "other"
    
    def encode_hazard(self, value):
        hazard_types = ['acute_toxicity', 'aquatic', 'carcinogenic', 'corrosive',
                        'eye', 'flammable', 'other', 'oxidizing', 'respiratory', 'skin']
        result = {f'Hazard_{ht}': 0 for ht in hazard_types}
        
        hazard = self.simplify_hazard(value)
        if f'Hazard_{hazard}' in result:
            result[f'Hazard_{hazard}'] = 1
        
        return result
    
    # --- Product Usage Count  ---
    def extract_product_count(self, value):
        if not value or pd.isna(value) or value == '':
            return None
        
        match = re.search(r'(\d+)\s+consumer products', str(value).lower())
        return int(match.group(1)) if match else None
    
    # --- Preprocess pipeline (main HERE) ---
    def preprocess(self, raw_input):
        features = {}
        
        # 1. Copy numeric fields directly
        for field in AppConfig.NUMERIC_FIELDS:
            val = raw_input.get(field)
            if val is None or (isinstance(val, float) and np.isnan(val)):
                features[field] = 0.0
                features[f'{field}_missing'] = 1
            else:
                features[field] = float(val)
                features[f'{field}_missing'] = 0
        
        # Remove missing
        missing_fields_with_zero = [
            'Same Parent, Connectivity Count', 'Same Parent, Exact Count',
            'Same Connectivity Count', 'All Count', 'Mixture Count'
        ]
        
        for field in missing_fields_with_zero:
            if field in features and features[field] == 0.0:
                val = raw_input.get(field)
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    features[f'{field}_missing'] = 1
        
        # 2. Process SMILES -> Fingerprints
        smiles = raw_input.get('SMILES', '')
        fingerprints = self.smiles_to_morgan(smiles)
        for i, fp_val in enumerate(fingerprints):
            features[f'fp_{i}'] = int(fp_val)
        
        # 3. Process Molecular Formula -> Element counts
        formula = raw_input.get('Molecular Formula', '')
        elem_features = self.parse_molecular_formula(formula)
        features.update(elem_features)
        
        # 4. Process Melting Point
        mp_val = raw_input.get('Melting Point', None)
        if mp_val is None or (isinstance(mp_val, float) and np.isnan(mp_val)):
            features['melting_point_c'] = 25.0 
            features['melting_point_c_missing'] = 1
        else:
            features['melting_point_c'] = float(mp_val)
            features['melting_point_c_missing'] = 0
        
        # 5. Process Co-Occurrence Panel
        cop_val = raw_input.get('Co-Occurrence Panel', '')
        cop_features = self.encode_co_occurrence_panel(cop_val)
        features.update(cop_features)
        
        # 6. Process Substances by Category
        src_val = raw_input.get('Substances by Category', '')
        src_features = self.encode_substances_category(src_val)
        features.update(src_features)
        
        # 7. Process Signal
        signal_val = raw_input.get('Signal', '')
        features['Signal_code'] = self.encode_signal(signal_val)
        
        # 8. Process AICIS
        aicis_val = raw_input.get('The Australian Inventory of Industrial Chemicals', '')
        features['AICIS_listed'] = self.encode_aicis(aicis_val)
        
        # 9. Process Hazard Classes
        hazard_val = raw_input.get('Hazard Classes and Categories', '')
        hazard_features = self.encode_hazard(hazard_val)
        features.update(hazard_features)
        
        # 10. Process Product Usage Count
        product_val = raw_input.get('Household & Commercial/Institutional Products', '')
        prod_count = self.extract_product_count(product_val)
        if prod_count is None:
            features['Product_Usage_Count'] = 0.0
            features['Product_Usage_Count_missing'] = 1
        else:
            features['Product_Usage_Count'] = float(prod_count)
            features['Product_Usage_Count_missing'] = 0
        
        # 11. Add other missing indicators (idk what is this)
        other_missing_cols = [
            'XLogP3-AA_missing', 'Total_Peaks_missing', 'm/z_Top_Peak_missing',
            'm/z_2nd_Highest_missing', 'm/z 3rd Highest_missing', 'XLogP3_missing'
        ]
        for col in other_missing_cols:
            features[col] = 1  # These are always missing for some reasons
        
        return features


# ============================================================================
# Data Loader
# ============================================================================

@st.cache_data
def load_feature_columns():
    """Load feature columns from CSV."""
    try:
        df = pd.read_csv(AppConfig.DATA_PATH, nrows=1)
        df = df.drop(columns=['CID'], errors='ignore')
        unnamed_cols = [c for c in df.columns if 'Unnamed' in c]
        df = df.drop(columns=unnamed_cols, errors='ignore')
        
        label_cols = [c for c in df.columns if c.endswith('_y')]
        feature_cols = [c for c in df.columns if c not in label_cols]
        return feature_cols
    except Exception as e:
        st.error(f"Error loading feature columns: {e}")
        return None


@st.cache_data
def load_sample():
    """Load sample test."""
    samples = {}
    sample_dir = AppConfig.SAMPLE_DIR
    
    if not os.path.exists(sample_dir):
        st.warning(f"Sample directory '{sample_dir}' not found")
        return samples
    
    for filename in sorted(os.listdir(sample_dir)):
        if filename.endswith('.json'):
            filepath = os.path.join(sample_dir, filename)
            try:
                with open(filepath, 'r') as f:
                    data = json.load(f)
                    sample_name = data.get('name', filename.replace('.json', ''))
                    samples[sample_name] = data.get('raw_features', {})
            except Exception as e:
                st.warning(f"Error loading sample file {filename}: {e}")
    
    return samples


# ============================================================================
# Model Service
# ============================================================================

class ModelPredictor:
    """Handles model loading and prediction operations."""
    
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None
    
    def load(self):
        """Load the XGBoost model from disk."""
        try:
            self.model = joblib.load(self.model_path)
            return True
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
            return False
    
    def predict(self, input_df):
        """Make predictions using MultiOutputClassifier."""
        if self.model is None:
            st.error("Model not loaded. Call load() first.")
            return None
        
        try:
            predictions = self.model.predict(input_df)
            return predictions[0]
        except Exception as e:
            st.error(f"Error during prediction: {str(e)}")
            return None
    
    def predict_proba(self, input_df):
        """Get prediction probabilities."""
        if self.model is None:
            return None
        
        try:
            probas = []
            for estimator in self.model.estimators_:
                proba = estimator.predict_proba(input_df)
                if proba.shape[1] == 2:
                    probas.append(proba[0, 1])
                else:
                    probas.append(proba[0, 0])
            return np.array(probas)
        except Exception as e:
            st.error(f"Error getting probabilities: {str(e)}")
            return None


# ============================================================================
# Feature Engineering for model input
# ============================================================================

class FeatureEngineer:
    """Builds feature vectors from preprocessed features."""
    
    def __init__(self, feature_cols):
        self.feature_cols = feature_cols
        self.n_features = len(feature_cols)
    
    def build(self, preprocessed_features):
        # Initialize all features to 0
        features = {col: 0.0 for col in self.feature_cols}
        
        # Update with preprocessed values
        for key, value in preprocessed_features.items():
            if key in features:
                features[key] = value
        
        # Create DataFrame with correct column order
        df = pd.DataFrame([features])
        df = df[self.feature_cols]
        
        return df


# ============================================================================
# Streamlit UI
# ============================================================================

def page_config():
    st.set_page_config(
        page_title="Chemical Compound Classifier",
        page_icon="🧪",
        layout="wide"
    )
    st.title("🧪 Chemical Compound Classifier (raw)")
    st.markdown("""
    giá trị input dựa trên `merged_df_filtered_131.csv`, engineering theo `data-preprocessing.ipynb` cần rút gọn feature nào nữa nói nha
    """)
    
    if not RDKIT_AVAILABLE:
        st.warning("⚠️ RDKit not installed. Fingerprints will be set to zeros. Install with: `pip install rdkit`")


def render_sidebar(samples):
    """Render sidebar with prediction settings."""
    st.sidebar.header("⚙️ Configs")
    
    threshold = st.sidebar.slider(
        "Probability Threshold (%)",
        min_value=0.0,
        max_value=100.0,
        value=50.0,
        step=5.0,
        help="Show categories with probability above this threshold"
    ) / 100.0
    
    show_top_n = st.sidebar.number_input(
        "Top N predictions",
        min_value=1,
        max_value=10,
        value=5,
        step=1
    )
    
    st.sidebar.markdown("---")
    st.sidebar.header("📊 Sample Tests")
    
    sample_names = list(samples.keys()) if samples else ["No samples found"]
    
    if 'current_sample' not in st.session_state:
        st.session_state.current_sample = sample_names[0] if sample_names else None
    
    sample_choice = st.sidebar.selectbox(
        "Load test sample values",
        sample_names,
        key="sample_selector"
    )
    
    if sample_choice != st.session_state.current_sample:
        st.session_state.current_sample = sample_choice
        st.rerun()
    
    return threshold, int(show_top_n), sample_choice


def get_sample_defaults(sample_choice, samples):
    """Get default values based on sample selection."""
    if samples and sample_choice in samples:
        return samples[sample_choice].copy()
    return {}


def render_input(defaults, sample_key):
    inputs = {}
    
    # --- Chemical Structure Section ---
    st.subheader("I. Chemical Structure")
    
    col1, col2 = st.columns(2)
    
    with col1:
        inputs['SMILES'] = st.text_input(
            "SMILES Structure",
            value=defaults.get('SMILES', ''),
            help="Simplified Molecular Input Line Entry System notation",
            key=f"smiles_{sample_key}"
        )
    
    with col2:
        inputs['Molecular Formula'] = st.text_input(
            "Molecular Formula*",
            value=defaults.get('Molecular Formula', ''),
            help="e.g., C6H12O6, H2O, C13H18O2",
            key=f"formula_{sample_key}"
        )
    
    # --- Physical Properties Section ---
    st.subheader("II. Physical Properties")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        inputs['Molecular Weight'] = st.number_input(
            "Molecular Weight*",
            value=float(defaults.get('Molecular Weight', 0)),
            format="%.4f",
            key=f"mw_{sample_key}"
        )
        inputs['Exact Mass'] = st.number_input(
            "Exact Mass*",
            value=float(defaults.get('Exact Mass', 0)),
            format="%.6f",
            key=f"em_{sample_key}"
        )
        inputs['Complexity'] = st.number_input(
            "Complexity*",
            value=float(defaults.get('Complexity', 0)),
            format="%.2f",
            key=f"complexity_{sample_key}"
        )
    
    with col2:
        inputs['Heavy Atom Count'] = st.number_input(
            "Heavy Atom Count*",
            value=float(defaults.get('Heavy Atom Count', 0)),
            format="%.0f",
            key=f"hac_{sample_key}"
        )
        inputs['Monoisotopic Mass'] = st.number_input(
            "Monoisotopic Mass",
            value=float(defaults.get('Monoisotopic Mass', 0)),
            format="%.6f",
            key=f"mm_{sample_key}"
        )
        inputs['Formal Charge'] = st.number_input(
            "Formal Charge",
            value=float(defaults.get('Formal Charge', 0)),
            format="%.0f",
            key=f"fc_{sample_key}"
        )
    
    with col3:
        inputs['Hydrogen Bond Donor Count'] = st.number_input(
            "H-Bond Donor Count*",
            value=float(defaults.get('Hydrogen Bond Donor Count', 0)),
            format="%.0f",
            key=f"hbd_{sample_key}"
        )
        inputs['Hydrogen Bond Acceptor Count'] = st.number_input(
            "H-Bond Acceptor Count*",
            value=float(defaults.get('Hydrogen Bond Acceptor Count', 0)),
            format="%.0f",
            key=f"hba_{sample_key}"
        )
        inputs['Rotatable Bond Count'] = st.number_input(
            "Rotatable Bond Count*",
            value=float(defaults.get('Rotatable Bond Count', 0)),
            format="%.0f",
            key=f"rbc_{sample_key}"
        )
    
    with col4:
        inputs['Topological Polar Surface Area'] = st.number_input(
            "TPSA*",
            value=float(defaults.get('Topological Polar Surface Area', 0)),
            format="%.2f",
            key=f"tpsa_{sample_key}"
        )
        inputs['Covalently-Bonded Unit Count'] = st.number_input(
            "Covalent Unit Count",
            value=float(defaults.get('Covalently-Bonded Unit Count', 0)),
            format="%.0f",
            key=f"cbuc_{sample_key}"
        )
        inputs['Isotope Atom Count'] = st.number_input(
            "Isotope Atom Count",
            value=float(defaults.get('Isotope Atom Count', 0)),
            format="%.0f",
            key=f"iac_{sample_key}"
        )
    
    # --- Stereochemistry Section ---
    with st.expander("III. Stereochemistry", expanded=False):
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            inputs['Defined Atom Stereocenter Count'] = st.number_input(
                "Defined Atom Stereocenters",
                value=float(defaults.get('Defined Atom Stereocenter Count', 0)),
                format="%.0f",
                key=f"dasc_{sample_key}"
            )
        with col2:
            inputs['Undefined Atom Stereocenter Count'] = st.number_input(
                "Undefined Atom Stereocenters",
                value=float(defaults.get('Undefined Atom Stereocenter Count', 0)),
                format="%.0f",
                key=f"uasc_{sample_key}"
            )
        with col3:
            inputs['Defined Bond Stereocenter Count'] = st.number_input(
                "Defined Bond Stereocenters",
                value=float(defaults.get('Defined Bond Stereocenter Count', 0)),
                format="%.0f",
                key=f"dbsc_{sample_key}"
            )
        with col4:
            inputs['Undefined Bond Stereocenter Count'] = st.number_input(
                "Undefined Bond Stereocenters",
                value=float(defaults.get('Undefined Bond Stereocenter Count', 0)),
                format="%.0f",
                key=f"ubsc_{sample_key}"
            )
    
    # --- Counts Section ---
    with st.expander("IV. Counts", expanded=False):
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            val = defaults.get('Same Parent, Connectivity Count')
            inputs['Same Parent, Connectivity Count'] = st.number_input(
                "Same Parent, Connectivity Count*",
                value=float(val) if val is not None else 0.0,
                format="%.0f",
                key=f"spcc_{sample_key}"
            )
            inputs['Same Count'] = st.number_input(
                "Same Count*",
                value=float(defaults.get('Same Count', 0)),
                format="%.0f",
                key=f"sc_{sample_key}"
            )
        with col2:
            val = defaults.get('Same Parent, Exact Count')
            inputs['Same Parent, Exact Count'] = st.number_input(
                "Same Parent, Exact",
                value=float(val) if val is not None else 0.0,
                format="%.0f",
                key=f"spec_{sample_key}"
            )
            inputs['Same Connectivity Count'] = st.number_input(
                "Same Connectivity",
                value=float(defaults.get('Same Connectivity Count', 0)),
                format="%.0f",
                key=f"scc_{sample_key}"
            )
        with col3:
            inputs['All Count'] = st.number_input(
                "All Count*",
                value=float(defaults.get('All Count', 0)),
                format="%.0f",
                key=f"ac_{sample_key}"
            )
            inputs['Mixture Count'] = st.number_input(
                "Mixture Count*",
                value=float(defaults.get('Mixture Count', 0)),
                format="%.0f",
                key=f"mc_{sample_key}"
            )
        with col4:
            inputs['Mixtures, Components, and Neutralized Forms Count'] = st.number_input(
                "Mixtures/Components/Neutralized*",
                value=float(defaults.get('Mixtures, Components, and Neutralized Forms Count', 0)),
                format="%.0f",
                key=f"mcnfc_{sample_key}"
            )
    
    # --- Categorical/Text Fields Section ---
    st.subheader("V. Categorical")
    
    col1, col2 = st.columns(2)
    
    with col1:
        mp_default = defaults.get('Melting Point', None)
        # Handle None, empty string, or NaN values
        if mp_default is not None and mp_default != '' and not (isinstance(mp_default, float) and np.isnan(mp_default)):
            mp_value = float(mp_default)
        else:
            mp_value = 25.0
        inputs['Melting Point'] = st.number_input(
            "Melting Point* (°C)",
            value=mp_value,
            format="%.2f",
            help="Melting point in degrees Celsius",
            key=f"mp_{sample_key}"
        )
        
        inputs['Co-Occurrence Panel'] = st.selectbox(
            "Co-Occurrence Panel",
            options=['', 'PatentChemicalOrganism', 'PatentChemicalChemical', 'PatentChemicalDisease',
                     'PatentChemicalGene', 'ChemicalNeighbor', 'ChemicalDiseaseNeighbor',
                     'ChemicalGeneSymbolNeighbor', 'ChemicalOrganismNeighbor'],
            index=0 if not defaults.get('Co-Occurrence Panel') else 
                  ['', 'PatentChemicalOrganism', 'PatentChemicalChemical', 'PatentChemicalDisease',
                   'PatentChemicalGene', 'ChemicalNeighbor', 'ChemicalDiseaseNeighbor',
                   'ChemicalGeneSymbolNeighbor', 'ChemicalOrganismNeighbor'].index(defaults.get('Co-Occurrence Panel', '')) if defaults.get('Co-Occurrence Panel', '') in ['', 'PatentChemicalOrganism', 'PatentChemicalChemical', 'PatentChemicalDisease', 'PatentChemicalGene', 'ChemicalNeighbor', 'ChemicalDiseaseNeighbor', 'ChemicalGeneSymbolNeighbor', 'ChemicalOrganismNeighbor'] else 0,
            key=f"cop_{sample_key}"
        )
        
        inputs['Substances by Category'] = st.selectbox(
            "Substances by Category",
            options=['', 'Chemical Vendors', 'Curation Efforts', 'Governmental Organizations'],
            index=0 if not defaults.get('Substances by Category') else
                  ['', 'Chemical Vendors', 'Curation Efforts', 'Governmental Organizations'].index(defaults.get('Substances by Category', '')) if defaults.get('Substances by Category', '') in ['', 'Chemical Vendors', 'Curation Efforts', 'Governmental Organizations'] else 0,
            key=f"sbc_{sample_key}"
        )
    
    with col2:
        inputs['Signal'] = st.selectbox(
            "GHS Signal Word",
            options=['', 'Warning', 'Danger'],
            index=0 if not defaults.get('Signal') else
                  ['', 'Warning', 'Danger'].index(defaults.get('Signal', '')) if defaults.get('Signal', '') in ['', 'Warning', 'Danger'] else 0,
            key=f"signal_{sample_key}"
        )
        
        inputs['Hazard Classes and Categories'] = st.text_input(
            "Hazard Classes and Categories",
            value=defaults.get('Hazard Classes and Categories', ''),
            help="e.g., 'Skin Irrit. 2', 'Acute toxicity', 'Flammable'",
            key=f"hazard_{sample_key}"
        )
        
        inputs['The Australian Inventory of Industrial Chemicals'] = st.text_input(
            "AICIS Listed (leave empty if not listed)",
            value=defaults.get('The Australian Inventory of Industrial Chemicals', ''),
            key=f"aicis_{sample_key}"
        )
    
    inputs['Household & Commercial/Institutional Products'] = st.text_input(
        "Household & Commercial Products*",
        value=defaults.get('Household & Commercial/Institutional Products', ''),
        help="e.g., 'Found in 50 consumer products'",
        key=f"hcip_{sample_key}"
    )
    
    return inputs


def display_results(predictions, probabilities, threshold, show_top_n, label_cols):
    """Display prediction results."""
    st.subheader("📊 Prediction Results")
    
    predicted_indices = np.where(predictions == 1)[0]
    predicted_labels = [(label_cols[i].replace('_y', ''), probabilities[i] if probabilities is not None else 1.0) 
                        for i in predicted_indices]
    
    if probabilities is not None:
        predicted_labels.sort(key=lambda x: x[1], reverse=True)
    
    if len(predicted_labels) > 0:
        # st.success(f"✅ **{len(predicted_labels)} categories predicted**")
        
        df_pred = pd.DataFrame(predicted_labels, columns=['Category', 'Probability'])
        df_pred['Probability %'] = df_pred['Probability'].apply(lambda x: f"{x:.2%}")
        
        st.dataframe(df_pred[['Category', 'Probability %']], width="stretch")
    else:
        st.warning("No categories predicted with binary classification")
    
    st.markdown("---")

    # st.subheader(f"🏆 Top {show_top_n} Categories by Probability")
    
    # if probabilities is not None:
    #     top_indices = np.argsort(probabilities)[::-1][:show_top_n]
    #     top_results = [(label_cols[i].replace('_y', ''), probabilities[i]) for i in top_indices]
        
    #     for category, prob in top_results:
    #         col1, col2 = st.columns([3, 1])
    #         with col1:
    #             is_predicted = "✓" if prob >= threshold else ""
    #             st.write(f"**{category}** {is_predicted}")
    #         with col2:
    #             st.write(f"{prob:.2%}")
    #         st.progress(min(float(prob), 1.0))
    
    # st.markdown("---")
    # st.subheader("📈 Statistics")
    # col1, col2, col3 = st.columns(3)
    
    # with col1:
    #     st.metric("Total Labels", len(label_cols))
    # with col2:
    #     st.metric("Predicted Categories", len(predicted_labels))
    # with col3:
    #     if probabilities is not None:
    #         st.metric("Avg Probability", f"{np.mean(probabilities):.2%}")


def display_preprocessing_info(raw_input, preprocessed):
    """Display preprocessing details for debugging."""
    with st.expander("🔍 Preprocessing Details", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Raw Input:**")
            st.json({k: v for k, v in raw_input.items() if v})
        
        with col2:
            st.markdown("**Preprocessed (sample):**")
            # Show a sample of preprocessed features
            sample_keys = ['melting_point_c', 'Signal_code', 'AICIS_listed', 
                          'elem_C', 'elem_H', 'elem_O', 'total_atoms',
                          'CoP_PatentChemicalOrganism', 'Src_Chemical Vendors']
            sample_features = {k: preprocessed.get(k, 0) for k in sample_keys}
            
            # Count fingerprints that are 1
            fp_count = sum(1 for k, v in preprocessed.items() if k.startswith('fp_') and v == 1)
            sample_features['fingerprints_active'] = fp_count
            
            st.json(sample_features)


# ============================================================================
# Main Application
# ============================================================================

@st.cache_resource
def load_model(model_path):
    """Load model with caching."""
    predictor = ModelPredictor(model_path)
    if predictor.load():
        return predictor
    return None


def main():
    """Main application entry point."""
    page_config()
    ## ==== LOAD
    # 1. feature columns
    feature_cols = load_feature_columns()
    if feature_cols is None:
        st.error(f"Failed to load feature columns from '{AppConfig.DATA_PATH}'")
        return
    
    # 2. sample files
    samples = load_sample()
    if not samples:
        st.warning("No sample files found in './sample' directory")
    
    # 3. model
    predictor = load_model(AppConfig.MODEL_PATH)
    if predictor is None:
        st.error(f"Failed to load model from '{AppConfig.MODEL_PATH}'")
        return
        
    ## ==== UI
    # 1. Render sidebar
    threshold, show_top_n, sample_choice = render_sidebar(samples)
    defaults = get_sample_defaults(sample_choice, samples)
    sample_key = sample_choice.replace(" ", "_").replace("(", "").replace(")", "")
        
    # 2. Raw input form
    raw_input = render_input(defaults, sample_key)
    
    # 3. Preprocessor
    preprocessor = FeaturePreprocessor()
    preprocessor.set_feature_columns(feature_cols)
    
    # 4. Prediction
    if st.button("🔮 Predict Categories", type="primary"):
        # 4.1. Preprocess raw
        with st.spinner("Preprocessing features..."):
            preprocessed = preprocessor.preprocess(raw_input)
        
        # 4.2. Show preprocessing details
        # display_preprocessing_info(raw_input, preprocessed)
        
        # 4.3. Feature engineering
        feature_builder = FeatureEngineer(feature_cols)
        input_df = feature_builder.build(preprocessed)
        
        # 4.4. PREDICT HERE
        with st.spinner("Making predictions..."):
            predictions = predictor.predict(input_df)
            probabilities = predictor.predict_proba(input_df)
        
        if predictions is not None:
            display_results(predictions, probabilities, threshold, show_top_n, AppConfig.LABEL_COLUMNS)
        else:
            st.error("Prediction failed (maybe input wrong idk)")


if __name__ == "__main__":
    main()
