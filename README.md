# Web demo
1. Setup
```bash
pip install -r requirements.txt
```

2. Inference
```bash
streamlit run main.py
```

---

a. mapping (raw -> preprocessed):
```markdown
1. Molecular Formula: `elem_C`, `total_atoms`, `elem_H`, `elem_O`
2. Household & Commercial/Institutional Products: `Product_Usage_Count_missing`, `Product_Usage_Count`
*Direct (15): `Heavy Atom Count`, `Molecular Weight`, `Complexity`, `Mixtures, Components, and Neutralized Forms Count`, `Melting Point`, `Hydrogen Bond Acceptor Count`, `Same Count`, `All Count`, `Hydrogen Bond Donor Count`, `Mixture Count`, `Exact Mass`, `Rotatable Bond Count`, `Topological Polar Surface Area`, `Same Parent, Connectivity Count`
```

b. other labels that got merged: 
```python
'Structural/Binder_y': ['binder_y', 'aggregate_y','filler_y','tile body_y', 'binding_y', 'adhesive_y', 'curing agent_y','plasticizer_y', 'flame retardant_y', 'raw materials_y','specialty occupational products_y', 'resin_y', 'hardener_y'],
'Therapeutic/Pharmaceutical_y': ['analgesic_y', 'narcotic analgesics_y', 'anabolic steroids_y','synthetic cannabinoids_y', 'tranquilizers and depressants_y','phenylethylamines_y', 'keratolytic_y', 'antidandruff_y',
'antiseborrhoeic_y', 'tonic_y'],
'Solvents/Vehicles_y': ['solvent_y', 'vehicle_y', 'solvent or vehicle_y','diluent_y', 'denaturant_y','propellant_y'],
'oxidants and oxidant stabilizers_y': ['oxidants and oxidant stabilizers_y','oxidising_y', 'stabilizer_y','reagent_y'],
'Consumer Goods_y': ['other direct contact consumer goods_y', 'other indirect contact consumer goods_y','food contact items_y', 'other vehicles/mass transit_y'],
'processing aids_y': ['processing aids_y', 'catalyst_y', 'acid_y', 'defoamer_y', 'lubricant_y','active ingredient_y'],
'Impurity/By-product_y': ['process by-product_y', 'impurity_y', 'contaminant_y','non-functional constituent_y'], 
'Surface Treatment/Finishes_y': ['wear and polish layer on surface_y', 'glaze_y','brightener_y', 'finish_y', 'masking_y'], 
'Art/Office/Toys': ["arts and crafts/office supplies_y", "toys and children's products_y", "sports equipment_y"],
'Manufacturing Components_y': ['alloy component_y', 'chemical component_y','runner and connector_y', 'monomer_y', 'manufactured formulations_y'] ,
'antioxidant_y': ['antioxidant_y', 'anticorrosive_y', 'corrosion inhibitor_y'] ,
'cleaning_y': ['cleaning_y', 'builder_y'] ,
'hair care_y': ['hair care_y', 'hair waving or straightening_y'],
'humectant_y': ['humectant_y', 'moisturising_y', 'soothing_y'],
'personal care_y': ['personal care_y', 'exfoliant_y', 'antiperspirant_y', 'depilatory_y', 'astringent_y', 'sunscreen_y','nail conditioning_y'],
'emulsifier_y': ['emulsifier_y', 'refatting_y'],
'Surface/hysical Modifiers_y': ['absorbent_y', 'abrasive_y', 'thickener_y', 'bulking_y', 'anticaking_y'],
'oral care_y': ['oral care_y', 'antiplaque_y'],
'preservative_y': ['preservative_y', 'cosmetic biocide_y']
```

---