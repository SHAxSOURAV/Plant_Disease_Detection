"""Concise symptoms, prevention, and care guidance for all 38 PlantVillage classes.

Note: Educational reference guidance only — consult a local agricultural
extension officer for severe outbreaks or region-specific treatments.
"""

from __future__ import annotations

from typing import TypedDict

from src.labels import CLASS_NAMES


class DiseaseGuide(TypedDict):
    symptoms: str
    care: str
    prevention: str


DISEASE_GUIDES: dict[str, DiseaseGuide] = {
    "Apple___Apple_scab": {
        "symptoms": "Olive-green to dark brown velvety spots on leaves and fruit.",
        "care": "Remove and discard fallen infected leaves; apply recommended fungicide early in spring.",
        "prevention": "Prune for airflow, avoid overhead watering, and choose scab-resistant cultivars.",
    },
    "Apple___Black_rot": {
        "symptoms": "Purple flecks enlarging into brown frog-eye leaf spots and shriveled dark fruit.",
        "care": "Prune dead twigs/cankers and remove mummified fruit from the tree and ground.",
        "prevention": "Sanitize pruning tools and maintain good orchard ventilation.",
    },
    "Apple___Cedar_apple_rust": {
        "symptoms": "Bright yellow-orange spots on upper leaf surfaces, often with tiny dark dots.",
        "care": "Remove heavily infected leaves and apply protective fungicide during wet spring weather.",
        "prevention": "Avoid planting apples near eastern red cedar/juniper hosts where practical.",
    },
    "Apple___healthy": {
        "symptoms": "No visible disease lesions or discoloration.",
        "care": "Maintain balanced watering, sunlight, and seasonal pruning.",
        "prevention": "Inspect leaves weekly and clear fallen debris around the base.",
    },
    "Blueberry___healthy": {
        "symptoms": "Uniform healthy green foliage with no spotting.",
        "care": "Keep acidic soil (pH 4.5–5.5) evenly moist with mulch.",
        "prevention": "Ensure good drainage and avoid waterlogged roots.",
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "symptoms": "White powdery fungal growth curling young leaves and shoots.",
        "care": "Prune affected shoots and apply sulfur or potassium-bicarbonate-based fungicide.",
        "prevention": "Thin canopy for airflow and avoid excess nitrogen fertilizer.",
    },
    "Cherry_(including_sour)___healthy": {
        "symptoms": "Clean, intact leaf surface without mildew or spots.",
        "care": "Water at soil level and prune lightly after harvest.",
        "prevention": "Keep soil around trees free of fallen leaves.",
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "symptoms": "Rectangular gray-to-tan lesions running parallel to leaf veins.",
        "care": "Monitor lower canopy; apply labeled foliar fungicide if lesions spread before tasseling.",
        "prevention": "Rotate crops away from corn and manage crop residue.",
    },
    "Corn_(maize)___Common_rust_": {
        "symptoms": "Small cinnamon-brown raised pustules scattered on both leaf surfaces.",
        "care": "Mild infections rarely need treatment; fungicides help only on susceptible hybrids early.",
        "prevention": "Plant rust-resistant corn hybrids and scout regularly during cool, humid weather.",
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "symptoms": "Long cigar-shaped gray-green to tan lesions on leaves.",
        "care": "Remove severely blighted foliage in small plots; consider fungicide if ear leaf is threatened.",
        "prevention": "Use resistant hybrids, rotate crops, and bury infected residue.",
    },
    "Corn_(maize)___healthy": {
        "symptoms": "Healthy green blade with no rust pustules or necrotic streaks.",
        "care": "Maintain regular irrigation and balanced nitrogen nutrition.",
        "prevention": "Continue scouting after warm, humid spells.",
    },
    "Grape___Black_rot": {
        "symptoms": "Circular reddish-brown leaf spots with dark borders; berries turn hard and black.",
        "care": "Remove infected leaves and shriveled berries immediately; use protective fungicide sprays.",
        "prevention": "Open canopy for sun/airflow and remove winter mummies.",
    },
    "Grape___Esca_(Black_Measles)": {
        "symptoms": "Tiger-stripe yellowing/browning between leaf veins and dark spotting on berries.",
        "care": "Prune out dead wood well below symptomatic tissue and avoid pruning in wet weather.",
        "prevention": "Protect large pruning wounds and avoid stressing vines.",
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "symptoms": "Irregular dark brown spots with yellow halos that can cause premature leaf drop.",
        "care": "Remove affected leaves and apply a recommended copper or protective fungicide.",
        "prevention": "Reduce leaf wetness and space vines for proper ventilation.",
    },
    "Grape___healthy": {
        "symptoms": "Vibrant, unspotted vine leaves with healthy margins.",
        "care": "Water deeply at root zone and train shoots for sunlight exposure.",
        "prevention": "Practice annual dormant pruning and clean orchard floors.",
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "symptoms": "Asymmetrical blotchy yellowing of leaves, stunted shoots, and misshapen bitter fruit.",
        "care": "No cure exists; manage Asian citrus psyllid vectors and remove confirmed infected trees promptly.",
        "prevention": "Use certified disease-free nursery stock and monitor regularly for psyllids.",
    },
    "Peach___Bacterial_spot": {
        "symptoms": "Angular dark water-soaked spots that fall out leaving shot-hole appearance.",
        "care": "Apply dormant copper sprays as recommended; remove badly damaged twigs.",
        "prevention": "Choose resistant peach varieties and avoid wind-driven moisture injury.",
    },
    "Peach___healthy": {
        "symptoms": "Healthy elongated green leaves with no shot-holes or spots.",
        "care": "Prune annually for an open-center canopy and maintain steady watering.",
        "prevention": "Clear fallen leaves and monitor for pests early in the season.",
    },
    "Pepper,_bell___Bacterial_spot": {
        "symptoms": "Dark brown water-soaked leaf spots with yellow halos causing leaf drop.",
        "care": "Remove infected leaves, avoid handling wet plants, and use copper bactericide cautiously.",
        "prevention": "Use certified seed, rotate crops 2–3 years, and water at the base.",
    },
    "Pepper,_bell___healthy": {
        "symptoms": "Glossy green foliage free of spots or curling.",
        "care": "Keep consistent soil moisture and provide full sun.",
        "prevention": "Mulch soil to prevent rain splash onto lower leaves.",
    },
    "Potato___Early_blight": {
        "symptoms": "Dark brown concentric 'target-ring' spots starting on older lower leaves.",
        "care": "Remove infected lower leaves and apply a labeled protectant fungicide.",
        "prevention": "Rotate crops, space plants well, and avoid overhead irrigation late in the day.",
    },
    "Potato___Late_blight": {
        "symptoms": "Large dark water-soaked blotches with white fuzzy growth underneath in humid weather.",
        "care": "Act quickly: remove and bag infected plants; do not compost. Apply approved fungicide.",
        "prevention": "Use certified seed tubers, improve airflow, and monitor cool wet forecasts.",
    },
    "Potato___healthy": {
        "symptoms": "Firm, deep-green foliage with no lesions or blight patches.",
        "care": "Hill soil around stems and water evenly during tuber formation.",
        "prevention": "Rotate away from tomatoes/potatoes and inspect leaves after rain.",
    },
    "Raspberry___healthy": {
        "symptoms": "Healthy serrated leaves without chlorosis or spotting.",
        "care": "Remove spent fruiting canes after harvest and mulch lightly.",
        "prevention": "Ensure good air movement between canes.",
    },
    "Soybean___healthy": {
        "symptoms": "Uniform green trifoliate leaves without lesions.",
        "care": "Maintain balanced soil fertility and timely irrigation.",
        "prevention": "Rotate with non-legume crops and scout routinely.",
    },
    "Squash___Powdery_mildew": {
        "symptoms": "White chalky powder patches covering upper and lower leaf surfaces.",
        "care": "Prune badly covered older leaves; treat with sulfur, neem oil, or potassium bicarbonate.",
        "prevention": "Plant resistant varieties and maximize sunlight and airflow.",
    },
    "Strawberry___Leaf_scorch": {
        "symptoms": "Purplish-red blotches on leaves that merge and make leaf margins look scorched.",
        "care": "Remove infected leaves after harvest and ensure strong drainage.",
        "prevention": "Use drip irrigation, avoid crowded beds, and plant resistant cultivars.",
    },
    "Strawberry___healthy": {
        "symptoms": "Clean green strawberry leaves without purple blotches.",
        "care": "Keep beds mulched with clean straw and water at the soil line.",
        "prevention": "Renovate beds yearly and clear old foliage.",
    },
    "Tomato___Bacterial_spot": {
        "symptoms": "Small dark greasy spots on leaves and raised scabby spots on fruit.",
        "care": "Remove infected foliage, stop overhead watering, and apply labeled copper spray.",
        "prevention": "Use disease-free seeds/transplants and practice 3-year crop rotation.",
    },
    "Tomato___Early_blight": {
        "symptoms": "Dark brown spots with concentric rings on lower leaves plus yellowing.",
        "care": "Trim affected bottom leaves, mulch soil, and use preventative fungicide.",
        "prevention": "Stake plants off the ground and water at the base in the morning.",
    },
    "Tomato___Late_blight": {
        "symptoms": "Rapidly expanding gray-green to brown lesions with white mildew under humid conditions.",
        "care": "Remove and bag affected plants promptly (do not compost); apply approved fungicide.",
        "prevention": "Avoid wet foliage, space plants generously, and remove volunteer potatoes/tomatoes.",
    },
    "Tomato___Leaf_Mold": {
        "symptoms": "Pale green/yellow upper spots with olive-green velvety mold underneath.",
        "care": "Increase ventilation immediately (especially in greenhouses) and remove lower infected leaves.",
        "prevention": "Keep humidity below 85% and space plants well.",
    },
    "Tomato___Septoria_leaf_spot": {
        "symptoms": "Many small circular gray-centered spots with dark brown borders on lower leaves.",
        "care": "Remove spotted leaves early and apply a protectant fungicide if spreading.",
        "prevention": "Mulch soil to block splash, sanitize stakes, and rotate crops.",
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "symptoms": "Fine yellow stippling on leaves with delicate webbing underneath.",
        "care": "Rinse undersides with water; use insecticidal soap or horticultural oil.",
        "prevention": "Avoid dusty, overly dry conditions and encourage beneficial predators.",
    },
    "Tomato___Target_Spot": {
        "symptoms": "Small brown necrotic spots expanding with light concentric rings.",
        "care": "Prune lower dense foliage and apply labeled fungicide if severe.",
        "prevention": "Maintain airflow, rotate crops, and water at soil level.",
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "symptoms": "Upward-curling small yellow leaves, stunted growth, and flower drop.",
        "care": "No cure; remove infected plants early and manage whitefly vectors.",
        "prevention": "Use insect netting, reflective mulches, and TYLCV-resistant varieties.",
    },
    "Tomato___Tomato_mosaic_virus": {
        "symptoms": "Mottled light/dark green mosaic patterns, distorted or fern-like leaves.",
        "care": "No cure; remove infected plants and wash hands/tools thoroughly (virus spreads easily).",
        "prevention": "Use resistant cultivars and avoid tobacco handling near plants.",
    },
    "Tomato___healthy": {
        "symptoms": "Deep green compound leaves without spots, curling, or webbing.",
        "care": "Water consistently at the root zone and support plants with stakes/cages.",
        "prevention": "Remove lower leaves touching soil and inspect undersides weekly.",
    },
}


def get_disease_guide(raw_label: str) -> DiseaseGuide:
    """Return structured symptoms/care/prevention guidance for a class label."""
    return DISEASE_GUIDES.get(
        raw_label,
        {
            "symptoms": "Detailed symptoms unavailable for this class.",
            "care": "Isolate suspicious foliage and consult a local agricultural specialist.",
            "prevention": "Maintain proper spacing, airflow, and soil-level watering.",
        },
    )


def validate_all_classes_covered() -> bool:
    """Return True when every canonical class has an entry in DISEASE_GUIDES."""
    return all(name in DISEASE_GUIDES for name in CLASS_NAMES)
