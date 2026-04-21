SOIL_PROFILE_BY_CLASS = {
    "Alluvial soil": {"texture": "Loamy", "moisture_level": "Medium"},
    "Black Soil": {"texture": "Clayey", "moisture_level": "Wet"},
    "Cinder Soil": {"texture": "Sandy", "moisture_level": "Dry"},
    "Clay soil": {"texture": "Clayey", "moisture_level": "Wet"},
    "Laterite Soil": {"texture": "Loamy", "moisture_level": "Medium"},
    "Peat Soil": {"texture": "Loamy", "moisture_level": "Wet"},
    "Red soil": {"texture": "Sandy", "moisture_level": "Dry"},
    "Yellow Soil": {"texture": "Sandy", "moisture_level": "Medium"},
    "Loamy": {"texture": "Loamy", "moisture_level": "Medium"},
    "Sandy": {"texture": "Sandy", "moisture_level": "Dry"},
    "Clayey": {"texture": "Clayey", "moisture_level": "Wet"},
}

CROP_RULES_BY_TEXTURE_AND_MOISTURE = {
    ("Loamy", "Dry"): [
        {"crop": "Gram", "reason": "Loamy soil drains well, and gram grows with less water."},
        {"crop": "Mustard", "reason": "Mustard grows well in slightly dry and loose loamy soil."},
        {"crop": "Groundnut", "reason": "Groundnut prefers loose soil without too much moisture."},
    ],
    ("Loamy", "Medium"): [
        {
            "crop": "Wheat",
            "reason": "Loamy soil with medium moisture is very good for wheat roots.",
        },
        {
            "crop": "Sugarcane",
            "reason": "Sugarcane grows well in fertile loamy soil with balanced moisture.",
        },
        {"crop": "Maize", "reason": "Maize performs well in loamy soil with moderate water."},
    ],
    ("Loamy", "Wet"): [
        {"crop": "Rice", "reason": "Wet loamy soil can support rice because it likes water."},
        {
            "crop": "Sugarcane",
            "reason": "Sugarcane benefits from fertile soil with high moisture.",
        },
        {"crop": "Banana", "reason": "Banana grows well in moist, nutrient-rich soil."},
    ],
    ("Sandy", "Dry"): [
        {"crop": "Millet", "reason": "Millet is drought tolerant and suits dry sandy soil."},
        {
            "crop": "Groundnut",
            "reason": "Groundnut prefers sandy soil because it drains water quickly.",
        },
        {"crop": "Sorghum", "reason": "Sorghum can grow well in dry fields with light soil."},
    ],
    ("Sandy", "Medium"): [
        {"crop": "Groundnut", "reason": "Sandy soil with moderate moisture is good for groundnut."},
        {"crop": "Watermelon", "reason": "Watermelon grows well in sandy soil with drainage."},
        {"crop": "Maize", "reason": "Maize can grow in sandy soil when some moisture is present."},
    ],
    ("Sandy", "Wet"): [
        {"crop": "Coconut", "reason": "Coconut can grow in sandy soil when water is available."},
        {"crop": "Sugarcane", "reason": "With enough water, sandy soil can support sugarcane."},
        {"crop": "Maize", "reason": "Maize can still grow if sandy soil gets enough moisture."},
    ],
    ("Clayey", "Dry"): [
        {"crop": "Cotton", "reason": "Cotton can grow in clayey soil when it is not waterlogged."},
        {"crop": "Gram", "reason": "Gram grows in heavier soil when moisture is lower."},
        {"crop": "Sorghum", "reason": "Sorghum can handle lower moisture in clayey soil."},
    ],
    ("Clayey", "Medium"): [
        {"crop": "Cotton", "reason": "Cotton grows well in clay-rich soil with balanced moisture."},
        {"crop": "Soybean", "reason": "Soybean grows in fertile clayey soil with moderate water."},
        {"crop": "Wheat", "reason": "Wheat can also grow in clayey soil with medium moisture."},
    ],
    ("Clayey", "Wet"): [
        {"crop": "Rice", "reason": "Clayey soil holds water for a long time, which helps rice."},
        {"crop": "Jute", "reason": "Jute likes moisture-rich soil and wet conditions."},
        {"crop": "Sugarcane", "reason": "Sugarcane benefits when the soil can retain water."},
    ],
}

SOIL_TYPE_PRIORITY = {
    "Alluvial soil": ["Wheat", "Sugarcane", "Rice"],
    "Black Soil": ["Cotton", "Soybean", "Sorghum"],
    "Cinder Soil": ["Millet", "Groundnut", "Sorghum"],
    "Clay soil": ["Rice", "Jute", "Sugarcane"],
    "Laterite Soil": ["Cashew", "Tea", "Groundnut"],
    "Peat Soil": ["Rice", "Jute", "Sugarcane"],
    "Red soil": ["Millet", "Groundnut", "Pulses"],
    "Yellow Soil": ["Groundnut", "Millet", "Pulses"],
}

SOIL_TYPE_REASONS = {
    "Alluvial soil": {
        "Wheat": "Alluvial soil is fertile and is commonly used for wheat farming.",
        "Sugarcane": "Alluvial soil gives good support to long-duration crops like sugarcane.",
        "Rice": "Rice can grow well in alluvial soil when enough moisture is available.",
    },
    "Black Soil": {
        "Cotton": "Black soil is famous for cotton because it retains moisture well.",
        "Soybean": "Soybean grows well in fertile black soil.",
        "Sorghum": "Sorghum can also perform well in black soil.",
    },
    "Cinder Soil": {
        "Millet": "Cinder soil drains quickly, so hardy crops like millet are suitable.",
        "Groundnut": "Groundnut can grow in light and well-drained cinder soil.",
        "Sorghum": "Sorghum handles dry and coarse soil conditions well.",
    },
    "Clay soil": {
        "Rice": "Clay soil stores water well, which is helpful for rice.",
        "Jute": "Jute prefers wet and heavy soil conditions.",
        "Sugarcane": "Sugarcane can benefit from the water retention of clay soil.",
    },
    "Laterite Soil": {
        "Cashew": "Laterite soil is often used for crops like cashew with proper care.",
        "Tea": "Tea can grow in laterite soil in suitable climate conditions.",
        "Groundnut": "Groundnut can grow in well-drained laterite soil.",
    },
    "Peat Soil": {
        "Rice": "Peat soil holds a lot of moisture, which can support rice cultivation.",
        "Jute": "Jute prefers moisture-rich soil conditions like peat soil.",
        "Sugarcane": "Sugarcane can grow in peat soil when drainage is managed properly.",
    },
    "Red soil": {
        "Millet": "Red soil is suitable for hardy crops like millet.",
        "Groundnut": "Groundnut grows well in red soil with good drainage.",
        "Pulses": "Pulses can grow in red soil even with limited moisture.",
    },
    "Yellow Soil": {
        "Groundnut": "Yellow soil can support groundnut with moderate fertility management.",
        "Millet": "Millet is a hardy crop that suits yellow soil conditions.",
        "Pulses": "Pulses can grow in yellow soil with proper care.",
    },
}


def get_soil_profile(soil_type: str) -> dict:
    profile = SOIL_PROFILE_BY_CLASS.get(soil_type)
    if profile:
        return profile

    soil_name = soil_type.lower()

    if "sand" in soil_name:
        return {"texture": "Sandy", "moisture_level": "Dry"}
    if "cinder" in soil_name:
        return {"texture": "Sandy", "moisture_level": "Dry"}
    if "clay" in soil_name or "black" in soil_name:
        return {"texture": "Clayey", "moisture_level": "Wet"}
    if "peat" in soil_name:
        return {"texture": "Loamy", "moisture_level": "Wet"}
    if "loam" in soil_name or "alluvial" in soil_name:
        return {"texture": "Loamy", "moisture_level": "Medium"}
    if "laterite" in soil_name:
        return {"texture": "Loamy", "moisture_level": "Medium"}
    if "yellow" in soil_name:
        return {"texture": "Sandy", "moisture_level": "Medium"}

    return {"texture": "Loamy", "moisture_level": "Medium"}


def recommend_crops(soil_type: str, moisture_level: str, texture: str) -> list[dict]:
    recommendations = list(
        CROP_RULES_BY_TEXTURE_AND_MOISTURE.get(
            (texture, moisture_level),
            CROP_RULES_BY_TEXTURE_AND_MOISTURE[("Loamy", "Medium")],
        )
    )

    preferred_crops = SOIL_TYPE_PRIORITY.get(soil_type, [])
    preferred_reasons = SOIL_TYPE_REASONS.get(soil_type, {})

    for crop_name in reversed(preferred_crops):
        custom_reason = preferred_reasons.get(crop_name)
        for index, item in enumerate(recommendations):
            if item["crop"] == crop_name:
                recommendations[index] = {
                    "crop": crop_name,
                    "reason": custom_reason or item["reason"],
                }
                recommendations.insert(0, recommendations.pop(index))
                break
        else:
            recommendations.insert(
                0,
                {
                    "crop": crop_name,
                    "reason": custom_reason
                    or f"{crop_name} is a suitable crop for {soil_type.lower()}.",
                },
            )

    unique_recommendations = []
    seen_crops = set()

    for item in recommendations:
        crop_name = item["crop"]
        if crop_name in seen_crops:
            continue
        seen_crops.add(crop_name)
        unique_recommendations.append(item)
        if len(unique_recommendations) == 3:
            break

    return unique_recommendations
