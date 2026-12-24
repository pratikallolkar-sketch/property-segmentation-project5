import numpy as np
import pandas as pd

TITLE, KIND, K = "Property Segmentation", "cluster", 3
OPTIONS = {}
# column, label, minimum, maximum, chatbot tip
FIELDS = [
    ("price", "Price", 0, 1e10, "Price is the strongest sign of the property segment."),
    ("area", "Area (sq ft)", 1, 1e6, "Larger areas usually fall in higher segments."),
    ("bedrooms", "Bedrooms", 0, 20, "Bedrooms indicate the family size the home suits."),
    ("bathrooms", "Bathrooms", 0, 20, "Bathrooms add to comfort and value."),
    ("school_distance", "Distance to school (km)", 0, 100, "A shorter distance to schools suits families."),
    ("transport_distance", "Distance to transport (km)", 0, 100, "Being near transport makes commuting easier."),
    ("market_distance", "Distance to market (km)", 0, 100, "A nearby market adds convenience."),
]
CENTRES = [(2500000, 700, 1.2, 1.1, 3, 2.5, 2), (6000000, 1300, 2.4, 2, 2, 1.5, 1.2),
           (15000000, 2800, 4, 3.5, 1, 0.8, 0.6)]


def make_data(rng):
    """Synthetic data drawn around the group centres."""
    rows = [rng.normal(c, np.array(c) * 0.12) for c in CENTRES for _ in range(150)]
    data = pd.DataFrame(rows, columns=[f[0] for f in FIELDS])
    return data.clip(lower=0).round(1)