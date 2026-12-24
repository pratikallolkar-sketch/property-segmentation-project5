# Property Segmentation System

A Flask web application that groups properties into segments using
**K-Means clustering**, based on price, size, rooms and nearby facilities.

## Features

- User registration and login with hashed passwords
- Add, view, edit and delete property records
- Automatic cluster assignment for each property
- Search by name and filter by cluster
- Dashboard with a cluster chart and typical values
- Rule-based chatbot

## Screenshots

### Home page
![Home page](assets/home.png)

### Dashboard
![Dashboard](assets/dashboard.png)

## Tech stack

| Layer | Technology |
|---|---|
| Backend | Python, Flask |
| Frontend | HTML, Bootstrap 5, Chart.js |
| Database | SQLite |
| Machine learning | scikit-learn, pandas, NumPy |

## Input features

- Property price
- Area (sq ft)
- Bedrooms
- Bathrooms
- Distance to school (km)
- Distance to transport (km)
- Distance to market (km)

## Project structure

```
property_segmentation/
├── app.py
├── model.py
├── config.py
├── model.pkl        # created by model.py
├── db.sqlite        # created by app.py
├── secret.key       # created by app.py, do not share
├── README.md
├── assets/
│   ├── home.png
│   └── dashboard.png
└── templates/
    ├── base.html
    ├── auth.html
    ├── index.html
    ├── form.html
    ├── dashboard.html
    └── chat.html
```

## Installation and usage

```bash
pip install flask pandas numpy scikit-learn
python model.py
python app.py
```

Open http://127.0.0.1:5000, create an account and log in. An internet
connection is needed to load Bootstrap and Chart.js.

## Model

The input values are standardised and grouped into 3 clusters with K-Means.
Clusters are numbered by average price, from Cluster 1 (lowest) to
Cluster 3 (highest). The silhouette score is about 0.69.

## Limitations

- The training data is synthetic, so results are for demonstration only.
- The chatbot answers from fixed rules.
- The app runs in debug mode and is not ready for public deployment.

## Future scope

- Train on real property listings
- Show properties on a map
- Export records to CSV