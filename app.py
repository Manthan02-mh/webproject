from __future__ import annotations

from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / 'model' / 'crops.csv'

app = Flask(__name__)

STATE_MAP = {
    1: 'Andhra Pradesh',
    2: 'Arunachal Pradesh',
    3: 'Assam',
    4: 'Bihar',
    5: 'Chhatisgarh',
    6: 'Goa',
    7: 'Gujarat',
    8: 'Haryana',
    9: 'Himachal Pradesh',
    10: 'Jharkhand',
    11: 'Karnataka',
    12: 'Kerela',
    13: 'Madhya Pradesh',
    14: 'Maharashtra',
    15: 'Manipur',
    16: 'Meghalaya',
    17: 'Mizoram',
    18: 'Nagaland',
    19: 'Odisha',
    20: 'Punjab',
    21: 'Rajasthan',
    22: 'Sikkim',
    23: 'Tamil Nadu',
    24: 'Telangana',
    25: 'Tripura',
    26: 'Uttar Pradesh',
    27: 'Uttarakhand',
    28: 'West Bengal',
    29: 'Andaman and Nicobar Island',
    30: 'Dadra Nagar Haveli and Daman and Diu',
    31: 'Chandigarh',
    32: 'Delhi',
    33: 'Jammu and Kashmir',
    34: 'Lakshadweep',
    35: 'Pudducherry',
    36: 'Ladakh',
}

SOIL_MAP = {
    1: 'Alluvial',
    2: 'Black',
    3: 'Clayey',
    4: 'Latterite',
    5: 'Red',
    6: 'Sandy',
}

SEASON_MAP = {
    1: 'Kharif',
    2: 'rabi',
    3: 'summar',
    4: 'winter',
}

STATE_REVERSE_MAP = {value: key for key, value in STATE_MAP.items()}
SOIL_REVERSE_MAP = {value: key for key, value in SOIL_MAP.items()}
SEASON_REVERSE_MAP = {value: key for key, value in SEASON_MAP.items()}

CROP_LABELS = {
    'Paddy IGKVR-2 (IET 19795)': 'Crop: Paddy IGKVR-2 (IET 19795) Duration of cultivation: 105-123',
    'Paddy CR Dhan 501 (IET 19189)': 'Crop: Paddy CR Dhan 501 (IET 19189) Duration of cultivation: 105-126',
    'Wheat VL Gehun 907 (VL 907)': 'Crop: Wheat VL Gehun 907 (VL 907) Duration of cultivation: 60-154',
    'Wheat WHD 943': 'Crop: Wheat WHD 943 Duration of cultivation: 60-157',
    'Millet Nandi-65 (MH-1549)': 'Crop: Millet Nandi-65 (MH-1549) Duration of cultivation: 65-70',
    'Lentil Pant Lentil-8(Pant L-063)': 'Crop: Lentil Pant Lentil-8(Pant L-063) Duration of cultivation: 45-60',
    'Bajra': 'Crop: Bajra Duration of cultivation: 45-50',
    'Cardamom': 'Crop: Cardamom Duration of cultivation: 730-735',
    'Urad': 'Crop: Urad Duration of cultivation: 70-85',
    'Jowar': 'Crop: Jowar Duration of cultivation: 65-75',
    'Paddy CR Dhan 401 (REETA)': 'Crop: Paddy CR Dhan 401 (REETA) Duration of cultivation: 105-124',
    'Millet MH 1540 (86M64) (Hybrid)': 'Crop: Millet MH 1540 (86M64) (Hybrid) Duration of cultivation: 65-73',
    'Sugarcane Karan 5 (Co 0124)': 'Crop: Sugarcane Karan 5 (Co 0124) Duration of cultivation: 300-451',
    'Banana': 'Crop: Banana Duration of cultivation: 365-370',
    'Arhar': 'Crop: Arhar Duration of cultivation: 120-200',
    'Clove': 'Crop: Clove Duration of cultivation: 120-180',
    'Oilseed': 'Crop: Oilseed Duration of cultivation: 110-115',
    'Tea': 'Crop: Tea Duration of cultivation: 60-65',
    'Coffee': 'Crop: Coffee Duration of cultivation: 240-270',
    'Turmeric': 'Crop: Turmeric Duration of cultivation: 210-270',
    'Cashewnut': 'Crop: Cashewnut Duration of cultivation: 1030-1035',
    'Ragi': 'Crop: Ragi Duration of cultivation: 5.0-7.0',
    'Soyabean': 'Crop: Soyabean Duration of cultivation: 45-65',
    'Black Gram': 'Crop: Black Gram Duration of cultivation: 70-85',
    'Khesari': 'Crop: Khesari Duration of cultivation: 125-130',
    'Wheat MACS 6222': 'Crop: Wheat MACS 6222 Duration of cultivation: 60-151',
    'Black Pepper': 'Crop: Black Pepper Duration of cultivation: 120-150',
    'Chillies': 'Crop: Chillies Duration of cultivation: 40-45',
    'Garlic': 'Crop: Garlic Duration of cultivation: 120-150',
    'Wheat MPO(JW) 1215 (MPO 1215)': 'Crop: Wheat MPO(JW) 1215 (MPO 1215) Duration of cultivation: 60-150',
    'Maize PMH 5 (JH 3110)': 'Crop: Maize PMH 5 (JH 3110) Duration of cultivation: 95-105',
    'Groundnut Kadiri Harithandhra (K 1319)': 'Crop: Groundnut Kadiri Harithandhra (K 1319) Duration of cultivation: 110-121',
    'Groundnut GPBD 5': 'Crop: Groundnut GPBD 5 Duration of cultivation: 110-122',
    'Lentil Pant Lentil-7(Pant L-024)': 'Crop: Lentil Pant Lentil-7(Pant L-024) Duration of cultivation: 45-61',
    'Tobacco': 'Crop: Tobacco Duration of cultivation: 90-120',
    'Tomato': 'Crop: Tomato Duration of cultivation: 50-60',
    'Cocoa': 'Crop: Cocoa Duration of cultivation: 150-180',
    'Rubber': 'Crop: Rubber Duration of cultivation: 120-130',
    'Masoor': 'Crop: Masoor Duration of cultivation: 120-130',
    'Sunhemp': 'Crop: Sunhemp Duration of cultivation: 60-90',
    'Varagu': 'Crop: Varagu Duration of cultivation: 160-165',
    'Paddy CR Dhan 601 (IET 18558)': 'Crop: Paddy CR Dhan 601 (IET 18558) Duration of cultivation: 105-125',
    'Wheat Netravati (NIAW 1415)': 'Crop: Wheat Netravati (NIAW 1415) Duration of cultivation: 95-100',
    'Maize HSC1': 'Crop: Maize HSC1 Duration of cultivation: 95-100',
    'Millet Nandi-61 (MH-1548)': 'Crop: Millet Nandi-61 (MH-1548) Duration of cultivation: 65-71',
    'Millet 86M64 (MSH 203) (Hybrid)': 'Crop: Millet 86M64 (MSH 203) (Hybrid) Duration of cultivation: 65-72',
    'Barley Pusa Losar (BH- 380)': 'Crop: Barley Pusa Losar (BH- 380) Duration of cultivation: 60-72',
    'Maize DHM 119 (BH 4062)': 'Crop: Maize DHM 119 (BH 4062) Duration of cultivation: 95-103',
    'Millet HHB 226 (MH 1479)': 'Crop: Millet HHB 226 (MH 1479) Duration of cultivation: 65-76',
    'Jute': 'Crop: Jute Duration of cultivation: 120-150',
    'Paddy Chinsurah Rice (IET 19140)': 'Crop: Paddy Chinsurah Rice (IET 19140) Duration of cultivation: 105-120',
    'Paddy (CNI 383-5-11)': 'Crop: Paddy (CNI 383-5-11) Duration of cultivation: 105-121',
    'Paddy IGKVR-1 (IET 19569)': 'Crop: Paddy IGKVR-1 (IET 19569) Duration of cultivation: 105-122',
    'Onion': 'Crop: Onion Duration of cultivation: 80-150',
    'Cotton CNH012': 'Crop: Cotton CNH012 Duration of cultivation: 80-150',
    'Cotton CICR-3 (CISA 614)': 'Crop: Cotton CICR-3 (CISA 614) Duration of cultivation: 105-120',
    'Rice': 'Crop: Rice Duration of cultivation: 105-120',
    'Flax': 'Crop: Flax Duration of cultivation: 120-140',
    'Barley BH-902': 'Crop: Barley BH-902 Duration of cultivation: 60-70',
    'Sunflower': 'Crop: Sunflower Duration of cultivation: 90-100',
    'Maize HQPM-4': 'Crop: Maize HQPM-4 Duration of cultivation: 95-101',
    'Groundnut Girnar - 3 (PBS 12160)': 'Crop: Groundnut Girnar - 3 (PBS 12160) Duration of cultivation: 175-180',
    'Dry Ginger': 'Crop: Dry Ginger Duration of cultivation: 175-180',
    'Horse Gram': 'Crop: Horse Gram Duration of cultivation: 120-180',
    'Castor Seed': 'Crop: Castor Seed Duration of cultivation: 7.0-10',
    'Sesame': 'Crop: Sesame Duration of cultivation: 40-45',
    'Sugarcane Karan 6 (Co 0239)': 'Crop: Sugarcane Karan 6 (Co 0239) Duration of cultivation: 300-450',
    'Peas': 'Crop: Peas Duration of cultivation: 50-100',
    'Paddy RC Maniphou 11 (IET 20193)': 'Crop: Paddy RC Maniphou 11 (IET 20193) Duration of cultivation: 105-127',
    'Cowpea': 'Crop: Cowpea Duration of cultivation: 45-90',
    'Maize MCH 36 (Hybrid) (DKC 9099)': 'Crop: Maize MCH 36 (Hybrid) (DKC 9099) Duration of cultivation: 95-102',
    'Pulses': 'Crop: Pulses Duration of cultivation: 95-102',
    'Sugarcane Co-0218': 'Crop: Sugarcane Co-0218 Duration of cultivation: 300-452',
    'Wheat PDW 314': 'Crop: Wheat PDW 314 Duration of cultivation: 60-152',
    'Sweet potato': 'Crop: Sweet potato Duration of cultivation: 120-125',
    'Cotton VBCH 2231': 'Crop: Cotton VBCH 2231 Duration of cultivation: 150-180',
}


def train_model() -> DecisionTreeClassifier:
    df = pd.read_csv(DATASET_PATH)
    training_df = df[['States', 'Rainfall', 'Ground Water', 'Temperature', 'Soil type', 'Season', 'Crops']].copy()
    training_df['state_code'] = training_df['States'].map(STATE_REVERSE_MAP)
    training_df['soil_code'] = training_df['Soil type'].map(SOIL_REVERSE_MAP)
    training_df['season_code'] = training_df['Season'].map(SEASON_REVERSE_MAP)
    training_df = training_df.dropna(subset=['state_code', 'soil_code', 'season_code'])

    x_train = training_df[['state_code', 'Rainfall', 'Ground Water', 'Temperature', 'soil_code', 'season_code']]
    y_train = training_df['Crops']

    model = DecisionTreeClassifier(random_state=42)
    model.fit(x_train, y_train)
    return model


crop = train_model()


@app.route('/')
@app.route('/index')
def index():
    return render_template('index.html')


@app.route('/analysis')
def analysis():
    return render_template('analysis.html')


@app.route('/chart')
def chart():
    return render_template('chart.html')


@app.route('/login')
def login():
    return render_template('login.html')


@app.route('/upload')
def upload():
    return render_template('upload.html')

@app.route('/register')
def register():
    return render_template('register.html')


@app.route('/preview', methods=['GET', 'POST'])
def preview():
    if request.method == 'POST':
        try:
            if 'datasetfile' not in request.files:
                return render_template('preview.html', error='Please choose a CSV file to preview.')

            dataset = request.files['datasetfile']
            if not dataset or not dataset.filename:
                return render_template('preview.html', error='Please choose a CSV file to preview.')

            if not dataset.filename.lower().endswith('.csv'):
                return render_template('preview.html', error='Only CSV files are supported for preview.')

            df = pd.read_csv(dataset, encoding='unicode_escape')
            if 'Id' in df.columns:
                df.set_index('Id', inplace=True)

            preview_rows = df.head(100)
            return render_template(
                'preview.html',
                df_view=preview_rows,
                rows=len(df.index),
                cols=len(df.columns),
                filename=dataset.filename,
            )
        except Exception as exc:
            return render_template('preview.html', error=f'Unable to preview file: {exc}')

    return render_template('preview.html', df_view=None)


@app.route('/prediction', methods=['GET', 'POST'])
def prediction():
    return render_template('prediction.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        state = int(request.form['state'])
        rainfall = float(request.form['Rainfall'])
        ground_water = float(request.form['Ground Water'])
        temperature = float(request.form['Temperature'])
        soil_type = int(request.form['Soil type'])
        season = int(request.form['Season'])

        features = pd.DataFrame(
            [[state, rainfall, ground_water, temperature, soil_type, season]],
            columns=['state_code', 'Rainfall', 'Ground Water', 'Temperature', 'soil_code', 'season_code'],
        )
        predicted_crop = str(crop.predict(features)[0])
        label = CROP_LABELS.get(predicted_crop, f'Crop: {predicted_crop}')
        return render_template('prediction.html', prediction_text=label)
    except Exception as exc:
        return render_template('prediction.html', prediction_text=f'Error: {exc}')


if __name__ == '__main__':
    app.run(debug=True)
