from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.utils
import json
import os
import io
from sklearn.linear_model import LinearRegression
import numpy as np

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}

def get_data_file():
    return os.path.join(app.config['UPLOAD_FOLDER'], 'sales_data.csv')

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_sample_data():
    """Generate sample sales data for demo"""
    np.random.seed(42)
    months = pd.date_range('2023-01-01', periods=12, freq='MS')
    products = ['Laptop', 'Mobile', 'Tablet', 'Monitor', 'Keyboard']
    regions = ['North', 'South', 'East', 'West']
    rows = []
    for month in months:
        for product in products:
            for region in regions:
                sales = np.random.randint(50, 500)
                revenue = sales * np.random.uniform(100, 2000)
                rows.append({
                    'Date': month,
                    'Product': product,
                    'Region': region,
                    'Sales': int(sales),
                    'Revenue': round(revenue, 2)
                })
    return pd.DataFrame(rows)

def load_sales_data():
    data_file = get_data_file()
    if os.path.exists(data_file):
        return pd.read_csv(data_file)
    return load_sample_data()

def prepare_dashboard_data(df):
    df = df.copy()
    if df.empty:
        df = load_sample_data()

    defaults = {
        'Date': pd.date_range('2023-01-01', periods=len(df), freq='MS'),
        'Product': 'Unspecified',
        'Region': 'Unspecified',
        'Sales': 0,
        'Revenue': 0,
    }
    for column, default in defaults.items():
        if column not in df.columns:
            df[column] = default

    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    if df['Date'].isna().all():
        df['Date'] = pd.date_range('2023-01-01', periods=len(df), freq='MS')
    else:
        df['Date'] = df['Date'].ffill().bfill()

    df['Product'] = df['Product'].fillna('Unspecified').replace('', 'Unspecified')
    df['Region'] = df['Region'].fillna('Unspecified').replace('', 'Unspecified')
    df['Sales'] = pd.to_numeric(df['Sales'], errors='coerce').fillna(0)
    df['Revenue'] = pd.to_numeric(df['Revenue'], errors='coerce').fillna(0)
    return df

def save_sales_data(df):
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    df.to_csv(get_data_file(), index=False)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        if file and allowed_file(file.filename):
            filename = file.filename.lower()
            if filename.endswith('.csv'):
                df = pd.read_csv(file)
            else:
                df = pd.read_excel(file)
            save_sales_data(df)
            preview_df = df.head(5).where(pd.notnull(df.head(5)), '')
            preview = preview_df.astype(str).to_dict('records')
            columns = list(df.columns)
            return jsonify({'success': True, 'preview': preview, 'columns': columns, 'rows': len(df)})
        return jsonify({'error': 'Only CSV and Excel files are supported'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/dashboard')
def dashboard():
    df = prepare_dashboard_data(load_sales_data())
    # KPIs
    total_revenue = df['Revenue'].sum()
    total_sales = df['Sales'].sum()
    top_product = df.groupby('Product')['Revenue'].sum().idxmax()
    top_region = df.groupby('Region')['Revenue'].sum().idxmax()

    # Monthly Revenue Chart
    monthly = df.groupby('Date')['Revenue'].sum().reset_index()
    fig_monthly = px.line(monthly, x='Date', y='Revenue', title='Monthly Revenue Trend',
                          color_discrete_sequence=['#378ADD'])
    fig_monthly.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                               font_color='#444', margin=dict(l=20, r=20, t=40, b=20))

    # Product Revenue Chart
    product_rev = df.groupby('Product')['Revenue'].sum().reset_index().sort_values('Revenue', ascending=False)
    fig_product = px.bar(product_rev, x='Product', y='Revenue', title='Revenue by Product',
                         color='Revenue', color_continuous_scale='Blues')
    fig_product.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                               font_color='#444', margin=dict(l=20, r=20, t=40, b=20))

    # Region Pie Chart
    region_rev = df.groupby('Region')['Revenue'].sum().reset_index()
    fig_region = px.pie(region_rev, values='Revenue', names='Region', title='Revenue by Region',
                        color_discrete_sequence=px.colors.qualitative.Set2)
    fig_region.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='#444',
                              margin=dict(l=20, r=20, t=40, b=20))

    # Forecasting
    monthly['Month_Num'] = range(len(monthly))
    X = monthly[['Month_Num']].values
    y = monthly['Revenue'].values
    model = LinearRegression()
    model.fit(X, y)
    future_months = pd.date_range(monthly['Date'].max(), periods=7, freq='MS')[1:]
    future_nums = np.array(range(len(monthly), len(monthly) + 6)).reshape(-1, 1)
    predictions = model.predict(future_nums)

    fig_forecast = go.Figure()
    fig_forecast.add_trace(go.Scatter(x=monthly['Date'], y=monthly['Revenue'],
                                       mode='lines+markers', name='Actual', line=dict(color='#378ADD')))
    fig_forecast.add_trace(go.Scatter(x=future_months, y=predictions,
                                       mode='lines+markers', name='Forecast',
                                       line=dict(color='#1D9E75', dash='dash')))
    fig_forecast.update_layout(title='Sales Forecast (Next 6 Months)',
                                 paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                                 font_color='#444', margin=dict(l=20, r=20, t=40, b=20))

    charts = {
        'monthly': json.dumps(fig_monthly, cls=plotly.utils.PlotlyJSONEncoder),
        'product': json.dumps(fig_product, cls=plotly.utils.PlotlyJSONEncoder),
        'region': json.dumps(fig_region, cls=plotly.utils.PlotlyJSONEncoder),
        'forecast': json.dumps(fig_forecast, cls=plotly.utils.PlotlyJSONEncoder),
    }

    kpis = {
        'total_revenue': f"Rs. {total_revenue:,.0f}",
        'total_sales': f"{total_sales:,}",
        'top_product': top_product,
        'top_region': top_region,
    }

    return render_template('dashboard.html', charts=charts, kpis=kpis)

@app.route('/edit-csv')
@app.route('/edit_csv')
def edit_csv():
    df = load_sales_data()
    df = df.where(pd.notnull(df), '')
    return render_template(
        'edit_csv.html',
        columns=list(df.columns),
        rows=df.astype(str).to_dict('records')
    )

@app.route('/api/csv-data', methods=['GET', 'POST'])
def csv_data():
    if request.method == 'GET':
        df = load_sales_data()
        df = df.where(pd.notnull(df), '')
        return jsonify({'columns': list(df.columns), 'rows': df.astype(str).to_dict('records')})

    data = request.get_json(silent=True) or {}
    columns = data.get('columns', [])
    rows = data.get('rows', [])

    if not isinstance(columns, list) or not columns:
        return jsonify({'error': 'At least one column is required'}), 400
    if len(set(columns)) != len(columns):
        return jsonify({'error': 'Column names must be unique'}), 400
    if not isinstance(rows, list):
        return jsonify({'error': 'Rows must be a list'}), 400

    clean_rows = []
    for row in rows:
        if not isinstance(row, dict):
            return jsonify({'error': 'Each row must be an object'}), 400
        clean_rows.append({column: row.get(column, '') for column in columns})

    df = pd.DataFrame(clean_rows, columns=columns)
    save_sales_data(df)
    return jsonify({'success': True, 'rows': len(df), 'columns': len(columns)})

@app.route('/export/csv')
def export_csv():
    df = load_sales_data()
    output = io.StringIO()
    df.to_csv(output, index=False)
    output.seek(0)
    return send_file(io.BytesIO(output.getvalue().encode()),
                     mimetype='text/csv',
                     as_attachment=True,
                     download_name='sales_report.csv')

if __name__ == '__main__':
    os.makedirs('uploads', exist_ok=True)
    app.run(debug=True)
