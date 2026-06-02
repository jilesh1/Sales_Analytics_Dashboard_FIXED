import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app, load_sample_data, allowed_file
import pandas as pd
import json

@pytest.fixture
def client(tmp_path):
    app.config['TESTING'] = True
    app.config['UPLOAD_FOLDER'] = str(tmp_path)
    with app.test_client() as client:
        yield client

# ── Unit Tests ──────────────────────────────────────────────────────────────

class TestAllowedFile:
    def test_csv_allowed(self):
        assert allowed_file('sales.csv') == True

    def test_xlsx_allowed(self):
        assert allowed_file('data.xlsx') == True

    def test_txt_not_allowed(self):
        assert allowed_file('file.txt') == False

    def test_pdf_not_allowed(self):
        assert allowed_file('report.pdf') == False

    def test_no_extension(self):
        assert allowed_file('noextension') == False


class TestSampleData:
    def test_dataframe_not_empty(self):
        df = load_sample_data()
        assert len(df) > 0

    def test_required_columns_exist(self):
        df = load_sample_data()
        required = ['Date', 'Product', 'Region', 'Sales', 'Revenue']
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    def test_sales_positive(self):
        df = load_sample_data()
        assert (df['Sales'] > 0).all()

    def test_revenue_positive(self):
        df = load_sample_data()
        assert (df['Revenue'] > 0).all()

    def test_expected_products(self):
        df = load_sample_data()
        products = df['Product'].unique()
        assert len(products) == 5

    def test_expected_regions(self):
        df = load_sample_data()
        regions = df['Region'].unique()
        assert len(regions) == 4

    def test_twelve_months(self):
        df = load_sample_data()
        months = df['Date'].nunique()
        assert months == 12


# ── Integration Tests ────────────────────────────────────────────────────────

class TestRoutes:
    def test_home_page_loads(self, client):
        response = client.get('/')
        assert response.status_code == 200

    def test_dashboard_loads(self, client):
        response = client.get('/dashboard')
        assert response.status_code == 200

    def test_edit_csv_loads(self, client):
        response = client.get('/edit-csv')
        assert response.status_code == 200
        assert b'Sales CSV Editor' in response.data

    def test_edit_csv_underscore_route_loads(self, client):
        response = client.get('/edit_csv')
        assert response.status_code == 200
        assert b'Sales CSV Editor' in response.data

    def test_dashboard_links_to_edit_csv(self, client):
        response = client.get('/dashboard')
        assert response.status_code == 200
        assert b'href="/edit_csv"' in response.data

    def test_dashboard_contains_kpi(self, client):
        response = client.get('/dashboard')
        assert b'Revenue' in response.data

    def test_export_csv(self, client):
        response = client.get('/export/csv')
        assert response.status_code == 200
        assert b'text/csv' in response.content_type.encode()

    def test_upload_no_file(self, client):
        response = client.post('/upload')
        assert response.status_code == 400

    def test_upload_csv(self, client):
        import io
        csv_data = b"Date,Product,Region,Sales,Revenue\n2024-01-01,Laptop,North,100,50000\n"
        data = {'file': (io.BytesIO(csv_data), 'test.csv')}
        response = client.post('/upload', data=data, content_type='multipart/form-data')
        assert response.status_code == 200
        result = json.loads(response.data)
        assert result.get('success') == True

    def test_edit_csv_uses_uploaded_csv(self, client):
        import io
        csv_data = b"Date,Product,Region,Sales,Revenue\n2024-01-01,Camera,West,5,1200\n"
        data = {'file': (io.BytesIO(csv_data), 'uploaded.csv')}
        upload = client.post('/upload', data=data, content_type='multipart/form-data')
        assert upload.status_code == 200

        response = client.get('/edit_csv')
        assert response.status_code == 200
        assert b'Camera' in response.data
        assert b'West' in response.data

    def test_save_csv_data(self, client):
        payload = {
            'columns': ['Date', 'Product', 'Region', 'Sales', 'Revenue'],
            'rows': [{'Date': '2024-01-01', 'Product': 'Laptop', 'Region': 'North', 'Sales': '100', 'Revenue': '50000'}]
        }
        response = client.post('/api/csv-data', json=payload)
        assert response.status_code == 200
        result = json.loads(response.data)
        assert result.get('success') == True

        dashboard = client.get('/dashboard')
        assert dashboard.status_code == 200


# ── Data Validation Tests ────────────────────────────────────────────────────

class TestDataValidation:
    def test_revenue_is_numeric(self):
        df = load_sample_data()
        assert pd.api.types.is_numeric_dtype(df['Revenue'])

    def test_sales_is_numeric(self):
        df = load_sample_data()
        assert pd.api.types.is_numeric_dtype(df['Sales'])

    def test_no_null_values(self):
        df = load_sample_data()
        assert df.isnull().sum().sum() == 0

    def test_total_revenue_calculation(self):
        df = load_sample_data()
        monthly = df.groupby('Date')['Revenue'].sum()
        assert len(monthly) == 12
        # Use tolerance instead of strict equality to handle floating-point precision differences
        assert abs(monthly.sum() - df['Revenue'].sum()) < 0.01

    def test_top_product_in_data(self):
        df = load_sample_data()
        top = df.groupby('Product')['Revenue'].sum().idxmax()
        assert top in df['Product'].values


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
