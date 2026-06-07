# Customer Segmentation Pipeline

Phân khúc khách hàng sử dụng RFM Analysis + KMeans Clustering.

## Cấu trúc project
CUSTOMER SEGMENTATION/
├── data/
│   └── archive/          # Dữ liệu gốc (không được commit)
├── src/
│   ├── customer_segmentation_pipeline.py
│   ├── dashboard.py
│   └── output_charts/    # Biểu đồ sinh ra
└── requirements.txt

## Cài đặt
```bash
pip install -r requirements.txt
```

## Chạy pipeline
```bash
cd src
python customer_segmentation_pipeline.py
```

## Chạy dashboard
```bash
cd src
streamlit run dashboard.py
```