# Sales Performance Analytics Dashboard

This project builds an end-to-end sales analytics pipeline in Python:

- Loads CSV or Excel sales data
- Cleans and standardizes the schema
- Calculates KPIs and RFM-style customer segments
- Detects seasonality and outliers
- Renders a professional matplotlib/seaborn dashboard
- Exports cleaned tables and an insights report

## Run it

```bash
python sales_dashboard.py --output-dir outputs
```

If you do not pass an input file, the script generates a realistic demo dataset and still produces the full dashboard.

To run it on your own data:

```bash
python sales_dashboard.py --input path/to/sales_file.csv --output-dir outputs
```

## Outputs

- `outputs/sales_performance_dashboard.png`
- `outputs/business_insights.md`
- `outputs/cleaned_sales_data.csv`
- `outputs/monthly_sales.csv`
- `outputs/customer_segments.csv`

## Expected columns

The loader tries to normalize common variations such as:

- `order_date`, `date`, `transaction_date`
- `customer_id`, `customer`
- `product_name`, `product`
- `category`
- `region`
- `quantity`, `qty`
- `unit_price`, `price`
- `discount`
- `revenue`, `sales`, `amount`
